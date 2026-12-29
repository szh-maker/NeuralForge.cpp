#include "metal_common.h"

struct LayerNormParams {
    uint rows;
    uint cols;
    uint input_offset;  // X or dY
    uint gamma_offset;
    uint aux_offset;    // beta or the saved training rows
    float epsilon;
};

#ifdef NEURALFORGE_LAYER_NORM_SIMDGROUP
// One full SIMD-group owns each row. Every lane participates, including
// lanes without an element in the last iteration of the strided loops.
template<bool Bounds = false>
inline float2 layer_norm_reduce(float2 value, uint, uint, threadgroup float2*) {
    if (Bounds) {
        return float2(simd_min(value.x), simd_max(value.y));
    }
    return float2(simd_sum(value.x), simd_sum(value.y));
}

inline float layer_norm_sum(float value, uint, uint, threadgroup float2*) {
    return simd_sum(value);
}
#else
// One group owns a row (X, dX) or a feature (dgamma, dbeta). The dispatcher
// chooses a power-of-two width of at most 256, even for odd reduction sizes.
template<bool Bounds = false>
inline float2 layer_norm_reduce(float2 value, uint lane, uint width, threadgroup float2* scratch) {
    // All lanes must finish reading the previous reduction before reuse.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    scratch[lane] = value;
    for (uint step = width / 2; step != 0; step /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < step) {
            const float2 other = scratch[lane + step];
            value = Bounds ? float2(min(value.x, other.x), max(value.y, other.y)) : value + other;
            scratch[lane] = value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

inline float layer_norm_sum(float value, uint lane, uint width, threadgroup float2* scratch) {
    return layer_norm_reduce(float2(value, 0.0f), lane, width, scratch).x;
}
#endif

// Inline at the two entry points so SIMD kernels need no threadgroup scratch allocation.
template<bool Training>
[[clang::always_inline]] inline void layer_norm_row(
    device const float* input, device const float* gamma, device const float* beta,
    device float* output, device float* cache, constant LayerNormParams& params,
    uint row, uint lane, uint width, threadgroup float2* scratch
) {
    const uint cols = params.cols;
    input += params.input_offset + row * cols;
    output += row * cols;
    gamma += params.gamma_offset;
    beta += params.aux_offset;

    // Center before summing so a large common bias does not absorb small deviations.
    float2 bounds = float2(INFINITY, -INFINITY);
    for (uint i = lane; i < cols; i += width) {
        bounds.x = min(bounds.x, input[i]);
        bounds.y = max(bounds.y, input[i]);
    }
    bounds = layer_norm_reduce<true>(bounds, lane, width, scratch);
    // For up to 2^31 elements, deviations <= 2^46 leave room to sum squares.
    // Larger ranges (including opposite finite extremes) use exact power-of-two scaling.
    const float scale = bounds.y - bounds.x > 0x1p46f ? 0x1p-84f : 1.0f;
    const float origin = (0.5f * bounds.x + 0.5f * bounds.y) * scale;
    float sum = 0.0f, error = 0.0f;
    for (uint i = lane; i < cols; i += width) {
        add_compensated(input[i] * scale - origin, sum, error);
    }
    const float mean = layer_norm_sum(sum, lane, width, scratch) / float(cols);
    sum = error = 0.0f;
    for (uint i = lane; i < cols; i += width) {
        const float centered = (input[i] * scale - origin) - mean;
        add_compensated(centered * centered, sum, error);
    }
    const float variance = layer_norm_sum(sum, lane, width, scratch) / float(cols);
    const float inverse = rsqrt(variance + params.epsilon * scale * scale);
    if (Training) {
        cache += row * (cols + 1u);
        if (lane == 0) {
            cache[cols] = inverse * scale;
        }
    }
    for (uint i = lane; i < cols; i += width) {
        const float normalized = ((input[i] * scale - origin) - mean) * inverse;
        output[i] = normalized * gamma[i] + beta[i];
        if (Training) {
            cache[i] = normalized;
        }
    }
}

#ifdef NEURALFORGE_LAYER_NORM_SIMDGROUP
[[host_name("layer_norm_simdgroup_f32")]]
#endif
kernel void layer_norm_f32(
    device const float* input [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant LayerNormParams& params [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup float2 scratch[256];
    layer_norm_row<false>(input, gamma, beta, output, nullptr, params, row, lane, width, scratch);
}

#ifdef NEURALFORGE_LAYER_NORM_SIMDGROUP
[[host_name("layer_norm_train_simdgroup_f32")]]
#endif
kernel void layer_norm_train_f32(
    device const float* input [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant LayerNormParams& params [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device float* cache [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup float2 scratch[256];
    layer_norm_row<true>(input, gamma, beta, output, cache, params, row, lane, width, scratch);
}

#ifdef NEURALFORGE_LAYER_NORM_SIMDGROUP
[[host_name("layer_norm_dx_simdgroup_f32")]]
#endif
kernel void layer_norm_dx_f32(
    device const float* cache [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant LayerNormParams& params [[buffer(3)]],
    device const float* gamma [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup float2 scratch[256];
    const uint cols = params.cols;
    cache += params.aux_offset + row * (cols + 1u);
    dy += params.input_offset + row * cols;
    gamma += params.gamma_offset;
    dx += row * cols;

    // Subtracting a constant from dY * gamma leaves dX unchanged and makes
    // the derivative exactly zero for uniform upstream values.
    // With both factors below 2^38, even a sum of 2^31 products weighted
    // by |z| <= sqrt(cols) fits in a float. Only rescale on overflow.
    constexpr int shift = 90;
    float scale = 1.0f;
    float anchor;
    float2 means;
    for (;;) {
        anchor = (dy[0] * scale) * (gamma[0] * scale);
        float sum = 0.0f, dot = 0.0f, sum_error = 0.0f, dot_error = 0.0f;
        for (uint i = lane; i < cols; i += width) {
            const float value = (dy[i] * scale) * (gamma[i] * scale) - anchor;
            add_compensated(value, sum, sum_error);
            add_compensated(value * cache[i], dot, dot_error);
        }
        means = layer_norm_reduce(float2(sum, dot), lane, width, scratch) / float(cols);
        // A finite mean can have an overflowing sum. All lanes see the same reduction.
        if (scale != 1.0f || (isfinite(means.x) && isfinite(means.y))) {
            break;
        }
        scale = ldexp(1.0f, -shift);
    }
    // Combine exponents before multiplying by a potentially tiny inverse stddev.
    int exponent = 0;
    const float inverse = scale == 1.0f ? cache[cols] : frexp(cache[cols], exponent);
    for (uint i = lane; i < cols; i += width) {
        const float value = (dy[i] * scale) * (gamma[i] * scale) - anchor;
        const float residual = (value - means.x) - cache[i] * means.y;
        if (scale != 1.0f) {
            dx[i] = ldexp(residual * inverse, exponent + 2 * shift);
        } else if (!isfinite(residual)) {
            // Subtracting a mean of opposite sign can overflow even when both sums fit.
            const float quarter = (value * 0.25f - means.x * 0.25f) - cache[i] * (means.y * 0.25f);
            dx[i] = (quarter * inverse) * 4.0f;
        } else {
            dx[i] = residual * inverse;
        }
    }
}

#ifndef NEURALFORGE_LAYER_NORM_SIMDGROUP
// A column has one value per token. Both schedules use the same compensated sums.
inline float2 layer_norm_partial(
    device const float* cache, device const float* dy, constant LayerNormParams& params,
    uint col, uint first, uint stride, float scale = 1.0f
) {
    cache += params.aux_offset + col;
    dy += params.input_offset + col;
    float sum = 0.0f, dot = 0.0f, sum_error = 0.0f, dot_error = 0.0f;
    for (uint row = first; row < params.rows; row += stride) {
        const float value = dy[row * params.cols] * scale;
        add_compensated(value, sum, sum_error);
        add_compensated(value * cache[row * (params.cols + 1u)], dot, dot_error);
    }
    return float2(dot, sum);
}

// Retry only the affected column, outside the parallel reduction. Leave
// 31 bits for the row count and 16 for the largest normalized feature.
inline float2 layer_norm_finish(
    device const float* cache, device const float* dy, constant LayerNormParams& params,
    uint col, float2 gradients
) {
    if (!isfinite(gradients.x) || !isfinite(gradients.y)) {
        constexpr float scale = 0x1p-48f;
        const float2 retry = layer_norm_partial(cache, dy, params, col, 0, 1, scale) / scale;
        if (!isfinite(gradients.x)) {
            gradients.x = retry.x;
        }
        if (!isfinite(gradients.y)) {
            gradients.y = retry.y;
        }
    }
    return gradients;
}

kernel void layer_norm_params_f32(
    device const float* cache [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dgamma [[buffer(2)]],
    constant LayerNormParams& params [[buffer(3)]],
    device float* dbeta [[buffer(4)]],
    uint col [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup float2 scratch[256];
    const float2 partial = layer_norm_partial(cache, dy, params, col, lane, width);
    const float2 sum = layer_norm_reduce(partial, lane, width, scratch);
    if (lane == 0) {
        const float2 gradients = layer_norm_finish(cache, dy, params, col, sum);
        dgamma[col] = gradients.x;
        dbeta[col] = gradients.y;
    }
}

// Each group owns eight adjacent features. The 32 row partitions never
// share an output with another group, so no atomics or second pass are needed.
kernel void layer_norm_params_tiled_f32(
    device const float* cache [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dgamma [[buffer(2)]],
    constant LayerNormParams& params [[buffer(3)]],
    device float* dbeta [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float2 scratch[256];
    const uint col = tile.x * 8 + tid.x;
    const uint index = tid.y * 8 + tid.x;
    // Tail lanes must participate in every barrier without accessing either input.
    scratch[index] = col < params.cols ? layer_norm_partial(cache, dy, params, col, tid.y, 32) : float2(0.0f);
    for (uint offset = 128; offset >= 8; offset /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (index < offset) {
            scratch[index] += scratch[index + offset];
        }
    }
    if (tid.y == 0 && col < params.cols) {
        const float2 gradients = layer_norm_finish(cache, dy, params, col, scratch[index]);
        dgamma[col] = gradients.x;
        dbeta[col] = gradients.y;
    }
}
#endif
