#include "metal_common.h"

struct ScaledPair {
    MatrixPair inputs;
    float factor;
};

inline void where_positive_element(
    device const float* condition, device const float* values, device float* output,
    constant MatrixPair& params, uint2 position
) {
    if (position.x >= uint(params.left.cols) || position.y >= uint(params.left.rows)) {
        return;
    }
    const int row = int(position.y);
    const int col = int(position.x);
    const float x = condition[matrix_index(params.left, row, col)];
    // Selecting a literal zero also masks NaN and infinity in the upstream gradient.
    output[row * params.left.cols + col] = x > 0.0f ? values[matrix_index(params.right, row, col)] : (isnan(x) ? x : 0.0f);
}

kernel void where_positive_f32(
    device const float* condition [[buffer(0)]],
    device const float* values [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    where_positive_element(condition, values, output, params, position);
}

kernel void where_positive_shared_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant MatrixPair& params [[buffer(3)]], uint2 position [[thread_position_in_grid]]) {
    where_positive_element(input, input, output, params, position);
}

inline void scaled_difference_element(
    device const float* a, device const float* b, device float* output,
    constant ScaledPair& params, uint2 position
) {
    if (position.x >= uint(params.inputs.left.cols) || position.y >= uint(params.inputs.left.rows)) {
        return;
    }
    const int row = int(position.y);
    const int col = int(position.x);
    const float x = a[matrix_index(params.inputs.left, row, col)];
    const float y = b[matrix_index(params.inputs.right, row, col)];
    const float diff = x - y;
    // Opposite finite extremes can overflow before the gradient is scaled.
    output[row * params.inputs.left.cols + col] = isinf(diff) && isfinite(x) && isfinite(y)
        ? params.factor * x - params.factor * y : params.factor * diff;
}

kernel void scaled_difference_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant ScaledPair& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    scaled_difference_element(a, b, output, params, position);
}

kernel void scaled_difference_shared_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant ScaledPair& params [[buffer(3)]], uint2 position [[thread_position_in_grid]]) {
    scaled_difference_element(input, input, output, params, position);
}

// A single power-of-two threadgroup reduces the whole matrix into one scalar.
inline void squared_distance_group(
    device const float* a, device const float* b, device float* output,
    constant ScaledPair& params, uint lane, uint width, threadgroup float2* partials
) {
    const int cols = params.inputs.left.cols;
    const uint count = uint(params.inputs.left.rows) * uint(cols);
    const float divisor = params.factor;
    float sum = 0.0f;
    float correction = 0.0f;
    float scaled = 0.0f;
    float scaled_correction = 0.0f;
    for (uint i = lane; i < count; i += width) {
        const int row = int(i) / cols;
        const int col = int(i) % cols;
        const float diff = a[matrix_index(params.inputs.left, row, col)] - b[matrix_index(params.inputs.right, row, col)];
        // Up to INT_MAX squares of 1e14 fit in float. Divide larger terms before squaring.
        if (fabs(diff) > 1e14f) {
            add_compensated((diff / divisor) * diff, scaled, scaled_correction);
        } else {
            add_compensated(diff * diff, sum, correction);
        }
    }
    partials[lane] = float2(sum, scaled);
    for (uint stride = width / 2; stride > 0; stride >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) {
            partials[lane] += partials[lane + stride];
        }
    }
    if (lane == 0) {
        output[0] = partials[0].x / divisor + partials[0].y;
    }
}

kernel void squared_distance_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant ScaledPair& params [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup float2 partials[256];
    squared_distance_group(a, b, output, params, lane, width, partials);
}

kernel void squared_distance_shared_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(2)]],
    constant ScaledPair& params [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup float2 partials[256];
    squared_distance_group(input, input, output, params, lane, width, partials);
}
