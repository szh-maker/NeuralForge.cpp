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

template<bool Gradient>
inline float gelu_value(float x, float dy) {
    // Both tails have saturated here. Avoid overflowing the cubic or multiplying infinity by zero.
    if (x <= -32.0f) {
        return Gradient ? 0.0f : -0.0f;
    }
    if (x >= 32.0f) {
        return Gradient ? dy : x;
    }

    // (1 + tanh(u)) / 2 = sigmoid(2u). Compute both probabilities without subtracting from one.
    constexpr float scale = 1.5957691216057307f; // 2 * sqrt(2 / pi)
    const float q = 0.044715f * x * x;
    const float z = scale * x * (1.0f + q);
    if (z < -80.0f) {
        // The denominator rounds to one. Even exp(z/2) can flush to zero before
        // multiplication by dy, so apply the exponential in four factors.
        const float root = exp(z * 0.25f);
        if (!Gradient) {
            return x * root * root * root * root;
        }
        const float scaled = (1.0f + scale * x * (1.0f + 3.0f * q)) * root;
        if (!isfinite(dy) && scaled * root * root * root == 0.0f) {
            return 0.0f;
        }
        return scaled * dy * root * root * root;
    }
    const float t = exp(-fabs(z));
    const float hi = 1.0f / (1.0f + t);
    const float lo = t * hi;
    const float p = x < 0.0f ? lo : hi;
    if (!Gradient) {
        return x * p;
    }
    const float derivative = p + scale * x * (1.0f + 3.0f * q) * lo * hi;
    return derivative == 0.0f ? 0.0f : dy * derivative;
}

kernel void gelu_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant MatrixLayout& layout [[buffer(3)]], uint2 position [[thread_position_in_grid]]) {
    if (position.x >= uint(layout.cols) || position.y >= uint(layout.rows)) {
        return;
    }
    const int row = int(position.y);
    const int col = int(position.x);
    output[row * layout.cols + col] = gelu_value<false>(input[matrix_index(layout, row, col)], 1.0f);
}

inline void gelu_backward_element(
    device const float* input, device const float* dy, device float* output,
    constant MatrixPair& params, uint2 position
) {
    if (position.x >= uint(params.left.cols) || position.y >= uint(params.left.rows)) {
        return;
    }
    const int row = int(position.y);
    const int col = int(position.x);
    output[row * params.left.cols + col] = gelu_value<true>(
        input[matrix_index(params.left, row, col)], dy[matrix_index(params.right, row, col)]);
}

kernel void gelu_backward_f32(
    device const float* input [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    gelu_backward_element(input, dy, output, params, position);
}

kernel void gelu_backward_shared_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant MatrixPair& params [[buffer(3)]], uint2 position [[thread_position_in_grid]]) {
    gelu_backward_element(input, input, output, params, position);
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
