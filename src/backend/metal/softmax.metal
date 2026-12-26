#include "metal_common.h"

// One thread owns a column. Backward stores sqrt(p) so that a large dy can
// multiply one factor before the full probability would underflow.
template<bool Gradient>
inline int softmax_column(device const float* input, device float* output, constant MatrixLayout& layout, int col) {
    int peak = 0;
    float maximum = input[matrix_index(layout, 0, col)];
    for (int row = 1; row < layout.rows; ++row) {
        const float value = input[matrix_index(layout, row, col)];
        if (value > maximum || isnan(value)) {
            maximum = value;
            peak = row;
        }
    }

    // A NaN, a positive infinity or an all-negative-infinity column has no finite normalizer.
    if (!isfinite(maximum)) {
        for (int row = 0; row < layout.rows; ++row) {
            output[row * layout.cols + col] = NAN;
        }
        return peak;
    }

    float tail = 0.0f;
    float correction = 0.0f;
    for (int row = 0; row < layout.rows; ++row) {
        const float shifted = input[matrix_index(layout, row, col)] - maximum;
        const float value = exp(Gradient ? 0.5f * shifted : shifted);
        output[row * layout.cols + col] = value;
        if (row != peak) {
            add_compensated(Gradient ? value * value : value, tail, correction);
        }
    }
    const float denominator = Gradient ? sqrt(1.0f + tail) : 1.0f + tail;
    for (int row = 0; row < layout.rows; ++row) {
        output[row * layout.cols + col] /= denominator;
    }
    return peak;
}

kernel void softmax_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant MatrixLayout& layout [[buffer(3)]], uint col [[thread_position_in_grid]]) {
    if (col < uint(layout.cols)) {
        softmax_column<false>(input, output, layout, int(col));
    }
}

inline void softmax_gradient(
    device const float* input, device const float* dy, device float* output,
    constant MatrixPair& params, uint position
) {
    if (position >= uint(params.left.cols)) {
        return;
    }
    const int col = int(position);
    const int peak = softmax_column<true>(input, output, params.left, col);

    // Center on the peak to retain its gradient when its probability rounds to one.
    // Scaling by a power of two protects both subtractions from overflow.
    float scale = 1.0f;
    for (int row = 0; row < params.left.rows; ++row) {
        if (fabs(dy[matrix_index(params.right, row, col)]) > MAXFLOAT * 0.25f) {
            scale = 0.25f;
            break;
        }
    }
    const float origin = scale * dy[matrix_index(params.right, peak, col)];
    float weighted = 0.0f;
    float correction = 0.0f;
    for (int row = 0; row < params.left.rows; ++row) {
        const float centered = scale * dy[matrix_index(params.right, row, col)] - origin;
        const float root = output[row * params.left.cols + col];
        add_compensated(root * (root * centered), weighted, correction);
    }
    for (int row = 0; row < params.left.rows; ++row) {
        const float centered = scale * dy[matrix_index(params.right, row, col)] - origin;
        const int index = row * params.left.cols + col;
        const float root = output[index];
        output[index] = root * (root * (centered - weighted)) / scale;
    }
}

kernel void softmax_backward_f32(
    device const float* input [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint col [[thread_position_in_grid]]
) {
    softmax_gradient(input, dy, output, params, col);
}

kernel void softmax_backward_shared_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant MatrixPair& params [[buffer(3)]], uint col [[thread_position_in_grid]]) {
    softmax_gradient(input, input, output, params, col);
}
