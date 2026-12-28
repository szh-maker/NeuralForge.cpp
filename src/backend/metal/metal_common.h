#pragma once

#include <metal_stdlib>
using namespace metal;

struct MatrixLayout {
    int rows;
    int cols;
    int offset;
    int row_stride;
    int col_stride;
};

struct MatrixPair {
    MatrixLayout left;
    MatrixLayout right;
};

struct MatmulBiasParams {
    MatrixPair inputs;
    MatrixLayout bias;
    uint positive;
};

struct MatrixBatch {
    int offset;
    int batch_stride;
    int head_stride;
};

struct BatchedMatmulParams {
    MatrixPair inputs;
    MatrixBatch left;
    MatrixBatch right;
    uint heads;
    uint matrices;
    uint weighted;
};

// A convex combination of finite values stays finite even if the rounded sum overflows.
inline float matmul_result(float sum, bool weighted) {
    return weighted && isinf(sum) ? copysign(MAXFLOAT, sum) : sum;
}

// One grid slice per (batch, head). Combine signed strides before moving any pointers.
inline uint3 matmul_offsets(constant BatchedMatmulParams& params, uint slice) {
    const int batch = int(slice / params.heads);
    const int head = int(slice % params.heads);
    const int left = params.left.offset + batch * params.left.batch_stride + head * params.left.head_stride;
    const int right = params.right.offset + batch * params.right.batch_stride + head * params.right.head_stride;
    const uint output = slice * uint(params.inputs.left.rows) * uint(params.inputs.right.cols);
    return uint3(uint(left), uint(right), output);
}

inline int matrix_index(constant MatrixLayout& layout, int row, int col) {
    return layout.offset + row * layout.row_stride + col * layout.col_stride;
}

inline float load_matmul_element(device const float* data, constant MatrixLayout& layout, uint row, uint col) {
    return row < uint(layout.rows) && col < uint(layout.cols)
        ? data[matrix_index(layout, int(row), int(col))] : 0.0f;
}

inline float add_product_bias(float sum, device const float* bias, constant MatmulBiasParams& params, uint row) {
    const float value = sum + bias[matrix_index(params.bias, int(row), 0)];
    // Match where_positive(value, value), including NaN propagation and positive zero.
    return params.positive == 0 || value > 0.0f || isnan(value) ? value : 0.0f;
}

inline void add_compensated(float value, thread float& sum, thread float& correction) {
    const float adjusted = value - correction;
    const float next = sum + adjusted;
    correction = isfinite(next) ? (next - sum) - adjusted : 0.0f;
    sum = next;
}

// Strict comparison keeps the first logical row on ties. Preserve NaNs
// so that losses and metrics can apply their own non-finite input rules.
inline int column_argmax(device const float* input, constant MatrixLayout& layout, int col, thread float& maximum) {
    int peak = 0;
    maximum = input[matrix_index(layout, 0, col)];
    for (int row = 1; row < layout.rows; ++row) {
        const float value = input[matrix_index(layout, row, col)];
        if (value > maximum || isnan(value)) {
            maximum = value;
            peak = row;
        }
    }
    return peak;
}

struct ExpColumn {
    int peak;
    float maximum;
    float tail;
};

// Exclude one maximum from the sum so that tiny tails survive rounding.
// Loss reduction only needs the statistics; gradients reuse their output as workspace.
template<bool RootProbability>
inline ExpColumn shifted_exp_column(device const float* input, device float* workspace, constant MatrixLayout& layout, int col) {
    float maximum;
    const int peak = column_argmax(input, layout, col, maximum);

    // A NaN, a positive infinity or an all-negative-infinity column has no finite normalizer.
    if (!isfinite(maximum)) {
        if (workspace) {
            for (int row = 0; row < layout.rows; ++row) {
                workspace[row * layout.cols + col] = NAN;
            }
        }
        return {peak, maximum, NAN};
    }

    float tail = 0.0f;
    float correction = 0.0f;
    for (int row = 0; row < layout.rows; ++row) {
        const float shifted = input[matrix_index(layout, row, col)] - maximum;
        const float value = exp(RootProbability ? 0.5f * shifted : shifted);
        if (workspace) {
            workspace[row * layout.cols + col] = value;
        }
        if (row != peak) {
            add_compensated(RootProbability ? value * value : value, tail, correction);
        }
    }
    return {peak, maximum, tail};
}

struct ClassificationParams {
    MatrixPair inputs;
    uint index_bytes;
    uint signed_index;
};

// An integer label is read once per column. Negative signed values convert to
// large unsigned values and fail the range check before any score is indexed.
inline uint class_index(device const uchar* labels, constant ClassificationParams& params, int col) {
    const int i = matrix_index(params.inputs.right, 0, col);
    switch (params.index_bytes) {
    case 1:
        return params.signed_index ? uint(reinterpret_cast<device const char*>(labels)[i]) : uint(labels[i]);
    case 2:
        return params.signed_index ? uint(reinterpret_cast<device const short*>(labels)[i])
                                   : uint(reinterpret_cast<device const ushort*>(labels)[i]);
    case 4:
        return reinterpret_cast<device const uint*>(labels)[i];
    case 8: {
        const ulong value = reinterpret_cast<device const ulong*>(labels)[i];
        return value < ulong(params.inputs.left.rows) ? uint(value) : UINT_MAX;
    }
    default:
        return UINT_MAX;
    }
}

struct ClassWeights {
    int label;  // Metrics need the mode of a distribution. Losses keep -1 for soft targets.
    float peak;
    float others;
};

inline float class_weight(device const uchar* labels, constant MatrixLayout& layout, int row, int col) {
    return reinterpret_cast<device const float*>(labels)[matrix_index(layout, row, col)];
}

// Preserve the residual of each nonnegative sum. A large final term must not
// erase small preceding weights, and the residual itself must not drift.
inline void add_nonnegative(float value, thread float& sum, thread float& residual) {
    const float next = sum + value;
    residual += (max(sum, value) - next) + min(sum, value);
    sum = next + residual;
    residual -= sum - next;
}

template<bool FindLabel = false>
inline bool read_class_weights(
    device const uchar* labels, constant ClassificationParams& params, int col, int peak, thread ClassWeights& weights
) {
    if (params.index_bytes != 0) {
        const uint index = class_index(labels, params, col);
        if (index >= uint(params.inputs.left.rows)) {
            return false;
        }
        weights = {int(index), index == uint(peak) ? 1.0f : 0.0f, index == uint(peak) ? 0.0f : 1.0f};
        return true;
    }

    weights = {-1, 0.0f, 0.0f};
    float largest = 0.0f;
    float sum = 0.0f;
    float residual = 0.0f;
    for (int row = 0; row < params.inputs.left.rows; ++row) {
        const float weight = class_weight(labels, params.inputs.right, row, col);
        if (!(weight >= 0.0f && weight <= 1.0f)) {
            return false;
        }
        if (FindLabel && weight > largest) {
            weights.label = row;
        }
        if (row == peak) {
            weights.peak = weight;
        }
        // Hold out the largest target weight. The validation order must not
        // depend on the score maximum, which may change between training steps.
        add_nonnegative(min(weight, largest), sum, residual);
        largest = max(weight, largest);
    }
    // If the prediction is the mode, even tiny other weights survive.
    weights.others = (sum + residual) + (largest - weights.peak);

    // Keep the last addition's error separate from the smaller residual.
    // Compare |delta + error + residual| to 1e-6 without rounding the total again.
    const float total = sum + largest;
    const float error = (max(sum, largest) - total) + min(sum, largest);
    const float delta = total - 1.0f;
    const float scaled = residual * 1e6f;
    const float lower = fma(-1e6f, error, fma(-1e6f, delta, -1.0f));
    const float upper = fma(-1e6f, error, fma(-1e6f, delta, 1.0f));
    return scaled >= lower && scaled <= upper;
}
