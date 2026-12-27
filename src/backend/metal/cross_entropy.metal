#include "metal_common.h"

struct CrossEntropyParams {
    ClassificationParams classes;
    float divisor;
};

struct BatchParams {
    CrossEntropyParams loss;
    uint slot;
};
static_assert(sizeof(BatchParams) == 56);

struct BatchStats {
    atomic_uint invalid;
    float loss;
    uint correct;
};
static_assert(sizeof(BatchStats) == 12);

// Recover the rounding error in 1 + tail. Metal has no log1p intrinsic.
inline float log_one_plus(float tail) {
    const float rounded = 1.0f + tail;
    return rounded == 1.0f ? tail : log(rounded) * (tail / (rounded - 1.0f));
}

struct LossSum {
    float normal;
    float scaled;
    float normal_correction;
    float scaled_residual;
    uint correct;
};

// x and the maximum may have opposite signs near MAXFLOAT. Weight them
// separately if the gap overflows. Large contributions stay scaled until
// after reduction, so a representable mean never requires a finite raw sum.
inline void add_weighted_gap(float maximum, float x, float weight, thread LossSum& sum) {
    if (weight == 0.0f) {
        return;
    }
    const float gap = maximum - x;
    const float weighted = isinf(gap) ? maximum * weight - x * weight : gap * weight;
    // Up to INT_MAX ordinary terms fit in float.
    if (weighted > 1e28f && isfinite(maximum) && isfinite(x)) {
        // Scaling both scores by a power of two preserves their significands.
        // Retain the low parts of the difference and product for the final mean.
        const float a = maximum * 0x1p-64f;
        const float b = -x * 0x1p-64f;
        const float difference = a + b;
        const float residual = fabs(a) >= fabs(b) ? (a - difference) + b : (b - difference) + a;
        const float scaled = difference * weight;
        sum.scaled_residual += fma(difference, weight, -scaled) + residual * weight;
        add_nonnegative(scaled, sum.scaled, sum.scaled_residual);
    } else {
        add_compensated(weighted, sum.normal, sum.normal_correction);
    }
}

inline float reduced_loss(thread LossSum& sum, float divisor) {
    if (sum.scaled == 0.0f || !isfinite(sum.normal)) {
        return sum.normal / divisor;
    }
    // Correct the quotient before restoring the exponent. One ulp can separate
    // a finite MAXFLOAT mean from infinity, even with a finite scaled sum.
    add_nonnegative(sum.normal * 0x1p-64f, sum.scaled, sum.scaled_residual);
    const float quotient = sum.scaled / divisor;
    const float remainder = fma(-quotient, divisor, sum.scaled) + sum.scaled_residual;
    return (quotient + remainder / divisor) * 0x1p64f;
}

inline void write_gradient_column(
    device const uchar* labels, device float* output, constant CrossEntropyParams& params,
    int col, ExpColumn stats, ClassWeights weights
) {
    constant MatrixLayout& layout = params.classes.inputs.left;
    const float denominator = 1.0f + stats.tail;
    const float total = weights.peak + weights.others;
    for (int row = 0; row < layout.rows; ++row) {
        const int index = row * layout.cols + col;
        if (row == stats.peak) {
            // A peak probability rounded to one can still have a nonzero gradient.
            output[index] = (weights.others - weights.peak * stats.tail) / denominator / params.divisor;
        } else {
            const float weight = params.classes.index_bytes != 0 ? float(row == weights.label)
                                                                 : class_weight(labels, params.classes.inputs.right, row, col);
            output[index] = (output[index] / denominator * total - weight) / params.divisor;
        }
    }
}

template<bool Batch = false>
inline void cross_entropy_group(
    device const float* input, device const uchar* labels, device float* loss, constant CrossEntropyParams& params,
    device atomic_uint* invalid, uint lane, uint width, threadgroup LossSum* partials,
    device float* gradient = nullptr, device uint* correct = nullptr, bool deferred = false
) {
    constant MatrixLayout& layout = params.classes.inputs.left;
    LossSum sum{};
    for (uint i = lane; i < uint(layout.cols); i += width) {
        const int col = int(i);
        const auto stats = shifted_exp_column<false>(input, gradient, layout, col);
        ClassWeights weights;
        if ((Batch && !isfinite(stats.maximum)) || !read_class_weights<Batch>(labels, params.classes, col, stats.peak, weights)) {
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            if (Batch) {
                // Deferred backpropagation can run before the host sees the error.
                for (int row = 0; row < layout.rows; ++row) {
                    gradient[row * layout.cols + col] = 0.0f;
                }
            }
            continue;  // Every lane must reach the reduction barriers.
        }
        if (Batch) {
            // The mode of a soft target is only used for accuracy. Its weights still define the loss and gradient.
            sum.correct += uint(stats.peak == weights.label);
            write_gradient_column(labels, gradient, params, col, stats, weights);
        }
        const float log_sum = log_one_plus(stats.tail);
        add_compensated(log_sum * (weights.peak + weights.others), sum.normal, sum.normal_correction);
        if (params.classes.index_bytes != 0) {
            const float x = input[matrix_index(layout, weights.label, col)];
            add_weighted_gap(stats.maximum, x, 1.0f, sum);
        } else {
            for (int row = 0; row < layout.rows; ++row) {
                const float w = class_weight(labels, params.classes.inputs.right, row, col);
                add_weighted_gap(stats.maximum, input[matrix_index(layout, row, col)], w, sum);
            }
        }
    }

    partials[lane] = sum;
    for (uint stride = width / 2; stride > 0; stride >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) {
            const auto other = partials[lane + stride];
            sum.normal += other.normal;
            sum.scaled_residual += other.scaled_residual;
            add_nonnegative(other.scaled, sum.scaled, sum.scaled_residual);
            if (Batch) {
                sum.correct += other.correct;
            }
            partials[lane] = sum;
        }
    }
    if (lane == 0) {
        const float value = reduced_loss(sum, params.divisor);
        *loss = value;
        if (Batch) {
            *correct = sum.correct;
            if (deferred && !isfinite(value)) {
                atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            }
        }
    }
}

inline void log_softmax_batch(
    device const float* input, device const uchar* labels, device float* gradient, constant BatchParams& params,
    device BatchStats* stats, uint lane, uint width, threadgroup LossSum* partials
) {
    // Slot zero holds the shared error flag and doubles as the synchronous result.
    device BatchStats& result = stats[params.slot];
    cross_entropy_group<true>(input, labels, &result.loss, params.loss, &stats[0].invalid, lane, width,
                              partials, gradient, &result.correct, params.slot != 0);
}

inline void cross_entropy_gradient(
    device const float* input, device const uchar* labels, device float* output, constant CrossEntropyParams& params,
    device atomic_uint* invalid, uint position
) {
    constant MatrixLayout& layout = params.classes.inputs.left;
    if (position >= uint(layout.cols)) {
        return;
    }
    const int col = int(position);
    const auto stats = shifted_exp_column<false>(input, output, layout, col);
    ClassWeights weights;
    if (!read_class_weights(labels, params.classes, col, stats.peak, weights)) {
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }

    write_gradient_column(labels, output, params, col, stats, weights);
}

kernel void log_softmax_batch_f32(
    device const float* input [[buffer(0)]],
    device const uchar* labels [[buffer(1)]],
    device float* gradient [[buffer(2)]],
    constant BatchParams& params [[buffer(3)]],
    device BatchStats* stats [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup LossSum partials[256];
    log_softmax_batch(input, labels, gradient, params, stats, lane, width, partials);
}

kernel void log_softmax_batch_shared_f32(
    device const float* input [[buffer(0)]],
    device float* gradient [[buffer(2)]],
    constant BatchParams& params [[buffer(3)]],
    device BatchStats* stats [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup LossSum partials[256];
    log_softmax_batch(input, reinterpret_cast<device const uchar*>(input), gradient, params, stats, lane, width, partials);
}

kernel void negative_log_softmax_sum_f32(
    device const float* input [[buffer(0)]],
    device const uchar* labels [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant CrossEntropyParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup LossSum partials[256];
    cross_entropy_group(input, labels, output, params, invalid, lane, width, partials);
}

kernel void negative_log_softmax_sum_shared_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(2)]],
    constant CrossEntropyParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup LossSum partials[256];
    cross_entropy_group(input, reinterpret_cast<device const uchar*>(input), output, params, invalid, lane, width, partials);
}

kernel void normalized_exp_difference_f32(
    device const float* input [[buffer(0)]],
    device const uchar* labels [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant CrossEntropyParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint col [[thread_position_in_grid]]
) {
    cross_entropy_gradient(input, labels, output, params, invalid, col);
}

kernel void normalized_exp_difference_shared_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(2)]],
    constant CrossEntropyParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint col [[thread_position_in_grid]]
) {
    cross_entropy_gradient(input, reinterpret_cast<device const uchar*>(input), output, params, invalid, col);
}
