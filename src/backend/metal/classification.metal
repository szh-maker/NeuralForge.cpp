#include "metal_common.h"

kernel void argmax_columns_f32(
    device const float* scores [[buffer(0)]],
    device ulong* output [[buffer(2)]],
    constant MatrixLayout& layout [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint col [[thread_position_in_grid]]
) {
    if (col >= uint(layout.cols)) {
        return;
    }
    float maximum;
    const int prediction = column_argmax(scores, layout, int(col), maximum);
    if (!isfinite(maximum)) {
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    output[col] = ulong(prediction);
}

struct ClassPair {
    int truth;
    int prediction;
};

inline bool classify_column(
    device const float* scores, device const uchar* labels, constant ClassificationParams& params,
    int col, thread ClassPair& pair
) {
    float maximum;
    pair.prediction = column_argmax(scores, params.inputs.left, col, maximum);
    ClassWeights target;
    if (!isfinite(maximum) || !read_class_weights<true>(labels, params, col, pair.prediction, target)) {
        return false;
    }
    pair.truth = target.label;
    return true;
}

// Count directly from each column without allocating a batch of predictions.
// The number of columns is bounded by INT_MAX, so all partial counts fit in uint.
inline void count_correct_group(
    device const float* scores, device const uchar* labels, device ulong* output, constant ClassificationParams& params,
    device atomic_uint* invalid, uint lane, uint width, threadgroup uint* partials
) {
    uint correct = 0;
    for (uint col = lane; col < uint(params.inputs.left.cols); col += width) {
        ClassPair pair;
        if (!classify_column(scores, labels, params, int(col), pair)) {
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            continue;  // All lanes must reach the barriers below.
        }
        correct += uint(pair.prediction == pair.truth);
    }

    partials[lane] = correct;
    for (uint stride = width / 2; stride > 0; stride >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) {
            partials[lane] += partials[lane + stride];
        }
    }
    if (lane == 0) {
        output[0] = ulong(partials[0]);
    }
}

kernel void count_correct_f32(
    device const float* scores [[buffer(0)]],
    device const uchar* labels [[buffer(1)]],
    device ulong* output [[buffer(2)]],
    constant ClassificationParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup uint partials[256];
    count_correct_group(scores, labels, output, params, invalid, lane, width, partials);
}

kernel void count_correct_shared_f32(
    device const float* scores [[buffer(0)]],
    device ulong* output [[buffer(2)]],
    constant ClassificationParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup uint partials[256];
    count_correct_group(scores, reinterpret_cast<device const uchar*>(scores), output, params, invalid, lane, width, partials);
}

// Each size_t cell starts at zero. At most INT_MAX columns can hit one cell,
// so a 32-bit atomic increment of its low word cannot carry into the high word.
struct ClassCount {
    atomic_uint low;
    uint high;
};
static_assert(sizeof(ClassCount) == sizeof(ulong));

inline void record_prediction(
    device const float* scores, device const uchar* labels, device ClassCount* counts,
    constant ClassificationParams& params, device atomic_uint* invalid, uint col
) {
    if (col >= uint(params.inputs.left.cols)) {
        return;
    }
    ClassPair pair;
    if (!classify_column(scores, labels, params, int(col), pair)) {
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    const int index = pair.truth * params.inputs.left.rows + pair.prediction;
    atomic_fetch_add_explicit(&counts[index].low, 1u, memory_order_relaxed);
}

kernel void confusion_matrix_f32(
    device const float* scores [[buffer(0)]],
    device const uchar* labels [[buffer(1)]],
    device ClassCount* counts [[buffer(2)]],
    constant ClassificationParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint col [[thread_position_in_grid]]
) {
    record_prediction(scores, labels, counts, params, invalid, col);
}

kernel void confusion_matrix_shared_f32(
    device const float* scores [[buffer(0)]],
    device ClassCount* counts [[buffer(2)]],
    constant ClassificationParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint col [[thread_position_in_grid]]
) {
    record_prediction(scores, reinterpret_cast<device const uchar*>(scores), counts, params, invalid, col);
}
