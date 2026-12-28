#include "metal_common.h"

struct CausalSoftmaxParams {
    MatrixPair inputs;
    MatrixBatch scores;
    MatrixBatch dy;
    uint heads;
    float scale;
};

inline int causal_row_base(constant MatrixLayout& layout, constant MatrixBatch& batch, uint heads, uint row) {
    const uint slice = row / uint(layout.rows);
    return batch.offset + int(slice / heads) * batch.batch_stride + int(slice % heads) * batch.head_stride
         + int(row % uint(layout.rows)) * layout.row_stride;
}

struct CausalStats {
    float maximum;
    float minimum;
    float peak_low;
    float peak_high;
    float largest_dy;
    float mass;
};

struct CausalWorkspace {
    CausalStats rows[256];
    float sums[256];
};

template<bool Gradient>
inline CausalStats merge_causal_stats(CausalStats a, CausalStats b) {
    if (b.maximum > a.maximum || isnan(b.maximum)) {
        a.maximum = b.maximum;
        a.peak_low = b.peak_low;
        a.peak_high = b.peak_high;
    } else if (Gradient && b.maximum == a.maximum) {
        a.peak_low = min(a.peak_low, b.peak_low);
        a.peak_high = max(a.peak_high, b.peak_high);
    }
    if (Gradient) {
        a.minimum = min(a.minimum, b.minimum);
        a.largest_dy = max(a.largest_dy, b.largest_dy);
        a.mass += b.mass;
    }
    return a;
}

// One threadgroup owns a query row. All reductions read only the visible prefix.
template<bool Gradient>
inline void causal_softmax_row(
    device const float* input, device const float* dy, device float* output,
    constant CausalSoftmaxParams& params, uint row, uint lane, uint width, threadgroup CausalWorkspace& workspace
) {
    const int length = params.inputs.left.cols;
    const int query = int(row % uint(length));
    const int base = causal_row_base(params.inputs.left, params.scores, params.heads, row);
    const int dy_base = Gradient ? causal_row_base(params.inputs.right, params.dy, params.heads, row) : 0;
    const int stride = params.inputs.left.col_stride;
    const int dy_stride = params.inputs.right.col_stride;
    output += row * uint(length);

    // Zero-probability keys contribute neither to the mean nor to its scaling.
    CausalStats stats{-INFINITY, INFINITY, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int key = int(lane); key <= query; key += int(width)) {
        const float value = input[base + key * stride];
        const float upstream = Gradient && value != 0.0f ? dy[dy_base + key * dy_stride] : 0.0f;
        stats = merge_causal_stats<Gradient>(stats, {value, value, upstream, upstream, fabs(upstream), value});
    }
    workspace.rows[lane] = stats;
    for (uint step = width / 2; step != 0; step /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < step) {
            stats = merge_causal_stats<Gradient>(stats, workspace.rows[lane + step]);
            workspace.rows[lane] = stats;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    stats = workspace.rows[0];
    // Center on the peak to preserve tiny gradients near saturation. The
    // midpoint treats tied peaks symmetrically, independent of their order.
    const float anchor = stats.peak_low == stats.peak_high
        ? stats.peak_low : 0.5f * stats.peak_low + 0.5f * stats.peak_high;
    const float guard = stats.largest_dy > MAXFLOAT * 0.25f ? 0.25f : 1.0f;
    const float origin = anchor * guard;
    // A small probability times a tiny upstream gradient may underflow before
    // a large scale can restore it. Here even the largest scaled gap fits.
    const bool early = params.scale > 1.0f && stats.largest_dy <= 0.25f;
    const float before = early ? params.scale : 1.0f;
    const float amplify = early ? 1.0f : max(1.0f, params.scale);
    const float restore = min(1.0f, params.scale) / guard;

    float sum = 0.0f;
    float correction = 0.0f;
    for (int key = int(lane); key <= query; key += int(width)) {
        const float value = input[base + key * stride];
        if (Gradient) {
            if (value != 0.0f) {
                const float centered = (dy[dy_base + key * dy_stride] * guard - origin) * before;
                add_compensated(value * centered, sum, correction);
            }
        } else {
            // Shift before scaling. Opposite finite extremes can overflow the
            // difference even when the scaled gap is representable.
            const float gap = value - stats.maximum;
            const float shifted = isinf(gap) && params.scale < 1.0f
                ? value * params.scale - stats.maximum * params.scale : gap * params.scale;
            const float weight = exp(shifted);
            output[key] = weight;
            add_compensated(weight, sum, correction);
        }
    }
    workspace.sums[lane] = sum;
    for (uint step = width / 2; step != 0; step /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < step) {
            workspace.sums[lane] += workspace.sums[lane + step];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = workspace.sums[0];
    const float mean = Gradient && stats.mass != 0.0f ? sum / stats.mass : 0.0f;
    // A rounded tree sum can make scale * p exceed 1 when scale equals the
    // number of equal weights. Use the exact count for that coefficient.
    const bool uniform_row = stats.minimum == stats.maximum;
    for (int key = int(lane); key < length; key += int(width)) {
        if (key > query) {
            output[key] = 0.0f;
        } else if (Gradient) {
            const float p = input[base + key * stride];
            const float centered = (dy[dy_base + key * dy_stride] * guard - origin) * before;
            const float weight = uniform_row ? amplify / float(query + 1) : p / stats.mass * amplify;
            output[key] = p == 0.0f ? 0.0f : weight * (centered - mean) * restore;
        } else {
            output[key] /= sum;
        }
    }
}

kernel void causal_softmax_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(2)]],
    constant CausalSoftmaxParams& params [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup CausalWorkspace workspace;
    causal_softmax_row<false>(input, nullptr, output, params, row, lane, width, workspace);
}

kernel void causal_softmax_backward_f32(
    device const float* probabilities [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant CausalSoftmaxParams& params [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup CausalWorkspace workspace;
    causal_softmax_row<true>(probabilities, dy, output, params, row, lane, width, workspace);
}

kernel void causal_softmax_backward_shared_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(2)]],
    constant CausalSoftmaxParams& params [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup CausalWorkspace workspace;
    causal_softmax_row<true>(input, input, output, params, row, lane, width, workspace);
}
