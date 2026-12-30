#include "metal_common.h"

struct EmbeddingParams {
    uint vocab_size;
    uint tokens;
    uint width;
    uint values_offset;
    uint ids_offset;
};

// Validate before narrowing the 64-bit ID. A sentinel suppresses padding lanes and invalid rows.
inline uint embedding_row(device const ulong* ids, constant EmbeddingParams& params, uint2 position, device atomic_uint* invalid) {
    if (position.x >= params.width || position.y >= params.tokens) {
        return params.vocab_size;
    }
    const ulong id = ids[params.ids_offset + position.y];
    if (id >= ulong(params.vocab_size)) {
        if (position.x == 0) {
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        }
        return params.vocab_size;
    }
    return uint(id);
}

// Copy the stored f32 bits, including signed zeros and NaN payloads.
inline void embedding_copy(
    device const uint* weight, device uint* output, constant EmbeddingParams& params, uint2 position, uint row
) {
    output[position.y * params.width + position.x] = weight[params.values_offset + row * params.width + position.x];
}

kernel void embedding_f32(
    device const uint* weight [[buffer(0)]],
    device const ulong* ids [[buffer(1)]],
    device uint* output [[buffer(2)]],
    constant EmbeddingParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint2 position [[thread_position_in_grid]]
) {
    const uint row = embedding_row(ids, params, position, invalid);
    if (row < params.vocab_size) {
        embedding_copy(weight, output, params, position, row);
    }
}

// Only the immutable snapshot validated for this vocabulary can reach the cached entry points.
kernel void embedding_cached_f32(
    device const uint* weight [[buffer(0)]],
    device const ulong* ids [[buffer(1)]],
    device uint* output [[buffer(2)]],
    constant EmbeddingParams& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    if (position.x < params.width && position.y < params.tokens) {
        embedding_copy(weight, output, params, position, uint(ids[params.ids_offset + position.y]));
    }
}

inline void embedding_add(
    device const float* dy, device atomic_uint* dw, constant EmbeddingParams& params, uint2 position, uint row
) {
    const float delta = dy[params.values_offset + position.y * params.width + position.x];
    device atomic_uint* dst = &dw[row * params.width + position.x];
    // Repeated IDs share an output row. Compare bits so NaNs cannot prevent a successful update.
    uint old = atomic_load_explicit(dst, memory_order_relaxed);
    uint next;
    do {
        next = as_type<uint>(as_type<float>(old) + delta);
    } while (!atomic_compare_exchange_weak_explicit(dst, &old, next, memory_order_relaxed, memory_order_relaxed));
}

kernel void embedding_backward_f32(
    device const float* dy [[buffer(0)]],
    device const ulong* ids [[buffer(1)]],
    device atomic_uint* dw [[buffer(2)]],
    constant EmbeddingParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint2 position [[thread_position_in_grid]]
) {
    const uint row = embedding_row(ids, params, position, invalid);
    if (row < params.vocab_size) {
        embedding_add(dy, dw, params, position, row);
    }
}

kernel void embedding_backward_cached_f32(
    device const float* dy [[buffer(0)]],
    device const ulong* ids [[buffer(1)]],
    device atomic_uint* dw [[buffer(2)]],
    constant EmbeddingParams& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    if (position.x < params.width && position.y < params.tokens) {
        embedding_add(dy, dw, params, position, uint(ids[params.ids_offset + position.y]));
    }
}

// One 32 x [1,8] threadgroup owns 32 adjacent features of one distinct ID.
// The immutable packing stores G, G (ID, begin, end) triples, then token positions.
kernel void embedding_backward_grouped_f32(
    device const float* dy [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device float* dw [[buffer(2)]],
    constant EmbeddingParams& params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]]
) {
    threadgroup float partial[8][32];
    device const uint* group = packed + 1 + 3u * tile.y;
    device const uint* positions = packed + 1 + 3u * packed[0];
    const uint col = 32 * tile.x + tid.x;
    float sum = 0.0f;
    if (col < params.width) {
        for (uint i = group[1] + tid.y; i < group[2]; i += size.y) {
            sum += dy[params.values_offset + positions[i] * params.width + col];
        }
    }
    // The branch is uniform across the entire tile, including padded columns.
    if (size.y > 1) {
        partial[tid.y][tid.x] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid.y == 0) {
            for (uint lane = 1; lane < size.y; ++lane) {
                sum += partial[lane][tid.x];
            }
        }
    }
    if (tid.y == 0 && col < params.width) {
        dw[group[0] * params.width + col] = sum;
    }
}
