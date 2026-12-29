#include "metal_common.h"

struct SimdgroupTiles {
    float a[32 * 16];
    float b[16 * 32];
    float product[32 * 32];
};

// Four 32-lane SIMD-groups each accumulate a 16 x 16 quadrant of the output.
// Compile separately so the other kernels do not depend on matrix instructions.
template<bool Fused, bool Batched = false>
inline void matmul_simdgroup_tile(
    device const float* left, device const float* right, device float* output, constant MatrixPair& params,
    uint2 group, uint tid, uint quadrant, threadgroup SimdgroupTiles& tiles,
    device const float* bias, constant MatmulBiasParams* fusion, bool weighted
) {
    const uint2 origin = group * 32u;
    const uint row = (quadrant / 2) * 16;
    const uint col = (quadrant % 2) * 16;
    threadgroup float* a = tiles.a;
    threadgroup float* b = tiles.b;
    // Kᵀ and Vᵀ from packed QKV have a large column stride. Stage the original
    // 32 x 16 slice in storage order and transpose each 8 x 8 load instead.
    const bool transpose_b = Batched && params.right.row_stride == 1 && params.right.col_stride > params.right.rows;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00;
    simdgroup_float8x8 c10 = c00;
    simdgroup_float8x8 c11 = c00;
    for (uint base = 0; base < uint(params.left.cols); base += 16) {
        // All lanes participate, including those padding the three tails with zero.
        for (uint i = tid; i < 512; i += 128) {
            a[i] = load_matmul_element(left, params.left, origin.y + i / 16, base + i % 16);
            b[i] = transpose_b
                ? load_matmul_element(right, params.right, base + i % 16, origin.x + i / 16)
                : load_matmul_element(right, params.right, base + i / 32, origin.x + i % 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, a + row * 16 + k, 16);
            simdgroup_load(a1, a + (row + 8) * 16 + k, 16);
            if (transpose_b) {
                simdgroup_load(b0, b + col * 16 + k, 16, ulong2(0), true);
                simdgroup_load(b1, b + (col + 8) * 16 + k, 16, ulong2(0), true);
            } else {
                simdgroup_load(b0, b + k * 32 + col, 32);
                simdgroup_load(b1, b + k * 32 + col + 8, 32);
            }
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint rows = uint(params.left.rows);
    const uint cols = uint(params.right.cols);
    // Ordinary full tiles can store directly to device memory.
    if (!Fused && !weighted && origin.y + 32 <= rows && origin.x + 32 <= cols) {
        device float* dst = output + (origin.y + row) * cols + origin.x + col;
        simdgroup_store(c00, dst, cols);
        simdgroup_store(c01, dst + 8, cols);
        simdgroup_store(c10, dst + 8 * cols, cols);
        simdgroup_store(c11, dst + 8 * cols + 8, cols);
        return;
    }

    // Scatter only valid elements, applying row bias without relying on the SIMD lane layout.
    threadgroup float* dst = tiles.product + row * 32 + col;
    simdgroup_store(c00, dst, 32);
    simdgroup_store(c01, dst + 8, 32);
    simdgroup_store(c10, dst + 8 * 32, 32);
    simdgroup_store(c11, dst + 8 * 32 + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 32; i += 128) {
        const uint y = origin.y + i / 32;
        const uint x = origin.x + i % 32;
        if (y < rows && x < cols) {
            const float sum = tiles.product[i];
            output[y * cols + x] = Fused ? add_product_bias(sum, bias, *fusion, y) : matmul_result(sum, weighted);
        }
    }
}

kernel void matmul_simdgroup_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint quadrant [[simdgroup_index_in_threadgroup]]
) {
    threadgroup SimdgroupTiles tiles;
    matmul_simdgroup_tile<false>(left, right, output, params, group, tid, quadrant, tiles, nullptr, nullptr, false);
}

kernel void matmul_bias_simdgroup_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatmulBiasParams& params [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint quadrant [[simdgroup_index_in_threadgroup]]
) {
    threadgroup SimdgroupTiles tiles;
    matmul_simdgroup_tile<true>(left, right, output, params.inputs, group, tid, quadrant, tiles, bias, &params, false);
}

inline void batched_matmul_simdgroup_tile(
    device const float* left, device const float* right, device float* output, constant BatchedMatmulParams& params,
    uint3 group, uint tid, uint quadrant, threadgroup SimdgroupTiles& tiles
) {
    const uint3 offsets = matmul_offsets(params, group.z);
    matmul_simdgroup_tile<false, true>(left + offsets.x, right + offsets.y, output + offsets.z,
                                       params.inputs, group.xy, tid, quadrant, tiles, nullptr, nullptr, params.weighted != 0);
}

kernel void batched_matmul_simdgroup_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchedMatmulParams& params [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint quadrant [[simdgroup_index_in_threadgroup]]
) {
    threadgroup SimdgroupTiles tiles;
    batched_matmul_simdgroup_tile(left, right, output, params, group, tid, quadrant, tiles);
}

// Packed views share one buffer binding but have independent slice offsets and matrix strides.
kernel void batched_matmul_shared_simdgroup_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(2)]],
    constant BatchedMatmulParams& params [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint quadrant [[simdgroup_index_in_threadgroup]]
) {
    threadgroup SimdgroupTiles tiles;
    batched_matmul_simdgroup_tile(input, input, output, params, group, tid, quadrant, tiles);
}
