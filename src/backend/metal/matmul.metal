#include "metal_common.h"

inline bool in_product(constant MatrixPair& params, uint2 position) {
    return position.x < uint(params.right.cols) && position.y < uint(params.left.rows);
}

// Each thread computes one element of C[M,N] = A[M,K] * B[K,N].
inline float matmul_dot(device const float* left, device const float* right, constant MatrixPair& params, uint2 position) {
    const int row = int(position.y);
    const int col = int(position.x);
    const int a = params.left.offset + row * params.left.row_stride;
    const int b = params.right.offset + col * params.right.col_stride;
    float sum = 0.0f;
    for (int k = 0; k < params.left.cols; ++k) {
        sum += left[a + k * params.left.col_stride] * right[b + k * params.right.row_stride];
    }
    return sum;
}

kernel void matmul_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    if (in_product(params, position)) {
        output[position.y * uint(params.right.cols) + position.x] = matmul_dot(left, right, params, position);
    }
}

// Metal forbids aliasing device buffers in separate kernel arguments.
kernel void matmul_shared_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant MatrixPair& params [[buffer(3)]], uint2 position [[thread_position_in_grid]]) {
    if (in_product(params, position)) {
        output[position.y * uint(params.right.cols) + position.x] = matmul_dot(input, input, params, position);
    }
}

kernel void matmul_bias_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatmulBiasParams& params [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    uint2 position [[thread_position_in_grid]]
) {
    if (in_product(params.inputs, position)) {
        const float sum = matmul_dot(left, right, params.inputs, position);
        output[position.y * uint(params.inputs.right.cols) + position.x] = add_product_bias(sum, bias, params, position.y);
    }
}

// Dispatch full 16 x 16 groups. Each value loaded from a source tile serves 16 dot products.
constant uint matmul_tile = 16;
struct MatmulTiles {
    float a[matmul_tile][matmul_tile + 1];
    float b[matmul_tile][matmul_tile + 1];
};

inline float matmul_tiled_dot(
    device const float* left, device const float* right, constant MatrixPair& params,
    uint2 position, uint2 lane, threadgroup MatmulTiles& tiles
) {
    // Follow the unit stride on transposed views. Padding separates adjacent rows in shared memory.
    const uint2 load_a = params.left.row_stride == 1 ? lane.yx : lane;
    const uint2 load_b = params.right.row_stride == 1 ? lane.yx : lane;
    const uint row = position.y - lane.y + load_a.y;
    const uint col = position.x - lane.x + load_b.x;
    const uint depth = uint(params.left.cols);
    float sum = 0.0f;
    for (uint base = 0; base < depth; base += matmul_tile) {
        // Edge lanes still load their part of the tile and participate in both barriers.
        const uint ka = base + load_a.x;
        const uint kb = base + load_b.y;
        tiles.a[load_a.y][load_a.x] = row < uint(params.left.rows) && ka < depth
            ? left[matrix_index(params.left, int(row), int(ka))] : 0.0f;
        tiles.b[load_b.y][load_b.x] = col < uint(params.right.cols) && kb < depth
            ? right[matrix_index(params.right, int(kb), int(col))] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < matmul_tile; ++k) {
            sum += tiles.a[lane.y][k] * tiles.b[k][lane.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return sum;
}

kernel void matmul_tiled_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles;
    const float sum = matmul_tiled_dot(left, right, params, position, lane, tiles);
    if (in_product(params, position)) {
        output[position.y * uint(params.right.cols) + position.x] = sum;
    }
}

kernel void matmul_bias_tiled_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatmulBiasParams& params [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    uint2 position [[thread_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles;
    const float sum = matmul_tiled_dot(left, right, params.inputs, position, lane, tiles);
    if (in_product(params.inputs, position)) {
        output[position.y * uint(params.inputs.right.cols) + position.x] = add_product_bias(sum, bias, params, position.y);
    }
}

// Each lane computes Width rows by Width columns, spaced 16 elements apart.
// Adjacent lanes still access adjacent columns. Both variants keep K in order.
template<uint Width, bool Fused>
inline void matmul_register_tile(
    device const float* left, device const float* right, device float* output, constant MatrixPair& params,
    uint2 group, uint2 lane, threadgroup MatmulTiles* tiles, device const float* bias, constant MatmulBiasParams* fusion, bool weighted
) {
    const uint2 origin = group * (Width * matmul_tile);
    const uint2 load_a = params.left.row_stride == 1 ? lane.yx : lane;
    const uint2 load_b = params.right.row_stride == 1 ? lane.yx : lane;
    const uint a_row = origin.y + load_a.y;
    const uint b_col = origin.x + load_b.x;
    vec<float, Width> sums[Width] = {};
    for (uint base = 0; base < uint(params.left.cols); base += matmul_tile) {
        const uint ka = base + load_a.x;
        const uint kb = base + load_b.y;
        #pragma unroll
        for (uint i = 0; i < Width; ++i) {
            tiles[i].a[load_a.y][load_a.x] = load_matmul_element(left, params.left, a_row + i * matmul_tile, ka);
            tiles[i].b[load_b.y][load_b.x] = load_matmul_element(right, params.right, kb, b_col + i * matmul_tile);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < matmul_tile; ++k) {
            vec<float, Width> b;
            #pragma unroll
            for (uint j = 0; j < Width; ++j) {
                b[j] = tiles[j].b[k][lane.x];
            }
            #pragma unroll
            for (uint i = 0; i < Width; ++i) {
                sums[i] += tiles[i].a[lane.y][k] * b;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // All lanes finish both barriers before masking a partial output tile.
    const uint cols = uint(params.right.cols);
    #pragma unroll
    for (uint i = 0; i < Width; ++i) {
        const uint row = origin.y + lane.y + i * matmul_tile;
        if (row < uint(params.left.rows)) {
            #pragma unroll
            for (uint j = 0; j < Width; ++j) {
                const uint col = origin.x + lane.x + j * matmul_tile;
                if (col < cols) {
                    const float sum = sums[i][j];
                    output[row * cols + col] = Fused ? add_product_bias(sum, bias, *fusion, row) : matmul_result(sum, weighted);
                }
            }
        }
    }
}

kernel void matmul_register_tiled_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles[2];
    matmul_register_tile<2, false>(left, right, output, params, group, lane, tiles, nullptr, nullptr, false);
}

kernel void matmul_register_tiled_4x4_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles[4];
    matmul_register_tile<4, false>(left, right, output, params, group, lane, tiles, nullptr, nullptr, false);
}

kernel void matmul_bias_register_tiled_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatmulBiasParams& params [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles[2];
    matmul_register_tile<2, true>(left, right, output, params.inputs, group, lane, tiles, bias, &params, false);
}

kernel void matmul_bias_register_tiled_4x4_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatmulBiasParams& params [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles[4];
    matmul_register_tile<4, true>(left, right, output, params.inputs, group, lane, tiles, bias, &params, false);
}

// Batch addressing stays outside the dot product and the tile loading loops.
inline void batched_matmul_element(
    device const float* left, device const float* right, device float* output,
    constant BatchedMatmulParams& params, uint3 position
) {
    if (in_product(params.inputs, position.xy)) {
        const uint3 offsets = matmul_offsets(params, position.z);
        const uint index = offsets.z + position.y * uint(params.inputs.right.cols) + position.x;
        const float sum = matmul_dot(left + offsets.x, right + offsets.y, params.inputs, position.xy);
        output[index] = matmul_result(sum, params.weighted != 0);
    }
}

kernel void batched_matmul_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchedMatmulParams& params [[buffer(3)]],
    uint3 position [[thread_position_in_grid]]
) {
    batched_matmul_element(left, right, output, params, position);
}

kernel void batched_matmul_shared_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant BatchedMatmulParams& params [[buffer(3)]], uint3 position [[thread_position_in_grid]]) {
    batched_matmul_element(input, input, output, params, position);
}

inline void batched_matmul_tiled_element(
    device const float* left, device const float* right, device float* output, constant BatchedMatmulParams& params,
    uint3 position, uint2 lane, threadgroup MatmulTiles& tiles
) {
    const uint3 offsets = matmul_offsets(params, position.z);
    const float sum = matmul_tiled_dot(left + offsets.x, right + offsets.y, params.inputs, position.xy, lane, tiles);
    if (in_product(params.inputs, position.xy)) {
        output[offsets.z + position.y * uint(params.inputs.right.cols) + position.x] = matmul_result(sum, params.weighted != 0);
    }
}

kernel void batched_matmul_tiled_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchedMatmulParams& params [[buffer(3)]],
    uint3 position [[thread_position_in_grid]],
    uint3 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles;
    batched_matmul_tiled_element(left, right, output, params, position, lane.xy, tiles);
}

kernel void batched_matmul_shared_tiled_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(2)]],
    constant BatchedMatmulParams& params [[buffer(3)]],
    uint3 position [[thread_position_in_grid]],
    uint3 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles;
    batched_matmul_tiled_element(input, input, output, params, position, lane.xy, tiles);
}

kernel void batched_matmul_register_tiled_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchedMatmulParams& params [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles[2];
    const uint3 offsets = matmul_offsets(params, group.z);
    matmul_register_tile<2, false>(left + offsets.x, right + offsets.y, output + offsets.z,
                                   params.inputs, group.xy, lane.xy, tiles, nullptr, nullptr, params.weighted != 0);
}

kernel void batched_matmul_register_tiled_4x4_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant BatchedMatmulParams& params [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 lane [[thread_position_in_threadgroup]]
) {
    threadgroup MatmulTiles tiles[4];
    const uint3 offsets = matmul_offsets(params, group.z);
    matmul_register_tile<4, false>(left + offsets.x, right + offsets.y, output + offsets.z,
                                   params.inputs, group.xy, lane.xy, tiles, nullptr, nullptr, params.weighted != 0);
}
