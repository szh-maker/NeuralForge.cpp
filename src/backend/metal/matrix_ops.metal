#include "metal_common.h"

// Each thread computes one element of C[M,N] = A[M,K] * B[K,N].
inline void matmul_element(
    device const float* left, device const float* right, device float* output,
    constant MatrixPair& params, uint2 position
) {
    if (position.x >= uint(params.right.cols) || position.y >= uint(params.left.rows)) {
        return;
    }
    const int row = int(position.y);
    const int col = int(position.x);
    const int a = params.left.offset + row * params.left.row_stride;
    const int b = params.right.offset + col * params.right.col_stride;
    float sum = 0.0f;
    for (int k = 0; k < params.left.cols; ++k) {
        sum += left[a + k * params.left.col_stride] * right[b + k * params.right.row_stride];
    }
    output[row * params.right.cols + col] = sum;
}

kernel void matmul_f32(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    matmul_element(left, right, output, params, position);
}

// Metal forbids aliasing device buffers in separate kernel arguments.
kernel void matmul_shared_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant MatrixPair& params [[buffer(3)]], uint2 position [[thread_position_in_grid]]) {
    matmul_element(input, input, output, params, position);
}

// Y[row,col] = X[row,col] + bias[row,0].
inline void add_bias_element(
    device const float* input, device const float* bias, device float* output,
    constant MatrixPair& params, uint2 position
) {
    if (position.x >= uint(params.left.cols) || position.y >= uint(params.left.rows)) {
        return;
    }
    const int row = int(position.y);
    const int col = int(position.x);
    const int x = matrix_index(params.left, row, col);
    const int b = matrix_index(params.right, row, 0);
    output[row * params.left.cols + col] = input[x] + bias[b];
}

kernel void add_column_bias_f32(
    device const float* input [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant MatrixPair& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    add_bias_element(input, bias, output, params, position);
}

kernel void add_column_bias_shared_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant MatrixPair& params [[buffer(3)]], uint2 position [[thread_position_in_grid]]) {
    add_bias_element(input, input, output, params, position);
}

// One thread sums a row in logical column order, including repeated broadcast values.
kernel void sum_columns_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant MatrixLayout& layout [[buffer(3)]], uint row [[thread_position_in_grid]]) {
    if (row >= uint(layout.rows)) {
        return;
    }
    const int start = layout.offset + int(row) * layout.row_stride;
    float sum = 0.0f;
    for (int col = 0; col < layout.cols; ++col) {
        sum += input[start + col * layout.col_stride];
    }
    output[row] = sum;
}

struct InplaceParams {
    int count;
    int dst_offset;
    int src_offset;
    float alpha;
};

// The engine snapshots shifted overlaps before dispatch. Each destination has one writer.
inline void add_scaled_element(device float* dst, device const float* src, constant InplaceParams& params, uint index) {
    if (index < uint(params.count)) {
        dst[params.dst_offset + int(index)] += params.alpha * src[params.src_offset + int(index)];
    }
}

kernel void add_scaled_inplace_f32(device const float* src [[buffer(0)]], device float* dst [[buffer(2)]], constant InplaceParams& params [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    add_scaled_element(dst, src, params, index);
}

kernel void add_scaled_inplace_shared_f32(device float* data [[buffer(2)]], constant InplaceParams& params [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    add_scaled_element(data, data, params, index);
}
