#include "metal_common.h"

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
    int row_width;
};

// The engine snapshots shifted overlaps before dispatch. Each destination has one writer.
inline void add_scaled_element(device float* dst, device const float* src, constant InplaceParams& params, uint index) {
    if (index < uint(params.count)) {
        const uint source = params.row_width == 0 ? index : index % uint(params.row_width);
        dst[params.dst_offset + int(index)] += params.alpha * src[params.src_offset + int(source)];
    }
}

kernel void add_scaled_inplace_f32(device const float* src [[buffer(0)]], device float* dst [[buffer(2)]], constant InplaceParams& params [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    add_scaled_element(dst, src, params, index);
}

kernel void add_scaled_inplace_shared_f32(device float* data [[buffer(2)]], constant InplaceParams& params [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    add_scaled_element(data, data, params, index);
}

kernel void guarded_add_scaled_inplace_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(2)]],
    constant InplaceParams& params [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    if (atomic_load_explicit(invalid, memory_order_relaxed) == 0u) {
        add_scaled_element(dst, src, params, index);
    }
}

kernel void guarded_add_scaled_inplace_shared_f32(device float* data [[buffer(2)]], constant InplaceParams& params [[buffer(3)]], device atomic_uint* invalid [[buffer(4)]], uint index [[thread_position_in_grid]]) {
    if (atomic_load_explicit(invalid, memory_order_relaxed) == 0u) {
        add_scaled_element(data, data, params, index);
    }
}
