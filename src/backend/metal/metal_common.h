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

inline int matrix_index(constant MatrixLayout& layout, int row, int col) {
    return layout.offset + row * layout.row_stride + col * layout.col_stride;
}

inline void add_compensated(float value, thread float& sum, thread float& correction) {
    const float adjusted = value - correction;
    const float next = sum + adjusted;
    correction = isfinite(next) ? (next - sum) - adjusted : 0.0f;
    sum = next;
}
