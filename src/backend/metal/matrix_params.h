#pragma once

#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>

#include <neuralforge/core/tensor_layout.h>

namespace neuralforge::detail::metal {

inline constexpr auto matrix_index_limit = std::numeric_limits<std::int32_t>::max();

// 与 metal_common.h 中的矩阵布局一致，偏移和步长均以元素为单位。
struct MatrixLayout {
    std::int32_t rows;
    std::int32_t cols;
    std::int32_t offset;
    std::int32_t row_stride;
    std::int32_t col_stride;
};

struct MatrixPair {
    MatrixLayout left;
    MatrixLayout right;
};

struct ScaledPair {
    MatrixPair inputs;
    float factor;
};

struct InplaceParams {
    std::int32_t count;
    std::int32_t dst_offset;
    std::int32_t src_offset;
    float alpha;
};

static_assert(sizeof(MatrixLayout) == 5 * sizeof(std::int32_t));
static_assert(sizeof(MatrixPair) == 2 * sizeof(MatrixLayout));
static_assert(sizeof(ScaledPair) == sizeof(MatrixPair) + sizeof(float));
static_assert(sizeof(InplaceParams) == 4 * sizeof(std::int32_t));

// 两个连续视图可以是任意秩。线程索引按元素平铺，需同时检查偏移后的末尾地址。
[[nodiscard]] inline std::optional<InplaceParams> inplace_params(const TensorLayout& dst, const TensorLayout& src, float alpha) noexcept {
    assert(dst.shape() == src.shape() && !dst.shape().empty());
    assert(dst.is_contiguous() && src.is_contiguous());
    const auto count = dst.shape().numel();
    if (count > matrix_index_limit || dst.address_bounds()->last > matrix_index_limit || src.address_bounds()->last > matrix_index_limit) {
        return std::nullopt;
    }
    return InplaceParams{static_cast<std::int32_t>(count), static_cast<std::int32_t>(dst.offset()),
                         static_cast<std::int32_t>(src.offset()), alpha};
}

// 输入是已绑定的非空二维视图。广播后的逻辑尺寸可能远大于实际地址跨度。
[[nodiscard]] inline std::optional<MatrixLayout> matrix_layout(const TensorLayout& layout) noexcept {
    const auto dims = layout.shape().dimensions();
    assert(dims.size() == 2 && !layout.shape().empty());
    if (dims[0] > matrix_index_limit || dims[1] > matrix_index_limit || layout.address_bounds()->last > matrix_index_limit) {
        return std::nullopt;
    }
    // 非单例轴的步长绝对值不超过地址跨度，单例轴的步长可能任意大。
    const auto strides = layout.strides();
    return MatrixLayout{static_cast<std::int32_t>(dims[0]), static_cast<std::int32_t>(dims[1]),
                        static_cast<std::int32_t>(layout.offset()),
                        dims[0] == 1 ? 0 : static_cast<std::int32_t>(strides[0]),
                        dims[1] == 1 ? 0 : static_cast<std::int32_t>(strides[1])};
}

[[nodiscard]] inline std::optional<MatrixPair> matmul_params(const TensorLayout& left, const TensorLayout& right) noexcept {
    const auto a = matrix_layout(left);
    const auto b = matrix_layout(right);
    if (!a || !b || a->rows > matrix_index_limit / b->cols) {
        return std::nullopt;
    }
    assert(a->cols == b->rows);
    return MatrixPair{*a, *b};
}

// 逐元素与沿列运算用左侧矩阵的形状计算平铺索引。形状关系由引擎校验。
[[nodiscard]] inline std::optional<MatrixPair> matrix_pair(const TensorLayout& input, const TensorLayout& other) noexcept {
    const auto a = matrix_layout(input);
    const auto b = matrix_layout(other);
    if (!a || !b || input.shape().numel() > matrix_index_limit) {
        return std::nullopt;
    }
    return MatrixPair{*a, *b};
}

} // namespace neuralforge::detail::metal
