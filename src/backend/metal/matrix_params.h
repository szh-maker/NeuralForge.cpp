#pragma once

#include <cassert>
#include <cstddef>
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

struct MatmulBiasParams {
    MatrixPair inputs;
    MatrixLayout bias;
    std::uint32_t positive;
};

struct MatrixBatch {
    std::int32_t offset;
    std::int32_t batch_stride;
    std::int32_t head_stride;
};

struct BatchedMatmulParams {
    MatrixPair inputs;
    MatrixBatch left;
    MatrixBatch right;
    std::uint32_t heads;
    std::uint32_t matrices;
    std::uint32_t weighted;
};

struct HeadLayoutParams {
    std::uint32_t heads;
    std::uint32_t tokens;
    std::uint32_t width;
    std::uint32_t rows;
    std::uint32_t q_offset;
    std::uint32_t k_offset;
    std::uint32_t v_offset;
};

struct CausalSoftmaxParams {
    MatrixPair inputs;
    MatrixBatch scores;
    MatrixBatch dy;
    std::uint32_t heads;
    float scale;
};

struct LayerNormParams {
    std::uint32_t rows;
    std::uint32_t cols;
    std::uint32_t input_offset;
    std::uint32_t gamma_offset;
    std::uint32_t aux_offset;
    float epsilon;
};

struct GatherParams {
    MatrixLayout input;
    std::int32_t columns;
    std::uint32_t element_bytes;
};

struct EmbeddingParams {
    std::uint32_t vocab_size;
    std::uint32_t tokens;
    std::uint32_t width;
    std::uint32_t values_offset;
    std::uint32_t ids_offset;
};

struct ScaledPair {
    MatrixPair inputs;
    float factor;
};

struct ClassificationParams {
    MatrixPair inputs;
    std::uint32_t index_bytes;
    std::uint32_t signed_index;
};

struct CrossEntropyParams {
    ClassificationParams classes;
    float divisor;
};

// slot 为零时读回单批统计，延迟模式下第零项只保存整组校验标记。
struct BatchParams {
    CrossEntropyParams loss;
    std::uint32_t slot;
};
static_assert(sizeof(BatchParams) == 56 && offsetof(BatchParams, slot) == 52);

// 对应 cross_entropy.metal 的 BatchStats，所有列的计数不超过 matrix_index_limit。
struct BatchStats {
    std::uint32_t invalid;
    float loss;
    std::uint32_t correct;
};

struct InplaceParams {
    std::int32_t count;
    std::int32_t dst_offset;
    std::int32_t src_offset;
    float alpha;
    std::int32_t row_width;
};

static_assert(sizeof(MatrixLayout) == 5 * sizeof(std::int32_t));
static_assert(sizeof(MatrixPair) == 2 * sizeof(MatrixLayout));
static_assert(sizeof(MatmulBiasParams) == sizeof(MatrixPair) + sizeof(MatrixLayout) + sizeof(std::uint32_t));
static_assert(sizeof(MatrixBatch) == 3 * sizeof(std::int32_t));
static_assert(sizeof(BatchedMatmulParams) == sizeof(MatrixPair) + 2 * sizeof(MatrixBatch) + 3 * sizeof(std::uint32_t));
static_assert(sizeof(HeadLayoutParams) == 7 * sizeof(std::uint32_t));
static_assert(sizeof(CausalSoftmaxParams) == sizeof(MatrixPair) + 2 * sizeof(MatrixBatch) + sizeof(std::uint32_t) + sizeof(float));
static_assert(sizeof(LayerNormParams) == 5 * sizeof(std::uint32_t) + sizeof(float));
static_assert(sizeof(GatherParams) == sizeof(MatrixLayout) + 2 * sizeof(std::uint32_t));
static_assert(sizeof(EmbeddingParams) == 5 * sizeof(std::uint32_t));
static_assert(sizeof(ScaledPair) == sizeof(MatrixPair) + sizeof(float));
static_assert(sizeof(ClassificationParams) == sizeof(MatrixPair) + 2 * sizeof(std::uint32_t));
static_assert(sizeof(CrossEntropyParams) == sizeof(ClassificationParams) + sizeof(float));
static_assert(sizeof(BatchStats) == 12 && offsetof(BatchStats, loss) == 4 && offsetof(BatchStats, correct) == 8);
static_assert(sizeof(InplaceParams) == 5 * sizeof(std::int32_t));

// 连续输入按元素平铺。独立的广播行按列读取，保留原始偏移。
[[nodiscard]] inline std::optional<InplaceParams> inplace_params(const TensorLayout& dst, const TensorLayout& src, float alpha) noexcept {
    assert(dst.shape() == src.shape() && !dst.shape().empty());
    assert(dst.is_contiguous());
    const bool broadcast = src.is_broadcast_row();
    if (!broadcast && !src.is_contiguous()) {
        return std::nullopt;
    }
    const auto count = dst.shape().numel();
    if (count > matrix_index_limit || dst.address_bounds()->last > matrix_index_limit || src.address_bounds()->last > matrix_index_limit) {
        return std::nullopt;
    }
    return InplaceParams{static_cast<std::int32_t>(count), static_cast<std::int32_t>(dst.offset()),
                         static_cast<std::int32_t>(src.offset()), alpha,
                         broadcast ? static_cast<std::int32_t>(src.shape().dimensions()[1]) : 0};
}

// 末两轴定义矩阵。地址上限覆盖整张视图，包括批次和头维度的偏移。
[[nodiscard]] inline std::optional<MatrixLayout> trailing_matrix_layout(const TensorLayout& layout) noexcept {
    assert(layout.shape().rank() >= 2 && !layout.shape().empty());
    const auto dims = layout.shape().dimensions().last<2>();
    if (dims[0] > matrix_index_limit || dims[1] > matrix_index_limit || layout.address_bounds()->last > matrix_index_limit) {
        return std::nullopt;
    }
    // 非单例轴的步长绝对值不超过地址跨度，单例轴的步长可能任意大。
    const auto strides = layout.strides().last<2>();
    return MatrixLayout{static_cast<std::int32_t>(dims[0]), static_cast<std::int32_t>(dims[1]),
                        static_cast<std::int32_t>(layout.offset()),
                        dims[0] == 1 ? 0 : static_cast<std::int32_t>(strides[0]),
                        dims[1] == 1 ? 0 : static_cast<std::int32_t>(strides[1])};
}

[[nodiscard]] inline std::optional<MatrixLayout> matrix_layout(const TensorLayout& layout) noexcept {
    assert(layout.shape().rank() == 2);
    return trailing_matrix_layout(layout);
}

// 输入按步长寻址，只有输出用平铺索引。允许从大广播视图中抽取少量列。
[[nodiscard]] inline std::optional<GatherParams> gather_params(const TensorLayout& input, std::size_t columns, std::size_t element_bytes) noexcept {
    assert(columns != 0 && element_bytes != 0);
    const auto layout = matrix_layout(input);
    if (!layout || columns > matrix_index_limit / input.shape().dimensions()[0] || element_bytes > std::numeric_limits<std::uint32_t>::max()) {
        return std::nullopt;
    }
    return GatherParams{*layout, static_cast<std::int32_t>(columns), static_cast<std::uint32_t>(element_bytes)};
}

// 前向的 values 为权重 [V,C]，反向为 dy [B,T,C]。两端统一按 token 和特征平铺寻址。
[[nodiscard]] inline std::optional<EmbeddingParams> embedding_params(const TensorLayout& values, const TensorLayout& ids, std::size_t vocab_size) noexcept {
    assert(values.is_contiguous() && ids.is_contiguous());
    assert(!values.shape().empty() && !ids.shape().empty() && vocab_size != 0);
    const auto tokens = ids.shape().numel();
    const auto width = values.shape().dimensions().back();
    if (tokens > matrix_index_limit / width || vocab_size > matrix_index_limit / width ||
        values.address_bounds()->last > matrix_index_limit || ids.address_bounds()->last > matrix_index_limit) {
        return std::nullopt;
    }
    return EmbeddingParams{static_cast<std::uint32_t>(vocab_size), static_cast<std::uint32_t>(tokens),
                           static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(values.offset()),
                           static_cast<std::uint32_t>(ids.offset())};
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

// 先把完整的有符号偏移算到矩阵首元素，再按相对步长读取，避免反向视图重复加偏移。
[[nodiscard]] inline MatrixBatch matrix_batch(const TensorLayout& layout, MatrixLayout& matrix) noexcept {
    const auto dims = layout.shape().dimensions();
    const auto strides = layout.strides();
    const auto offset = matrix.offset;
    matrix.offset = 0;
    return MatrixBatch{offset, dims[0] == 1 ? 0 : static_cast<std::int32_t>(strides[0]),
                       dims.size() == 4 && dims[1] != 1 ? static_cast<std::int32_t>(strides[1]) : 0};
}

// EngineBase 已验证相同批次前缀和非空内积。三维输入等同于每批只有一个头。
[[nodiscard]] inline std::optional<BatchedMatmulParams> batched_matmul_params(const TensorLayout& left, const TensorLayout& right, bool weighted = false) noexcept {
    const auto dims = left.shape().dimensions();
    assert((dims.size() == 3 || dims.size() == 4) && dims.size() == right.shape().rank());
    auto a = trailing_matrix_layout(left);
    auto b = trailing_matrix_layout(right);
    const auto heads = dims.size() == 4 ? dims[1] : 1;
    const auto rows = dims[dims.size() - 2];
    const auto cols = right.shape().dimensions().back();
    if (!a || !b || dims[0] > static_cast<std::size_t>(matrix_index_limit) / heads / rows / cols) {
        return std::nullopt;
    }
    const auto lhs = matrix_batch(left, *a);
    const auto rhs = matrix_batch(right, *b);
    return BatchedMatmulParams{{*a, *b}, lhs, rhs, static_cast<std::uint32_t>(heads), static_cast<std::uint32_t>(dims[0] * heads), weighted ? 1u : 0u};
}

[[nodiscard]] inline std::optional<CausalSoftmaxParams> causal_softmax_params(const TensorLayout& input, const TensorLayout& dy, float scale) noexcept {
    assert(input.shape().rank() == 4 && input.shape() == dy.shape());
    auto a = trailing_matrix_layout(input);
    auto b = trailing_matrix_layout(dy);
    if (!a || !b || input.shape().numel() > matrix_index_limit) {
        return std::nullopt;
    }
    const auto scores = matrix_batch(input, *a);
    const auto gradient = matrix_batch(dy, *b);
    return CausalSoftmaxParams{{*a, *b}, scores, gradient, static_cast<std::uint32_t>(input.shape().dimensions()[1]), scale};
}

// 以下仅按形状判断。派发时还要校验设备和具体管线的线程限制。
inline constexpr std::size_t layer_norm_lanes = 32;
inline constexpr std::size_t layer_norm_tile_cols = 8;
inline constexpr std::size_t layer_norm_tile_rows = 32;

[[nodiscard]] constexpr bool prefer_layer_norm_simdgroup(std::size_t cols) noexcept {
    // 每个 lane 处理 1 到 32 个特征。
    return cols >= layer_norm_lanes && cols <= layer_norm_lanes * 32;
}

[[nodiscard]] constexpr bool prefer_layer_norm_tiled(std::size_t rows, std::size_t cols) noexcept {
    // 每个分区至少处理两行，每组负责八个相邻特征。
    return rows >= 2 * layer_norm_tile_rows && cols >= 4 * layer_norm_tile_cols;
}

// 参数梯度只读取 dy 和 cache。前向和输入梯度还需绑定 gamma。
[[nodiscard]] inline std::optional<LayerNormParams> layer_norm_params(const TensorLayout& input, const TensorLayout& aux) noexcept {
    assert(input.is_contiguous() && aux.is_contiguous());
    assert(!input.shape().empty() && !input.shape().is_scalar());
    if (input.address_bounds()->last > matrix_index_limit || aux.address_bounds()->last > matrix_index_limit) {
        return std::nullopt;
    }
    const auto cols = input.shape().dimensions().back();
    return LayerNormParams{static_cast<std::uint32_t>(input.shape().numel() / cols), static_cast<std::uint32_t>(cols),
                           static_cast<std::uint32_t>(input.offset()), 0, static_cast<std::uint32_t>(aux.offset()), 0.f};
}

[[nodiscard]] inline std::optional<LayerNormParams> layer_norm_params(const TensorLayout& input, const TensorLayout& gamma, const TensorLayout& aux, float epsilon) noexcept {
    assert(gamma.is_contiguous());
    auto params = layer_norm_params(input, aux);
    if (!params || gamma.address_bounds()->last > matrix_index_limit) {
        return std::nullopt;
    }
    params->gamma_offset = static_cast<std::uint32_t>(gamma.offset());
    params->epsilon = epsilon;
    return params;
}

[[nodiscard]] inline std::optional<MatmulBiasParams> matmul_bias_params(const TensorLayout& left, const TensorLayout& right, const TensorLayout& bias, bool positive) noexcept {
    const auto inputs = matmul_params(left, right);
    const auto column = matrix_layout(bias);
    if (!inputs || !column) {
        return std::nullopt;
    }
    assert(column->rows == inputs->left.rows && column->cols == 1);
    return MatmulBiasParams{*inputs, *column, positive};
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
