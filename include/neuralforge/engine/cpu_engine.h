#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <neuralforge/core/allocation.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/matrix.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/storage.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/ops/matrix_ops.h>

namespace neuralforge {

// 这里的约束是 CPU 存储和支持复制的元素类型
template<typename T>
concept CpuValue = std::same_as<T, std::remove_cv_t<T>> && (std::is_arithmetic_v<T> || std::same_as<T, f16>);

class CpuEngine {
public:
    [[nodiscard]] static EngineResult<CpuEngine> create();
    [[nodiscard]] bool valid() const noexcept;

    // 检查张量是否为当前上下文中的二维矩阵，允许非连续视图。
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> check_matrix(const Tensor<T>& input) const noexcept;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> zeros(const Shape& shape) const;

    // 按行主序逐元素调用同一个生成器，空张量或创建失败时不调用。
    // 创建错误由 EngineResult 返回，生成器及其结果转换抛出的异常直接传播。
    template<CpuValue T, typename Generator>
    requires std::convertible_to<std::invoke_result_t<Generator&>, T>
    [[nodiscard]] EngineResult<Tensor<T>> generate(const Shape& shape, Generator&& generator) const;

    // Copies shape.numel() host elements into independent contiguous storage.
    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> from_host(const Shape& shape, std::span<const T> values) const;

    // Views share storage and own their layout. Transpose exchanges the axes of a rank-two tensor.
    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> reshape_view(const Tensor<T>& input, const Shape& target) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> transpose_view(const Tensor<T>& input) const;

    // Copies elements to the host in logical row-major order.
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> read(const Tensor<T>& input, std::span<std::type_identity_t<T>> destination) const;

    // Overwrites a contiguous tensor in place. All aliases observe a successful write.
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> write(Tensor<T>& output, std::span<const std::type_identity_t<T>> values) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> slice_view(const Tensor<T>& input, std::size_t axis, std::size_t start, std::size_t count, std::ptrdiff_t step = 1) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> broadcast_view(const Tensor<T>& input, const Shape& target) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> clone(const Tensor<T>& input) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> copy_from(const CpuEngine& source_engine, const Tensor<T>& input) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> matmul(const Tensor<T>& left, const Tensor<T>& right) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> add_column_bias(const Tensor<T>& input, const Tensor<T>& bias) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> sum_columns(const Tensor<T>& input) const;

    // 同形二维张量逐元素选择。条件为正时保留 values，非正时置零，NaN 条件原样传播。
    // 输入允许共享存储或使用非连续视图，结果为独立的连续张量。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> where_positive(
        const Tensor<T>& condition, const Tensor<T>& values) const;

    // 同形二维张量的平方差之和除以 divisor，默认返回总和。空和为零，除数必须为正。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<accumulator_t<T>> squared_distance(
        const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor = 1) const;

    // 对同形二维张量计算 scale * (a - b)，返回独立的连续张量。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> scaled_difference(
        const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale) const;

    // 原地清零连续目标，所有共享存储的视图都能观察到修改。
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> zero_inplace(Tensor<T>& dst) const;

    // 目标必须连续，源与目标同形。重叠时按写入前的源值累加。
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> add_inplace(Tensor<T>& dst, const Tensor<T>& src) const;

    // dst += alpha * src，布局和重叠规则同 add_inplace。乘加完成后再转回 T。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> add_scaled_inplace(
        Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const;

private:
    explicit CpuEngine(std::shared_ptr<detail::CpuContext> context) noexcept;
    static EngineError translate(LayoutError error) noexcept;

    template<CpuValue T>
    [[nodiscard]] EngineResult<void> check_access(const Storage<T>& storage) const noexcept;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> check_matrix_pair(
        const Tensor<T>& a, const Tensor<T>& b) const noexcept;

    template<CpuValue T>
    [[nodiscard]] EngineResult<void> check_transfer(const Tensor<T>& tensor, std::size_t count) const;

    // 调用方已验证绑定和元素数。写入目标必须连续，二维读取按逻辑坐标访问。
    template<CpuValue T>
    [[nodiscard]] static std::span<T> contiguous_span(Tensor<T>& output);

    template<CpuValue T>
    static void copy_to_contiguous(const Tensor<T>& input, std::span<T> destination);

    template<CpuValue T>
    [[nodiscard]] static auto matrix_reader(const Tensor<T>& input);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<Tensor<T>> make_tensor(Storage<T> storage, TensorLayout layout);

    template<CpuValue T, typename Transform>
    [[nodiscard]] EngineResult<Tensor<T>> transform_view(const Tensor<T>& input, Transform transform) const;

    template<CpuValue T, typename Op>
    [[nodiscard]] EngineResult<void> binary_inplace(Tensor<T>& dst, const Tensor<T>& src, Op op) const;

    std::shared_ptr<detail::CpuContext> context_;
};

inline CpuEngine::CpuEngine(std::shared_ptr<detail::CpuContext> context) noexcept
    : context_(std::move(context)) {}

inline bool CpuEngine::valid() const noexcept {
    return static_cast<bool>(context_);
}

inline EngineError CpuEngine::translate(LayoutError error) noexcept {
    const auto code = error == LayoutError::allocation_failure
        ? EngineErrorCode::allocation_failure : EngineErrorCode::layout_error;
    return {code, error};
}

// 每次调用都创建独立上下文。
// 引擎只有一个 shared_ptr 成员，默认复制即可共享该上下文。
inline EngineResult<CpuEngine> CpuEngine::create() {
    try {
        return CpuEngine(std::make_shared<detail::CpuContext>());
    } catch(const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<CpuValue T>
EngineResult<void> CpuEngine::check_access(const Storage<T>& storage) const noexcept {
    if (!storage.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
    }
    if (!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if (!storage.belongs_to(*context_)) {
        return std::unexpected(EngineError{EngineErrorCode::device_mismatch});
    }
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::check_matrix(const Tensor<T>& input) const noexcept {
    if (auto status = check_access(input.storage_); !status) {
        return status;
    }
    if (input.layout_.shape().rank() != 2) {
        return std::unexpected(translate(LayoutError::rank_mismatch));
    }
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::check_matrix_pair(const Tensor<T>& a, const Tensor<T>& b) const noexcept {
    if (auto status = check_matrix(a); !status) {
        return status;
    }
    if (auto status = check_matrix(b); !status) {
        return status;
    }
    if (a.layout_.shape() != b.layout_.shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    return {};
}

// storage 来自本引擎的新分配或已通过 check_access 的视图源。
// Tensor 始终成对持有存储和布局，只在绑定新布局时校验地址范围。
template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::make_tensor(Storage<T> storage, TensorLayout layout) {
    if (auto status = layout.validate_storage(storage.size()); !status) {
        return std::unexpected(translate(status.error()));
    }
    return Tensor<T>(std::move(storage), std::move(layout));
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::zeros(const Shape& shape) const {
    if(!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if(shape.numel() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }

    auto layout = TensorLayout::contiguous(shape);
    if(!layout) {
        return std::unexpected(translate(layout.error()));
    }

    auto allocation = detail::CpuAllocation<T>::create(context_, shape.numel());
    if(!allocation) {
        switch (allocation.error()) {
        case detail::AllocationError::invalid_context:
            return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
        case detail::AllocationError::size_overflow:
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        case detail::AllocationError::allocation_failure:
            return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
        }
        std::unreachable();
    }

    auto storage = Storage<T>::from_allocation(std::move(*allocation));
    if(!storage) {
        const auto code = storage.error() == StorageError::size_overflow ? EngineErrorCode::size_overflow : EngineErrorCode::invalid_tensor;
        return std::unexpected(EngineError{code});
    }
    return make_tensor(std::move(*storage), std::move(*layout));
}

template<CpuValue T, typename Generator>
requires std::convertible_to<std::invoke_result_t<Generator&>, T>
EngineResult<Tensor<T>> CpuEngine::generate(const Shape& shape, Generator&& generator) const {
    auto output = zeros<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }
    for (auto& value : contiguous_span(*output)) {
        value = static_cast<T>(generator());
    }
    return output;
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::from_host(const Shape& shape, std::span<const T> values) const {
    if (!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if (values.size() != shape.numel()) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    auto output = zeros<T>(shape);
    if (output && !values.empty()) {
        std::ranges::copy(values, contiguous_span(*output).begin());
    }
    return output;
}

template<CpuValue T>
EngineResult<void> CpuEngine::check_transfer(const Tensor<T>& tensor, std::size_t count) const {
    if (auto status = check_access(tensor.storage_); !status) {
        return status;
    }
    if (count != tensor.layout_.shape().numel()) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::read(const Tensor<T>& input, std::span<std::type_identity_t<T>> destination) const {
    if (auto status = check_transfer(input, destination.size()); !status || destination.empty()) {
        return status;
    }
    copy_to_contiguous(input, destination);
    return {};
}

template<CpuValue T>
std::span<T> CpuEngine::contiguous_span(Tensor<T>& output) {
    const auto& handle = std::get<typename Storage<T>::CpuHandle>(output.storage_.handle_);
    const auto& layout = output.layout_;
    return handle->span().subspan(static_cast<std::size_t>(layout.offset()), layout.shape().numel());
}

template<CpuValue T>
void CpuEngine::copy_to_contiguous(const Tensor<T>& input, std::span<T> destination) {
    const auto& layout = input.layout_;
    const auto& handle = std::get<typename Storage<T>::CpuHandle>(input.storage_.handle_);
    const auto source = std::as_const(*handle).span();
    if (layout.is_contiguous()) {
        const auto block = source.subspan(static_cast<std::size_t>(layout.offset()), destination.size());
        std::ranges::copy(block, destination.begin());
        return;
    }

    const auto dimensions = layout.shape().dimensions();
    const auto strides = layout.strides();
    for (std::size_t flat = 0; flat < destination.size(); ++flat) {
        auto remaining = flat;
        auto position = layout.offset();
        // Recover the row-major coordinates, starting with the fastest-changing axis.
        for (auto axis = dimensions.size(); axis > 0;) {
            --axis;
            const auto coordinate = remaining % dimensions[axis];
            remaining /= dimensions[axis];
            if (strides[axis] != 0) {
                position += static_cast<std::ptrdiff_t>(coordinate) * strides[axis];
            }
        }
        destination[flat] = source[static_cast<std::size_t>(position)];
    }
}

template<CpuValue T>
auto CpuEngine::matrix_reader(const Tensor<T>& input) {
    const auto& handle = std::get<typename Storage<T>::CpuHandle>(input.storage_.handle_);
    const auto values = std::as_const(*handle).span();
    const auto offset = input.layout_.offset();
    const auto strides = input.layout_.strides();
    // 布局已验证所有可达地址。保留有符号步长，支持反向切片和广播。
    return [values, offset, row_stride = strides[0], col_stride = strides[1]](std::size_t row, std::size_t col) {
        const auto position = offset + static_cast<std::ptrdiff_t>(row) * row_stride
                                     + static_cast<std::ptrdiff_t>(col) * col_stride;
        return values[static_cast<std::size_t>(position)];
    };
}

template<CpuValue T>
EngineResult<void> CpuEngine::write(Tensor<T>& output, std::span<const std::type_identity_t<T>> values) const {
    if (auto status = check_transfer(output, values.size()); !status || values.empty()) {
        return status;
    }
    if (!output.layout_.is_contiguous()) {
        const auto dimensions = output.layout_.shape().dimensions();
        const auto strides = output.layout_.strides();

        for (std::size_t axis = 0; axis < dimensions.size(); ++axis) {
            if (dimensions[axis] > 1 && strides[axis] == 0) {
                return std::unexpected(
                    EngineError{EngineErrorCode::overlapping_write});
            }
        }

        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }

    std::ranges::copy(values, contiguous_span(output).begin());
    return {};
}

template<CpuValue T, class Transform>
EngineResult<Tensor<T>> CpuEngine::transform_view(const Tensor<T>& input, Transform transform) const {
    if (auto status = check_access(input.storage_); !status) {
        return std::unexpected(status.error());
    }
    auto layout = transform(input.layout_);
    if (!layout) {
        return std::unexpected(translate(layout.error()));
    }
    return make_tensor(input.storage_, std::move(*layout));
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::reshape_view(const Tensor<T>& input, const Shape& target) const {
    return transform_view(input, [&target](const TensorLayout& layout) {
        return layout.reshape_view(target);
    });
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::transpose_view(const Tensor<T>& input) const {
    return transform_view(input, [](const TensorLayout& layout) { return layout.transpose(); });
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::slice_view(const Tensor<T> &input, std::size_t axis, std::size_t start, std::size_t count, std::ptrdiff_t step) const {
    return transform_view(input, [axis, start, count, step](const TensorLayout& layout) {
        return layout.slice(axis, start, count, step);
    });
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::broadcast_view(const Tensor<T> &input, const Shape &target) const {
    return transform_view(input, [&target](const TensorLayout& layout) {
        return layout.broadcast_to(target);
    });
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::clone(const Tensor<T> &input) const {
    return copy_from(*this, input);
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::copy_from(const CpuEngine &source_engine, const Tensor<T> &input) const {
    if (auto status = source_engine.check_access(input.storage_); !status) {
        return std::unexpected(status.error());
    }

    auto output = zeros<T>(input.layout_.shape());
    if (output && !input.layout_.shape().empty()) {
        copy_to_contiguous(input, contiguous_span(*output));
    }
    return output;
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::matmul(const Tensor<T>& left, const Tensor<T>& right) const {
    if (auto status = check_matrix(left); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_matrix(right); !status) {
        return std::unexpected(status.error());
    }

    const auto a = left.layout_.shape().dimensions();
    const auto b = right.layout_.shape().dimensions();
    if (a[1] != b[0]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }

    auto shape = Shape::create({a[0], b[1]});
    if(!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }

    auto output = zeros<T>(*shape);
    if(!output || shape->empty() || a[1] == 0) {
        return output;
    }

    try {
        Matrix<T> lhs(a[0], a[1]);
        Matrix<T> rhs(b[0], b[1]);

        copy_to_contiguous(left, lhs.span());
        copy_to_contiguous(right, rhs.span());

        auto product = ops::matmul(lhs, rhs);
        if(!product) {
            const auto code = product.error() == MatrixError::size_overflow ? EngineErrorCode::size_overflow : EngineErrorCode::shape_mismatch;
            return std::unexpected(EngineError{code});
        }

        std::ranges::copy(product->span(), contiguous_span(*output).begin());
        return output;
    } catch(const std::length_error&) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    } catch(const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::add_column_bias(const Tensor<T>& input, const Tensor<T>& bias) const {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_matrix(bias); !status) {
        return std::unexpected(status.error());
    }

    const auto dims = input.layout_.shape().dimensions();
    const auto bias_dims = bias.layout_.shape().dimensions();

    if (bias_dims[0] != dims[0] || bias_dims[1] != 1) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }

    auto output = zeros<T>(input.layout_.shape());
    if (!output || input.layout_.shape().empty()) {
        return output;
    }

    const auto input_at = matrix_reader(input);
    const auto bias_at = matrix_reader(bias);
    auto result = contiguous_span(*output);
    for (std::size_t row = 0; row < dims[0]; ++row) {
        const T delta = bias_at(row, 0);
        for (std::size_t col = 0; col < dims[1]; ++col) {
            result[row * dims[1] + col] = input_at(row, col) + delta;
        }
    }

    return output;
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::sum_columns(const Tensor<T>& input) const {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }

    const auto& layout = input.layout_;
    const auto dims = layout.shape().dimensions();

    auto shape = Shape::create({dims[0], 1});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure
            ? EngineErrorCode::allocation_failure
            : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }

    auto output = zeros<T>(*shape);
    if (!output || layout.shape().empty()) {
        return output;
    }

    const auto input_at = matrix_reader(input);
    auto result = contiguous_span(*output);

    using Acc = accumulator_t<T>;
    for (std::size_t row = 0; row < dims[0]; ++row) {
        Acc sum{};
        for (std::size_t col = 0; col < dims[1]; ++col) {
            sum += static_cast<Acc>(input_at(row, col));
        }
        result[row] = static_cast<T>(sum);
    }
    return output;
}

template<TrainingValue T>
EngineResult<Tensor<T>> CpuEngine::where_positive(
    const Tensor<T>& condition, const Tensor<T>& values) const {
    if (auto status = check_matrix_pair(condition, values); !status) {
        return std::unexpected(status.error());
    }

    const auto& shape = condition.layout_.shape();
    auto output = zeros<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }

    const auto dims = shape.dimensions();
    const auto condition_at = matrix_reader(condition);
    const auto value_at = matrix_reader(values);
    auto result = contiguous_span(*output);
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const T x = condition_at(row, col);
            const auto index = row * dims[1] + col;
            // 非正位置保留初始零，避免用乘法屏蔽 NaN 或无穷大。
            if (x > T{}) {
                result[index] = value_at(row, col);
            } else if (std::isnan(static_cast<accumulator_t<T>>(x))) {
                result[index] = x;
            }
        }
    }
    return output;
}

template<TrainingValue T>
EngineResult<accumulator_t<T>> CpuEngine::squared_distance(
    const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor) const {
    if (auto status = check_matrix_pair(a, b); !status) {
        return std::unexpected(status.error());
    }
    if (divisor == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }

    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;
    const auto& shape = a.layout_.shape();
    if (shape.empty()) {
        return Acc{};
    }

    const auto dims = shape.dimensions();
    const auto a_at = matrix_reader(a);
    const auto b_at = matrix_reader(b);
    const Wide n = static_cast<Wide>(divisor);
    // 普通项的平方和最多占用一半数值范围。极大项先除再乘，单独累加。
    const Wide limit = std::sqrt((std::numeric_limits<Wide>::max() / 2) / static_cast<Wide>(shape.numel()));
    Wide sum{};
    Wide scaled_sum{};
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (std::size_t col = 0; col < dims[1]; ++col) {
            // f16 先解码为 float，减法、平方和累加至少使用 double。
            const Wide x = static_cast<Acc>(a_at(row, col));
            const Wide y = static_cast<Acc>(b_at(row, col));
            const Wide diff = x - y;
            if constexpr (std::same_as<Acc, Wide>) {
                if (std::abs(diff) > limit) {
                    scaled_sum += (diff / n) * diff;
                    continue;
                }
            }
            sum += diff * diff;
        }
    }
    return static_cast<Acc>(sum / n + scaled_sum);
}

template<TrainingValue T>
EngineResult<Tensor<T>> CpuEngine::scaled_difference(
    const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale) const {
    if (auto status = check_matrix_pair(a, b); !status) {
        return std::unexpected(status.error());
    }

    const auto& shape = a.layout_.shape();
    auto output = zeros<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }

    using Acc = accumulator_t<T>;
    const auto dims = shape.dimensions();
    const auto a_at = matrix_reader(a);
    const auto b_at = matrix_reader(b);
    auto result = contiguous_span(*output);
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const Acc diff = static_cast<Acc>(a_at(row, col)) - static_cast<Acc>(b_at(row, col));
            result[row * dims[1] + col] = static_cast<T>(scale * diff);
        }
    }
    return output;
}

template<CpuValue T>
EngineResult<void> CpuEngine::zero_inplace(Tensor<T>& dst) const {
    if (auto status = check_access(dst.storage_); !status) {
        return status;
    }
    if (!dst.layout_.is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }

    std::ranges::fill(contiguous_span(dst), T{});
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::add_inplace(Tensor<T>& dst, const Tensor<T>& src) const {
    return binary_inplace(dst, src, [](T& a, T b) {
        a += b;
    });
}

template<TrainingValue T>
EngineResult<void> CpuEngine::add_scaled_inplace(
    Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const {
    using Acc = accumulator_t<T>;
    return binary_inplace(dst, src, [alpha](T& a, T b) {
        a = static_cast<T>(static_cast<Acc>(a) + alpha * static_cast<Acc>(b));
    });
}

template<CpuValue T, typename Op>
EngineResult<void> CpuEngine::binary_inplace(Tensor<T>& dst, const Tensor<T>& src, Op op) const {
    if (auto status = check_access(dst.storage_); !status) {
        return status;
    }
    if (auto status = check_access(src.storage_); !status) {
        return status;
    }
    if (dst.layout_.shape() != src.layout_.shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (!dst.layout_.is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }

    // 同形连续区间只有错位重叠时才需要快照，完全重合时可逐元素更新。
    auto out = contiguous_span(dst);
    const auto shift = src.layout_.offset() - dst.layout_.offset();
    const bool shifted_overlap = src.storage_.handle_ == dst.storage_.handle_ &&
                                 shift != 0 && static_cast<std::size_t>(std::abs(shift)) < out.size();
    std::optional<Tensor<T>> packed;
    if (!src.layout_.is_contiguous() || shifted_overlap) {
        auto copy = clone(src);
        if (!copy) {
            return std::unexpected(copy.error());
        }
        packed.emplace(std::move(*copy));
    }

    const auto& input = packed ? *packed : src;
    const auto& handle = std::get<typename Storage<T>::CpuHandle>(input.storage_.handle_);
    const auto offset = static_cast<std::size_t>(input.layout_.offset());
    const auto in = std::as_const(*handle).span().subspan(offset, out.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        op(out[i], in[i]);
    }
    return {};
}

} // namespace neuralforge
