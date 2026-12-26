#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <neuralforge/backend/cpu/cpu_allocation.h>
#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/matrix.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/detail/classification.h>
#include <neuralforge/engine/detail/cross_entropy.h>
#include <neuralforge/engine/detail/inplace.h>
#include <neuralforge/engine/detail/integer.h>
#include <neuralforge/engine/detail/normalized_exp.h>
#include <neuralforge/engine/detail/transfer.h>
#include <neuralforge/engine/engine_base.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/storage.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/ops/matrix_ops.h>

namespace neuralforge {

// 这里的约束是 CPU 存储和支持复制的元素类型
template<typename T>
concept CpuValue = std::same_as<T, std::remove_cv_t<T>> && (std::is_arithmetic_v<T> || std::same_as<T, f16>);

class CpuEngine final : public detail::EngineBase<CpuEngine, detail::CpuContext> {
    using Base = detail::EngineBase<CpuEngine, detail::CpuContext>;
    friend Base;

public:
    [[nodiscard]] static EngineResult<CpuEngine> create();

    // 按目标顺序将平铺的主机数据写入连续张量。共享区间的写入值须逐位相同，
    // 否则返回 overlapping_write。所有检查通过后才修改存储，失败时所有目标保持原值。
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> write_many(std::span<Tensor<T>> outputs, std::span<const std::type_identity_t<T>> values) const;

    // 按逻辑列索引从 [M, N] 复制到独立连续的 [M, indices.size()]，保留顺序和重复列。
    // 索引从零开始，越界返回 layout_error 并保留 index_out_of_bounds。
    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> gather_columns(const Tensor<T>& input, std::span<const std::size_t> indices) const;

    // [classes, batch] 逐列取最大值的行号，返回独立连续的 [1, batch] 张量。类别数须大于零。
    // 并列时取最小行号。含 NaN、正无穷或全为负无穷的列返回 invalid_argument。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<std::size_t>> argmax_columns(const Tensor<T>& scores) const;

    // 按列比较预测与真实类别，标签约定同交叉熵。概率标签按最大值确定真实类别。
    // 正确数与混淆矩阵均要求非空输入，支持非连续视图。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<std::size_t> count_correct(const Tensor<T>& scores, const Tensor<Target>& target) const;

    // 真实类别为行，预测类别为列。返回独立连续的 [classes, classes] 计数矩阵。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<Tensor<std::size_t>> confusion_matrix(const Tensor<T>& scores, const Tensor<Target>& target) const;

    // 沿每列计算 -sum(target * log_softmax(input))，跨列求和后除以正整数 divisor。
    // target 为 [1, batch] 的整数类别或同形概率分布，非法标签返回 invalid_argument。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<accumulator_t<T>> negative_log_softmax_sum(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const;

    // 对每列计算 (sum(target) * softmax(input) - target) / divisor，整数类别等价于独热标签。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<Tensor<T>> normalized_exp_difference(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const;

private:
    explicit CpuEngine(std::shared_ptr<detail::CpuContext> context) noexcept;

    // 以下操作由 EngineBase 在完成归属、形状与布局检查后调用。
    template<CpuValue T>
    [[nodiscard]] static EngineResult<Storage<T>> allocate_impl(const std::shared_ptr<context_type>& owner, std::size_t count);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> zero_impl(Tensor<T>& dst);

    template<CpuValue T, typename Generator>
    [[nodiscard]] static EngineResult<void> generate_impl(Tensor<T>& output, Generator& generator);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> read_impl(const Tensor<T>& input, std::span<T> destination);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> write_impl(Tensor<T>& output, std::span<const T> values);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> clone_impl(const Tensor<T>& input, Tensor<T>& output);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> matmul_impl(const Tensor<T>& left, const Tensor<T>& right, Tensor<T>& output);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> add_column_bias_impl(const Tensor<T>& input, const Tensor<T>& bias, Tensor<T>& output);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> sum_columns_impl(const Tensor<T>& input, Tensor<T>& output);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> where_positive_impl(const Tensor<T>& condition, const Tensor<T>& values, Tensor<T>& output);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> normalized_exp_columns_impl(const Tensor<T>& input, Tensor<T>& output);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> normalized_exp_columns_backward_impl(const Tensor<T>& input, const Tensor<T>& dy, Tensor<T>& output);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<accumulator_t<T>> squared_distance_impl(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> scaled_difference_impl(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale, Tensor<T>& output);

    // 非 bool 整数加法越界时返回 arithmetic_overflow，整个目标保持原值。
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> add_inplace_impl(Tensor<T>& dst, const Tensor<T>& src) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> add_scaled_inplace_impl(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const;

    // 调用方已验证绑定和元素数。写入目标必须连续，二维读取按逻辑坐标访问。
    template<CpuValue T>
    [[nodiscard]] static std::span<T> contiguous_span(Tensor<T>& output);

    template<CpuValue T>
    static void copy_to_contiguous(const Tensor<T>& input, std::span<T> destination);

    template<CpuValue T>
    [[nodiscard]] static auto matrix_reader(const Tensor<T>& input);

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<void> check_class_layout(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const;

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<void> check_class_targets(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const;

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> check_exp_capacity(const Tensor<T>& input) noexcept;

    template<bool RootProbability = false, TrainingValue T, typename Transform>
    [[nodiscard]] static EngineResult<void> transform_exp_columns(const Tensor<T>& input, Tensor<T>& output, Transform transform);

    template<CpuValue T, typename Op>
    [[nodiscard]] EngineResult<void> binary_inplace(Tensor<T>& dst, const Tensor<T>& src, Op op) const;
};

inline CpuEngine::CpuEngine(std::shared_ptr<detail::CpuContext> context) noexcept
    : Base(std::move(context)) {}

// 每次创建独立上下文，复制引擎共享该上下文。
inline EngineResult<CpuEngine> CpuEngine::create() {
    try {
        return CpuEngine(std::make_shared<detail::CpuContext>());
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<CpuValue T>
EngineResult<Storage<T>> CpuEngine::allocate_impl(const std::shared_ptr<context_type>& owner, std::size_t count) {
    return wrap_allocation<T>(detail::CpuAllocation<T>::create_for_overwrite(owner, count));
}

template<CpuValue T>
EngineResult<void> CpuEngine::zero_impl(Tensor<T>& dst) {
    std::ranges::fill(contiguous_span(dst), T{});
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::read_impl(const Tensor<T>& input, std::span<T> destination) {
    copy_to_contiguous(input, destination);
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::write_impl(Tensor<T>& output, std::span<const T> values) {
    std::ranges::copy(std::as_bytes(values), std::as_writable_bytes(contiguous_span(output)).begin());
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::clone_impl(const Tensor<T>& input, Tensor<T>& output) {
    return read_impl(input, contiguous_span(output));
}

template<CpuValue T, typename Generator>
EngineResult<void> CpuEngine::generate_impl(Tensor<T>& output, Generator& generator) {
    for (auto& value : contiguous_span(output)) {
        value = static_cast<T>(generator());
    }
    return {};
}

template<CpuValue T>
std::span<T> CpuEngine::contiguous_span(Tensor<T>& output) {
    const auto& handle = storage_of(output).cpu_handle();
    const auto& layout = output.layout();
    return handle->span().subspan(static_cast<std::size_t>(layout.offset()), layout.shape().numel());
}

template<CpuValue T>
void CpuEngine::copy_to_contiguous(const Tensor<T>& input, std::span<T> destination) {
    const auto& allocation = *storage_of(input).cpu_handle();
    detail::pack_layout<T>(input.layout(), std::as_bytes(allocation.span()), std::as_writable_bytes(destination));
}

template<CpuValue T>
auto CpuEngine::matrix_reader(const Tensor<T>& input) {
    const auto& handle = storage_of(input).cpu_handle();
    const auto values = std::as_const(*handle).span();
    const auto offset = input.layout().offset();
    const auto strides = input.layout().strides();
    // 布局已验证所有可达地址。保留有符号步长，支持反向切片和广播。
    return [values, offset, row_stride = strides[0], col_stride = strides[1]](std::size_t row, std::size_t col) {
        const auto position = offset + static_cast<std::ptrdiff_t>(row) * row_stride
                                     + static_cast<std::ptrdiff_t>(col) * col_stride;
        return values[static_cast<std::size_t>(position)];
    };
}

template<CpuValue T>
EngineResult<void> CpuEngine::write_many(std::span<Tensor<T>> outputs, std::span<const std::type_identity_t<T>> values) const {
    if (auto status = check_transfer<T>(outputs, values.size()); !status || values.empty()) {
        return status;
    }

    // 连续布局的区间已由存储容量约束。只比较同一存储的交集，避免复制整批数据。
    auto remaining = values;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& output = outputs[i];
        if (auto status = check_write_layout(output.layout()); !status) {
            return status;
        }
        const auto start = static_cast<std::size_t>(output.layout().offset());
        const auto size = output.layout().shape().numel();
        auto previous = values;
        for (const auto& other : outputs.first(i)) {
            const auto block = previous.first(other.layout().shape().numel());
            previous = previous.subspan(block.size());
            if (storage_of(output).cpu_handle() != storage_of(other).cpu_handle()) {
                continue;
            }
            const auto offset = static_cast<std::size_t>(other.layout().offset());
            const auto first = std::max(start, offset);
            const auto end = std::min(start + size, offset + block.size());
            if (first >= end) {
                continue;
            }
            const auto a = remaining.subspan(first - start, end - first);
            const auto b = block.subspan(first - offset, end - first);
            if (!std::ranges::equal(std::as_bytes(a), std::as_bytes(b))) {
                return std::unexpected(EngineError{EngineErrorCode::overlapping_write});
            }
        }
        remaining = remaining.subspan(size);
    }

    for (auto& output : outputs) {
        const auto target = contiguous_span(output);
        std::ranges::copy(std::as_bytes(values.first(target.size())), std::as_writable_bytes(target).begin());
        values = values.subspan(target.size());
    }
    return {};
}

template<CpuValue T>
EngineResult<Tensor<T>> CpuEngine::gather_columns(const Tensor<T>& input, std::span<const std::size_t> indices) const {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }

    const auto dims = input.layout().shape().dimensions();
    // 在分配输出前检查所有索引，零行矩阵也须满足列范围约束。
    for (const auto col : indices) {
        if (col >= dims[1]) {
            return std::unexpected(translate(LayoutError::index_out_of_bounds));
        }
    }

    const auto shape = Shape::create({dims[0], indices.size()});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure
            ? EngineErrorCode::allocation_failure
            : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    auto output = zeros<T>(*shape);
    if (!output || shape->empty()) {
        return output;
    }

    const auto input_at = matrix_reader(input);
    auto result = contiguous_span(*output);
    std::size_t pos = 0;
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (const auto col : indices) {
            result[pos++] = input_at(row, col);
        }
    }
    return output;
}

template<CpuValue T>
EngineResult<void> CpuEngine::matmul_impl(const Tensor<T>& left, const Tensor<T>& right, Tensor<T>& output) {
    const auto a = left.layout().shape().dimensions();
    const auto b = right.layout().shape().dimensions();
    if constexpr (detail::CheckedInteger<T>) {
        // 与 Matrix 路径保持相同的尺寸边界，避免遍历字节数溢出的广播视图。
        constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(T);
        if (left.layout().shape().numel() > limit || right.layout().shape().numel() > limit) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        return detail::checked_matmul(matrix_reader(left), matrix_reader(right), contiguous_span(output), a[0], a[1], b[1]);
    } else {
        try {
            Matrix<T> lhs(a[0], a[1]);
            Matrix<T> rhs(b[0], b[1]);

            copy_to_contiguous(left, lhs.span());
            copy_to_contiguous(right, rhs.span());

            auto product = ops::matmul(lhs, rhs);
            if (!product) {
                const auto code = product.error() == MatrixError::size_overflow ? EngineErrorCode::size_overflow : EngineErrorCode::shape_mismatch;
                return std::unexpected(EngineError{code});
            }

            std::ranges::copy(product->span(), contiguous_span(output).begin());
            return {};
        } catch (const std::length_error&) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        } catch (const std::bad_alloc&) {
            return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
        }
    }
}

template<CpuValue T>
EngineResult<void> CpuEngine::add_column_bias_impl(const Tensor<T>& input, const Tensor<T>& bias, Tensor<T>& output) {
    const auto dims = input.layout().shape().dimensions();
    const auto input_at = matrix_reader(input);
    const auto bias_at = matrix_reader(bias);
    auto result = contiguous_span(output);
    for (std::size_t row = 0; row < dims[0]; ++row) {
        const T delta = bias_at(row, 0);
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const T value = input_at(row, col);
            if constexpr (detail::CheckedInteger<T>) {
                if (detail::addition_overflows(value, delta)) {
                    return std::unexpected(EngineError{EngineErrorCode::arithmetic_overflow});
                }
            }
            result[row * dims[1] + col] = static_cast<T>(value + delta);
        }
    }

    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::sum_columns_impl(const Tensor<T>& input, Tensor<T>& output) {
    const auto dims = input.layout().shape().dimensions();
    const auto input_at = matrix_reader(input);
    auto result = contiguous_span(output);

    using Acc = accumulator_t<T>;
    for (std::size_t row = 0; row < dims[0]; ++row) {
        Acc sum{};
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const Acc value = static_cast<Acc>(input_at(row, col));
            if constexpr (detail::CheckedInteger<T>) {
                if (detail::addition_overflows(sum, value)) {
                    return std::unexpected(EngineError{EngineErrorCode::arithmetic_overflow});
                }
            }
            sum += value;
        }
        result[row] = static_cast<T>(sum);
    }
    return {};
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<void> CpuEngine::check_class_layout(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const {
    if (auto status = check_matrix(input); !status) {
        return status;
    }
    if (auto status = check_matrix(target); !status) {
        return status;
    }
    const auto dims = input.layout().shape().dimensions();
    const auto labels = target.layout().shape().dimensions();
    if (labels[0] != (std::integral<Target> ? 1 : dims[0]) || labels[1] != dims[1]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (divisor == 0 || input.layout().shape().empty()) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    return {};
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<void> CpuEngine::check_class_targets(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const {
    if (auto status = check_class_layout(input, target, divisor); !status) {
        return status;
    }
    return detail::check_target_values(matrix_reader(target), input.layout().shape().dimensions());
}

template<TrainingValue T>
EngineResult<Tensor<std::size_t>> CpuEngine::argmax_columns(const Tensor<T>& scores) const {
    if (auto status = check_matrix(scores); !status) {
        return std::unexpected(status.error());
    }
    const auto dims = scores.layout().shape().dimensions();
    if (dims[0] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    auto shape = Shape::create({1, dims[1]});
    if (!shape) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
    auto output = zeros<std::size_t>(*shape);
    if (!output || dims[1] == 0) {
        return output;
    }
    const auto at = matrix_reader(scores);
    auto result = contiguous_span(*output);
    for (std::size_t col = 0; col < dims[1]; ++col) {
        const auto best = detail::column_argmax(at, dims[0], col);
        if (!best) {
            return std::unexpected(best.error());
        }
        result[col] = *best;
    }
    return output;
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<std::size_t> CpuEngine::count_correct(const Tensor<T>& scores, const Tensor<Target>& target) const {
    if (auto status = check_class_targets(scores, target); !status) {
        return std::unexpected(status.error());
    }
    std::size_t correct = 0;
    const auto count = [&](std::size_t truth, std::size_t prediction) { correct += truth == prediction; };
    const auto status = detail::visit_class_pairs(matrix_reader(scores), matrix_reader(target), scores.layout().shape().dimensions(), count);
    if (!status) {
        return std::unexpected(status.error());
    }
    return correct;
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<Tensor<std::size_t>> CpuEngine::confusion_matrix(const Tensor<T>& scores, const Tensor<Target>& target) const {
    if (auto status = check_class_layout(scores, target); !status) {
        return std::unexpected(status.error());
    }
    const auto dims = scores.layout().shape().dimensions();
    const auto classes = dims[0];
    // 广播视图的逻辑类别数可以极大。先检查 C × C 个计数的字节数，再访问标签。
    if (classes > std::numeric_limits<std::size_t>::max() / sizeof(std::size_t) / classes) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    const auto target_at = matrix_reader(target);
    if (auto status = detail::check_target_values(target_at, dims); !status) {
        return std::unexpected(status.error());
    }
    auto shape = Shape::create({classes, classes});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    auto output = zeros<std::size_t>(*shape);
    if (!output) {
        return output;
    }
    auto counts = contiguous_span(*output);
    const auto count = [&](std::size_t truth, std::size_t prediction) { ++counts[truth * classes + prediction]; };
    const auto status = detail::visit_class_pairs(matrix_reader(scores), target_at, dims, count);
    if (!status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<TrainingValue T>
EngineResult<void> CpuEngine::where_positive_impl(const Tensor<T>& condition, const Tensor<T>& values, Tensor<T>& output) {
    const auto dims = condition.layout().shape().dimensions();
    const auto condition_at = matrix_reader(condition);
    const auto value_at = matrix_reader(values);
    auto result = contiguous_span(output);
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const T x = condition_at(row, col);
            const auto index = row * dims[1] + col;
            // 显式写入零，避免用乘法屏蔽 NaN 或无穷大。
            if (x > T{}) {
                result[index] = value_at(row, col);
            } else if (std::isnan(static_cast<accumulator_t<T>>(x))) {
                result[index] = x;
            } else {
                result[index] = T{};
            }
        }
    }
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::check_exp_capacity(const Tensor<T>& input) noexcept {
    using Wide = std::common_type_t<double, accumulator_t<T>>;
    const auto& shape = input.layout().shape();
    const auto rows = shape.dimensions()[0];
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (!shape.empty() && (rows > max / sizeof(Wide) || shape.numel() > max / sizeof(T))) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::normalized_exp_columns_impl(const Tensor<T>& input, Tensor<T>& output) {
    return transform_exp_columns(input, output, [](auto, std::size_t, const auto&) {});
}

template<TrainingValue T>
EngineResult<void> CpuEngine::normalized_exp_columns_backward_impl(const Tensor<T>& input, const Tensor<T>& dy, Tensor<T>& output) {
    const auto dy_at = matrix_reader(dy);
    return transform_exp_columns<true>(input, output, [&](auto roots, std::size_t col, const auto& stats) {
        detail::apply_normalized_exp_gradient(roots, dy_at, col, stats.peak);
    });
}

template<bool RootProbability, TrainingValue T, typename Transform>
EngineResult<void> CpuEngine::transform_exp_columns(const Tensor<T>& input, Tensor<T>& output, Transform transform) {
    const auto dims = input.layout().shape().dimensions();
    const auto rows = dims[0];
    const auto cols = dims[1];
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;

    // 复用一列工作区，所有计算完成后才转回张量的存储类型。
    std::unique_ptr<Wide[]> buffer;
    try {
        buffer = std::make_unique_for_overwrite<Wide[]>(rows);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }

    const auto x_at = matrix_reader(input);
    const std::span<Wide> workspace{buffer.get(), rows};
    auto result = contiguous_span(output);
    for (std::size_t col = 0; col < cols; ++col) {
        const auto stats = detail::shifted_exp_column<Wide, RootProbability>(x_at, col, rows, workspace);
        transform(workspace, col, stats);
        for (std::size_t row = 0; row < rows; ++row) {
            result[row * cols + col] = static_cast<T>(static_cast<Acc>(workspace[row]));
        }
    }
    return {};
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<accumulator_t<T>> CpuEngine::negative_log_softmax_sum(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const {
    if (auto status = check_class_targets(input, target, divisor); !status) {
        return std::unexpected(status.error());
    }
    return detail::negative_log_softmax_sum(matrix_reader(input), matrix_reader(target), input.layout().shape().dimensions(), divisor);
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<Tensor<T>> CpuEngine::normalized_exp_difference(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const {
    if (auto status = check_class_layout(input, target, divisor); !status) {
        return std::unexpected(status.error());
    }
    // 广播标签可能极大。先检查输出和单列工作区的容量，再逐个校验标签。
    if (auto status = check_exp_capacity(input); !status) {
        return std::unexpected(status.error());
    }
    const auto y_at = matrix_reader(target);
    if (auto status = detail::check_target_values(y_at, input.layout().shape().dimensions()); !status) {
        return std::unexpected(status.error());
    }
    const auto transform = [&](auto p, std::size_t col, const auto& stats) {
        detail::apply_target_difference(p, stats, [&](std::size_t row) { return y_at(row, col); }, divisor);
    };
    return compute_matrix<T>(input.layout().shape(), [&](Tensor<T>& output) {
        return transform_exp_columns(input, output, transform);
    });
}

template<TrainingValue T>
EngineResult<accumulator_t<T>> CpuEngine::squared_distance_impl(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor) {
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;
    const auto& shape = a.layout().shape();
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
EngineResult<void> CpuEngine::scaled_difference_impl(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale, Tensor<T>& output) {
    using Acc = accumulator_t<T>;
    const auto dims = a.layout().shape().dimensions();
    const auto a_at = matrix_reader(a);
    const auto b_at = matrix_reader(b);
    auto result = contiguous_span(output);
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const Acc x = static_cast<Acc>(a_at(row, col));
            const Acc y = static_cast<Acc>(b_at(row, col));
            const Acc diff = x - y;
            // 异号有限值的差可能溢出，但按批大小缩放后的梯度仍可表示。
            const Acc scaled = std::isinf(diff) && std::isfinite(x) && std::isfinite(y)
                ? scale * x - scale * y
                : scale * diff;
            result[row * dims[1] + col] = static_cast<T>(scaled);
        }
    }
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::add_inplace_impl(Tensor<T>& dst, const Tensor<T>& src) const {
    return binary_inplace(dst, src, detail::add_to_span<T>);
}

template<TrainingValue T>
EngineResult<void> CpuEngine::add_scaled_inplace_impl(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const {
    return binary_inplace(dst, src, [alpha](std::span<T> out, std::span<const T> in) -> EngineResult<void> {
        detail::add_scaled_to_span(out, in, alpha);
        return {};
    });
}

template<CpuValue T, typename Op>
EngineResult<void> CpuEngine::binary_inplace(Tensor<T>& dst, const Tensor<T>& src, Op op) const {
    const auto out = contiguous_span(dst);
    const bool shared = storage_of(src).cpu_handle() == storage_of(dst).cpu_handle();
    return with_contiguous_source(dst, src, shared, [&](const Tensor<T>& input) {
        const auto& handle = storage_of(input).cpu_handle();
        const auto offset = static_cast<std::size_t>(input.layout().offset());
        return op(out, std::as_const(*handle).span().subspan(offset, out.size()));
    });
}

} // namespace neuralforge
