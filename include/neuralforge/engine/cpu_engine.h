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
#include <neuralforge/engine/detail/classification.h>
#include <neuralforge/engine/detail/cross_entropy.h>
#include <neuralforge/engine/detail/inplace.h>
#include <neuralforge/engine/detail/normalized_exp.h>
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

    // 只检查布局能否直接写入，供调用方在分配宿主缓冲前验证目标。
    [[nodiscard]] static EngineResult<void> check_write_layout(const TensorLayout& layout) noexcept;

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

    // 按目标顺序将平铺的主机数据写入连续张量。共享区间的写入值须逐位相同，
    // 否则返回 overlapping_write。所有检查通过后才修改存储，失败时所有目标保持原值。
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> write_many(std::span<Tensor<T>> outputs, std::span<const std::type_identity_t<T>> values) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> slice_view(const Tensor<T>& input, std::size_t axis, std::size_t start, std::size_t count, std::ptrdiff_t step = 1) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> broadcast_view(const Tensor<T>& input, const Shape& target) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> clone(const Tensor<T>& input) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> copy_from(const CpuEngine& source_engine, const Tensor<T>& input) const;

    // 按逻辑列索引从 [M, N] 复制到独立连续的 [M, indices.size()]，保留顺序和重复列。
    // 索引从零开始，越界返回 layout_error 并保留 index_out_of_bounds。
    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> gather_columns(const Tensor<T>& input, std::span<const std::size_t> indices) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> matmul(const Tensor<T>& left, const Tensor<T>& right) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> add_column_bias(const Tensor<T>& input, const Tensor<T>& bias) const;

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> sum_columns(const Tensor<T>& input) const;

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

    // 同形二维张量逐元素选择。条件为正时保留 values，非正时置零，NaN 条件原样传播。
    // 输入允许共享存储或使用非连续视图，结果为独立的连续张量。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> where_positive(const Tensor<T>& condition, const Tensor<T>& values) const;

    // 对二维输入的每一列独立计算归一化指数。行数为零时返回 empty_reduction。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> normalized_exp_columns(const Tensor<T>& input) const;

    // 从原始输入重算概率 p，逐列返回 p * (dy - dot(p, dy))。允许同形的非连续视图。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> normalized_exp_columns_backward(const Tensor<T>& input, const Tensor<T>& dy) const;

    // 沿每列计算 -sum(target * log_softmax(input))，跨列求和后除以正整数 divisor。
    // target 为 [1, batch] 的整数类别或同形概率分布，非法标签返回 invalid_argument。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<accumulator_t<T>> negative_log_softmax_sum(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const;

    // 对每列计算 (sum(target) * softmax(input) - target) / divisor，整数类别等价于独热标签。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<Tensor<T>> normalized_exp_difference(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const;

    // 同形二维张量的平方差之和除以 divisor，默认返回总和。空和为零，除数必须为正。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<accumulator_t<T>> squared_distance(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor = 1) const;

    // 对同形二维张量计算 scale * (a - b)，返回独立的连续张量。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> scaled_difference(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale) const;

    // 原地清零连续目标，所有共享存储的视图都能观察到修改。
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> zero_inplace(Tensor<T>& dst) const;

    // 目标必须连续，源与目标同形。重叠时按写入前的源值累加。
    // 非 bool 整数加法越界时返回 arithmetic_overflow，整个目标保持原值。
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> add_inplace(Tensor<T>& dst, const Tensor<T>& src) const;

    // dst += alpha * src，布局和重叠规则同 add_inplace。乘加完成后再转回 T。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> add_scaled_inplace(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const;

private:
    explicit CpuEngine(std::shared_ptr<detail::CpuContext> context) noexcept;
    static EngineError translate(LayoutError error) noexcept;

    template<CpuValue T>
    [[nodiscard]] EngineResult<void> check_access(const Storage<T>& storage) const noexcept;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> check_matrix_pair(const Tensor<T>& a, const Tensor<T>& b) const noexcept;

    template<CpuValue T>
    [[nodiscard]] EngineResult<void> check_transfer(std::span<const Tensor<T>> tensors, std::size_t count) const;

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

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<void> check_class_layout(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const;

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<void> check_class_targets(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const;

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> check_exp_shape(const Tensor<T>& input) noexcept;

    template<TrainingValue T, typename Transform>
    [[nodiscard]] EngineResult<Tensor<T>> transform_exp_columns(const Tensor<T>& input, Transform transform) const;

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
EngineResult<void> CpuEngine::check_transfer(std::span<const Tensor<T>> tensors, std::size_t count) const {
    if (tensors.empty() && !valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    std::size_t total = 0;
    for (const auto& tensor : tensors) {
        if (auto status = check_access(tensor.storage_); !status) {
            return status;
        }
        const auto size = tensor.layout_.shape().numel();
        if (size > std::numeric_limits<std::size_t>::max() - total) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        total += size;
    }
    if (count != total) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::read(const Tensor<T>& input, std::span<std::type_identity_t<T>> destination) const {
    if (auto status = check_transfer<T>({&input, 1}, destination.size()); !status || destination.empty()) {
        return status;
    }
    copy_to_contiguous(input, destination);
    return {};
}

template<CpuValue T>
std::span<T> CpuEngine::contiguous_span(Tensor<T>& output) {
    const auto& handle = output.storage_.cpu_handle();
    const auto& layout = output.layout_;
    return handle->span().subspan(static_cast<std::size_t>(layout.offset()), layout.shape().numel());
}

template<CpuValue T>
void CpuEngine::copy_to_contiguous(const Tensor<T>& input, std::span<T> destination) {
    const auto& layout = input.layout_;
    const auto& handle = input.storage_.cpu_handle();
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
    const auto& handle = input.storage_.cpu_handle();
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

inline EngineResult<void> CpuEngine::check_write_layout(const TensorLayout& layout) noexcept {
    if (layout.is_contiguous()) {
        return {};
    }
    const auto dimensions = layout.shape().dimensions();
    const auto strides = layout.strides();
    for (std::size_t axis = 0; axis < dimensions.size(); ++axis) {
        if (dimensions[axis] > 1 && strides[axis] == 0) {
            return std::unexpected(EngineError{EngineErrorCode::overlapping_write});
        }
    }
    return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
}

template<CpuValue T>
EngineResult<void> CpuEngine::write(Tensor<T>& output, std::span<const std::type_identity_t<T>> values) const {
    return write_many<T>({&output, 1}, values);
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
        if (auto status = check_write_layout(output.layout_); !status) {
            return status;
        }
        const auto start = static_cast<std::size_t>(output.layout_.offset());
        const auto size = output.layout_.shape().numel();
        auto previous = values;
        for (const auto& other : outputs.first(i)) {
            const auto block = previous.first(other.layout_.shape().numel());
            previous = previous.subspan(block.size());
            if (output.storage_.cpu_handle() != other.storage_.cpu_handle()) {
                continue;
            }
            const auto offset = static_cast<std::size_t>(other.layout_.offset());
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
EngineResult<Tensor<T>> CpuEngine::gather_columns(const Tensor<T>& input, std::span<const std::size_t> indices) const {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }

    const auto dims = input.layout_.shape().dimensions();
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

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<void> CpuEngine::check_class_layout(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const {
    if (auto status = check_matrix(input); !status) {
        return status;
    }
    if (auto status = check_matrix(target); !status) {
        return status;
    }
    const auto dims = input.layout_.shape().dimensions();
    const auto labels = target.layout_.shape().dimensions();
    if (labels[0] != (std::integral<Target> ? 1 : dims[0]) || labels[1] != dims[1]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (divisor == 0 || input.layout_.shape().empty()) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    return {};
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<void> CpuEngine::check_class_targets(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const {
    if (auto status = check_class_layout(input, target, divisor); !status) {
        return status;
    }
    return detail::check_target_values(matrix_reader(target), input.layout_.shape().dimensions());
}

template<TrainingValue T>
EngineResult<Tensor<std::size_t>> CpuEngine::argmax_columns(const Tensor<T>& scores) const {
    if (auto status = check_matrix(scores); !status) {
        return std::unexpected(status.error());
    }
    const auto dims = scores.layout_.shape().dimensions();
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
    const auto status = detail::visit_class_pairs(matrix_reader(scores), matrix_reader(target), scores.layout_.shape().dimensions(), count);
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
    const auto dims = scores.layout_.shape().dimensions();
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
EngineResult<Tensor<T>> CpuEngine::where_positive(const Tensor<T>& condition, const Tensor<T>& values) const {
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
EngineResult<void> CpuEngine::check_exp_shape(const Tensor<T>& input) noexcept {
    using Wide = std::common_type_t<double, accumulator_t<T>>;
    const auto& shape = input.layout_.shape();
    const auto rows = shape.dimensions()[0];
    if (rows == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (!shape.empty() && (rows > max / sizeof(Wide) || shape.numel() > max / sizeof(T))) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    return {};
}

template<TrainingValue T>
EngineResult<Tensor<T>> CpuEngine::normalized_exp_columns(const Tensor<T>& input) const {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_exp_shape(input); !status) {
        return std::unexpected(status.error());
    }
    return transform_exp_columns(input, [](auto, std::size_t, const auto&) {});
}

template<TrainingValue T>
EngineResult<Tensor<T>> CpuEngine::normalized_exp_columns_backward(const Tensor<T>& input, const Tensor<T>& dy) const {
    if (auto status = check_matrix_pair(input, dy); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_exp_shape(input); !status) {
        return std::unexpected(status.error());
    }
    const auto dy_at = matrix_reader(dy);
    return transform_exp_columns(input, [&](auto p, std::size_t col, const auto& stats) {
        detail::apply_normalized_exp_gradient(p, dy_at, col, stats.peak);
    });
}

template<TrainingValue T, typename Transform>
EngineResult<Tensor<T>> CpuEngine::transform_exp_columns(const Tensor<T>& input, Transform transform) const {
    const auto& shape = input.layout_.shape();
    const auto dims = shape.dimensions();
    const auto rows = dims[0];
    const auto cols = dims[1];
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;
    auto output = zeros<T>(shape);
    if (!output || cols == 0) {
        return output;
    }

    // 复用一列工作区。反向传播直接使用未舍入的概率，避免小概率在 f16 中提前下溢。
    std::unique_ptr<Wide[]> buffer;
    try {
        buffer = std::make_unique_for_overwrite<Wide[]>(rows);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }

    const auto x_at = matrix_reader(input);
    const std::span<Wide> p{buffer.get(), rows};
    auto result = contiguous_span(*output);
    for (std::size_t col = 0; col < cols; ++col) {
        const auto stats = detail::shifted_exp_column(x_at, col, rows, p);
        transform(p, col, stats);
        for (std::size_t row = 0; row < rows; ++row) {
            result[row * cols + col] = static_cast<T>(static_cast<Acc>(p[row]));
        }
    }
    return output;
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<accumulator_t<T>> CpuEngine::negative_log_softmax_sum(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const {
    if (auto status = check_class_targets(input, target, divisor); !status) {
        return std::unexpected(status.error());
    }
    return detail::negative_log_softmax_sum(matrix_reader(input), matrix_reader(target), input.layout_.shape().dimensions(), divisor);
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<Tensor<T>> CpuEngine::normalized_exp_difference(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const {
    if (auto status = check_class_layout(input, target, divisor); !status) {
        return std::unexpected(status.error());
    }
    // 广播标签可能极大。先检查输出和单列工作区的容量，再逐个校验标签。
    if (auto status = check_exp_shape(input); !status) {
        return std::unexpected(status.error());
    }
    const auto y_at = matrix_reader(target);
    if (auto status = detail::check_target_values(y_at, input.layout_.shape().dimensions()); !status) {
        return std::unexpected(status.error());
    }
    return transform_exp_columns(input, [&](auto p, std::size_t col, const auto& stats) {
        detail::apply_target_difference(p, stats, [&](std::size_t row) { return y_at(row, col); }, divisor);
    });
}

template<TrainingValue T>
EngineResult<accumulator_t<T>> CpuEngine::squared_distance(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor) const {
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
EngineResult<Tensor<T>> CpuEngine::scaled_difference(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale) const {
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
    return binary_inplace(dst, src, detail::add_to_span<T>);
}

template<TrainingValue T>
EngineResult<void> CpuEngine::add_scaled_inplace(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const {
    return binary_inplace(dst, src, [alpha](std::span<T> out, std::span<const T> in) -> EngineResult<void> {
        detail::add_scaled_to_span(out, in, alpha);
        return {};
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
    const bool shifted_overlap = src.storage_.cpu_handle() == dst.storage_.cpu_handle() &&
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
    const auto& handle = input.storage_.cpu_handle();
    const auto offset = static_cast<std::size_t>(input.layout_.offset());
    const auto in = std::as_const(*handle).span().subspan(offset, out.size());
    return op(out, in);
}

} // namespace neuralforge
