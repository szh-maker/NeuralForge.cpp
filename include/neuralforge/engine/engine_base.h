#pragma once

#include <cassert>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

#include <neuralforge/core/allocation.h>
#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/storage.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge::detail {

// 只在请求某种元素类型的操作时检查派生类，避免在 CRTP 基类实例化时访问未完成的类型。
template<typename Derived, DeviceContext Context>
class EngineBase {
    template<typename T>
    static constexpr bool supports_storage = requires(
        const Derived& engine, const std::shared_ptr<Context>& owner, const Storage<T>& storage,
        const Tensor<T>& input, Tensor<T>& output, std::span<T> dst, std::span<const T> src
    ) {
        { storage.belongs_to(std::as_const(*owner)) } noexcept -> std::same_as<bool>;
        { engine.template allocate_impl<T>(owner, std::size_t{}) } -> std::same_as<EngineResult<Storage<T>>>;
        { engine.zero_impl(output) } -> std::same_as<EngineResult<void>>;
        { engine.read_impl(input, dst) } -> std::same_as<EngineResult<void>>;
        { engine.write_impl(output, src) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_clone = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.clone_impl(input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T, typename Generator>
    static constexpr bool supports_generate = supports_storage<T> && requires(const Derived& engine, Tensor<T>& output, Generator& generator) {
        { generator() } -> std::convertible_to<T>;
        { engine.generate_impl(output, generator) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_matmul = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.matmul_impl(input, input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_add_column_bias = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.add_column_bias_impl(input, input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_sum_columns = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.sum_columns_impl(input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_where_positive = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.where_positive_impl(input, input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_normalized_exp_columns = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.normalized_exp_columns_impl(input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_normalized_exp_columns_backward = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.normalized_exp_columns_backward_impl(input, input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_squared_distance = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, std::size_t divisor) {
        { engine.squared_distance_impl(input, input, divisor) } -> std::same_as<EngineResult<accumulator_t<T>>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_scaled_difference = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, accumulator_t<T> scale, Tensor<T>& output) {
        { engine.scaled_difference_impl(input, input, scale, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_add = supports_storage<T> && requires(const Derived& engine, Tensor<T>& dst, const Tensor<T>& src) {
        { engine.add_inplace_impl(dst, src) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_add_scaled = supports_storage<T> && requires(const Derived& engine, Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) {
        { engine.add_scaled_inplace_impl(dst, src, alpha) } -> std::same_as<EngineResult<void>>;
    };

public:
    using context_type = Context;

    [[nodiscard]] bool valid() const noexcept;

    // 前置条件为 valid()。相同的设备描述符不保证两个上下文能互相访问。
    [[nodiscard]] DeviceInfo device() const noexcept;

    // 允许非连续矩阵。写入时另行检查连续性和重复地址。
    template<typename T>
    [[nodiscard]] EngineResult<void> check_matrix(const Tensor<T>& input) const noexcept requires supports_storage<T>;

    [[nodiscard]] static EngineResult<void> check_write_layout(const TensorLayout& layout) noexcept;

    // 两个连续张量的写入区间必须互不相交。空张量不占用任何元素。
    template<typename T>
    [[nodiscard]] EngineResult<void> check_disjoint(const Tensor<T>& a, const Tensor<T>& b) const noexcept requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> zeros(const Shape& shape) const requires supports_storage<T>;

    // 分配成功后按行主序调用同一个宿主生成器。空张量不调用，生成和转换异常向上传播。
    template<typename T, typename Generator>
    [[nodiscard]] EngineResult<Tensor<T>> generate(const Shape& shape, Generator&& generator) const requires supports_generate<T, Generator>;

    // 导入后张量拥有独立的连续存储；读写按逻辑行主序进行。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> from_host(const Shape& shape, std::span<const T> values) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<void> read(const Tensor<T>& input, std::span<std::type_identity_t<T>> destination) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<void> write(Tensor<T>& output, std::span<const std::type_identity_t<T>> values) const requires supports_storage<T>;

    // 视图共享存储并持有独立布局，创建视图不会触发后端数据搬运。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> reshape_view(const Tensor<T>& input, const Shape& target) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> transpose_view(const Tensor<T>& input) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> slice_view(
        const Tensor<T>& input, std::size_t axis, std::size_t start, std::size_t count, std::ptrdiff_t step = 1
    ) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> broadcast_view(const Tensor<T>& input, const Shape& target) const requires supports_storage<T>;

    // 同一后端内的深拷贝，源引擎验证归属，目标引擎提供独立连续存储。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> clone(const Tensor<T>& input) const requires supports_clone<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> copy_from(const Derived& source, const Tensor<T>& input) const requires supports_clone<T>;

    // 跨后端复制只接受两端都支持的元素类型。源端按逻辑顺序读取，目标端分配独立存储。
    template<typename T, typename Source, DeviceContext SourceContext>
    [[nodiscard]] EngineResult<Tensor<T>> copy_from(const EngineBase<Source, SourceContext>& source, const Tensor<T>& input) const
        requires (!std::same_as<Derived, Source> && supports_storage<T> && Engine<EngineBase<Source, SourceContext>, T>);

    // 同一上下文的 (M,K) × (K,N) 视图相乘，返回独立连续的 (M,N) 张量。K 为零时结果全零。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> matmul(const Tensor<T>& left, const Tensor<T>& right) const requires supports_matmul<T>;

    // 为 (M,N) 的每一列加上同一上下文的 (M,1) 偏置，返回独立连续的 (M,N) 张量。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> add_column_bias(const Tensor<T>& input, const Tensor<T>& bias) const requires supports_add_column_bias<T>;

    // 对 (M,N) 的每一行求和，返回独立连续的 (M,1) 张量。N 为零时各行的和均为零。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> sum_columns(const Tensor<T>& input) const requires supports_sum_columns<T>;

    // 同形二维张量逐元素选择。条件为正时保留 values，非正时置零，NaN 条件原样传播。
    // 输入允许共享存储或使用非连续视图，结果为独立的连续张量。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> where_positive(const Tensor<T>& condition, const Tensor<T>& values) const requires supports_where_positive<T>;

    // 对二维输入的每一列独立计算归一化指数。行数为零时返回 empty_reduction。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> normalized_exp_columns(const Tensor<T>& input) const requires supports_normalized_exp_columns<T>;

    // 从原始输入重算概率 p，逐列返回 p * (dy - dot(p, dy))。允许同形的非连续视图。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> normalized_exp_columns_backward(const Tensor<T>& input, const Tensor<T>& dy) const requires supports_normalized_exp_columns_backward<T>;

    // 同形二维张量的平方差之和除以 divisor，默认返回总和。空和为零，除数必须为正。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<accumulator_t<T>> squared_distance(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor = 1) const requires supports_squared_distance<T>;

    // 对同形二维张量计算 scale * (a - b)，返回独立的连续张量。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> scaled_difference(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale) const requires supports_scaled_difference<T>;

    // 原地操作要求连续目标，所有共享视图均可见。重叠输入按写入前的值计算。
    template<typename T>
    [[nodiscard]] EngineResult<void> zero_inplace(Tensor<T>& dst) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<void> add_inplace(Tensor<T>& dst, const Tensor<T>& src) const requires supports_add<T>;

    // dst += alpha * src，布局和重叠规则同 add_inplace。乘加完成后再转回 T。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> add_scaled_inplace(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const requires supports_add_scaled<T>;

protected:
    ~EngineBase() = default;

    [[nodiscard]] const Context& context() const noexcept;
    [[nodiscard]] static EngineError translate(LayoutError error) noexcept;

    template<typename T, typename Allocation>
    [[nodiscard]] static EngineResult<Storage<T>> wrap_allocation(std::expected<std::shared_ptr<Allocation>, AllocationError> allocation);

    // 提供给后端内核的借用，调用前须完成上下文检查。
    template<typename T>
    [[nodiscard]] static const Storage<T>& storage_of(const Tensor<T>& input) noexcept;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_matrix_pair(const Tensor<T>& a, const Tensor<T>& b) const noexcept;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_inplace(const Tensor<T>& dst, const Tensor<T>& src) const noexcept;

    // 只用于已校验的非空原地操作，回调执行期间保留必要的源快照。
    template<typename T, typename Op>
    [[nodiscard]] EngineResult<void> with_contiguous_source(const Tensor<T>& dst, const Tensor<T>& src, bool shared, Op op) const;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_transfer(std::span<const Tensor<T>> tensors, std::size_t count) const noexcept;

private:
    // 跨后端复制在分配目标前检查源归属，无须具体引擎彼此声明友元。
    template<typename, DeviceContext>
    friend class EngineBase;

    // 限制基类的构造和赋值，避免切片或把无关类型静态转换为 Derived。
    friend Derived;

    explicit EngineBase(std::shared_ptr<Context> context) noexcept;
    EngineBase(const EngineBase&) noexcept = default;
    EngineBase(EngineBase&&) noexcept = default;
    EngineBase& operator=(const EngineBase&) noexcept = default;
    EngineBase& operator=(EngineBase&&) noexcept = default;

    [[nodiscard]] const Derived& derived() const noexcept;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_access(const Storage<T>& storage) const noexcept;

    template<typename T>
    [[nodiscard]] static EngineResult<Tensor<T>> make_tensor(Storage<T> storage, TensorLayout layout);

    // 新分配只供完整覆盖的内部路径使用，初始化成功前不交给调用者。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> allocate(const Shape& shape) const;

    template<typename T, typename Kernel>
    [[nodiscard]] EngineResult<Tensor<T>> compute_matrix(const Shape& shape, Kernel kernel) const;

    template<TrainingValue T, typename Kernel>
    [[nodiscard]] EngineResult<Tensor<T>> compute_exp_columns(const Tensor<T>& input, Kernel kernel) const;

    template<typename T, typename Transform>
    [[nodiscard]] EngineResult<Tensor<T>> transform_view(const Tensor<T>& input, Transform transform) const;

    std::shared_ptr<Context> context_;
};

template<typename Derived, DeviceContext Context>
EngineBase<Derived, Context>::EngineBase(std::shared_ptr<Context> context) noexcept
    : context_(std::move(context)) {}

template<typename Derived, DeviceContext Context>
const Derived& EngineBase<Derived, Context>::derived() const noexcept {
    return static_cast<const Derived&>(*this);
}

template<typename Derived, DeviceContext Context>
const Context& EngineBase<Derived, Context>::context() const noexcept {
    assert(valid());
    return *context_;
}

template<typename Derived, DeviceContext Context>
bool EngineBase<Derived, Context>::valid() const noexcept {
    return static_cast<bool>(context_);
}

template<typename Derived, DeviceContext Context>
DeviceInfo EngineBase<Derived, Context>::device() const noexcept {
    return context().device();
}

template<typename Derived, DeviceContext Context>
template<typename T>
const Storage<T>& EngineBase<Derived, Context>::storage_of(const Tensor<T>& input) noexcept {
    assert(input.valid());
    return input.storage_;
}

template<typename Derived, DeviceContext Context>
EngineError EngineBase<Derived, Context>::translate(LayoutError error) noexcept {
    const auto code = error == LayoutError::allocation_failure
        ? EngineErrorCode::allocation_failure : EngineErrorCode::layout_error;
    return {code, error};
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Allocation>
EngineResult<Storage<T>> EngineBase<Derived, Context>::wrap_allocation(std::expected<std::shared_ptr<Allocation>, AllocationError> allocation) {
    if (!allocation) {
        switch (allocation.error()) {
        case AllocationError::invalid_context:
            return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
        case AllocationError::size_overflow:
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        case AllocationError::allocation_failure:
            return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
        }
        std::unreachable();
    }
    auto storage = Storage<T>::from_allocation(std::move(*allocation));
    if (!storage) {
        const auto code = storage.error() == StorageError::size_overflow ? EngineErrorCode::size_overflow : EngineErrorCode::invalid_tensor;
        return std::unexpected(EngineError{code});
    }
    return std::move(*storage);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_access(const Storage<T>& storage) const noexcept {
    if (!storage.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
    }
    if (!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if (!storage.belongs_to(context())) {
        return std::unexpected(EngineError{EngineErrorCode::device_mismatch});
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_matrix(const Tensor<T>& input) const noexcept requires supports_storage<T> {
    if (auto status = check_access(input.storage_); !status) {
        return status;
    }
    if (input.layout_.shape().rank() != 2) {
        return std::unexpected(translate(LayoutError::rank_mismatch));
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_matrix_pair(const Tensor<T>& a, const Tensor<T>& b) const noexcept {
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

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::make_tensor(Storage<T> storage, TensorLayout layout) {
    if (auto status = layout.validate_storage(storage.size()); !status) {
        return std::unexpected(translate(status.error()));
    }
    return Tensor<T>(std::move(storage), std::move(layout));
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_transfer(std::span<const Tensor<T>> tensors, std::size_t count) const noexcept {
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

template<typename Derived, DeviceContext Context>
EngineResult<void> EngineBase<Derived, Context>::check_write_layout(const TensorLayout& layout) noexcept {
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

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_disjoint(const Tensor<T>& a, const Tensor<T>& b) const noexcept requires supports_storage<T> {
    if (auto status = check_access(a.storage_); !status) {
        return status;
    }
    if (auto status = check_access(b.storage_); !status) {
        return status;
    }
    if (!a.layout_.is_contiguous() || !b.layout_.is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    if (a.storage_.shares_allocation(b.storage_)) {
        const auto left = a.layout_.address_bounds();
        const auto right = b.layout_.address_bounds();
        if (left && right && left->first <= right->last && right->first <= left->last) {
            return std::unexpected(EngineError{EngineErrorCode::overlapping_write});
        }
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_inplace(const Tensor<T>& dst, const Tensor<T>& src) const noexcept {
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
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Op>
EngineResult<void> EngineBase<Derived, Context>::with_contiguous_source(const Tensor<T>& dst, const Tensor<T>& src, bool shared, Op op) const {
    const auto a = *dst.layout_.address_bounds();
    const auto b = *src.layout_.address_bounds();
    const bool shifted_overlap = shared && a.first != b.first && a.first <= b.last && b.first <= a.last;
    if (src.layout_.is_contiguous() && !shifted_overlap) {
        return op(src);
    }
    auto snapshot = clone(src);
    if (!snapshot) {
        return std::unexpected(snapshot.error());
    }
    return op(std::as_const(*snapshot));
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::allocate(const Shape& shape) const {
    if (!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if (shape.numel() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    auto layout = TensorLayout::contiguous(shape);
    if (!layout) {
        return std::unexpected(translate(layout.error()));
    }
    auto storage = derived().template allocate_impl<T>(context_, shape.numel());
    if (!storage) {
        return std::unexpected(storage.error());
    }
    if (auto status = check_access(*storage); !status) {
        return std::unexpected(status.error());
    }
    return make_tensor(std::move(*storage), std::move(*layout));
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::zeros(const Shape& shape) const requires supports_storage<T> {
    auto output = allocate<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }
    if (auto status = derived().zero_impl(*output); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Generator>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::generate(const Shape& shape, Generator&& generator) const requires supports_generate<T, Generator> {
    auto output = allocate<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }
    if (auto status = derived().generate_impl(*output, generator); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::from_host(const Shape& shape, std::span<const T> values) const requires supports_storage<T> {
    if (!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if (values.size() != shape.numel()) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    auto output = allocate<T>(shape);
    if (!output || values.empty()) {
        return output;
    }
    if (auto status = derived().write_impl(*output, values); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::read(const Tensor<T>& input, std::span<std::type_identity_t<T>> destination) const requires supports_storage<T> {
    if (auto status = check_transfer<T>({&input, 1}, destination.size()); !status || destination.empty()) {
        return status;
    }
    return derived().read_impl(input, destination);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::write(Tensor<T>& output, std::span<const std::type_identity_t<T>> values) const requires supports_storage<T> {
    if (auto status = check_transfer<T>({&output, 1}, values.size()); !status || values.empty()) {
        return status;
    }
    if (auto status = check_write_layout(output.layout_); !status) {
        return status;
    }
    return derived().write_impl(output, values);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::clone(const Tensor<T>& input) const requires supports_clone<T> {
    return copy_from(derived(), input);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::copy_from(const Derived& source, const Tensor<T>& input) const requires supports_clone<T> {
    if (auto status = source.check_access(input.storage_); !status) {
        return std::unexpected(status.error());
    }
    auto output = allocate<T>(input.layout_.shape());
    if (!output || input.layout_.shape().empty()) {
        return output;
    }
    if (auto status = derived().clone_impl(input, *output); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Source, DeviceContext SourceContext>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::copy_from(const EngineBase<Source, SourceContext>& source, const Tensor<T>& input) const
    requires (!std::same_as<Derived, Source> && supports_storage<T> && Engine<EngineBase<Source, SourceContext>, T>) {
    if (auto status = source.check_access(input.storage_); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = input.layout_.shape();
    auto output = allocate<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }

    // 可借用连续宿主目标时直接读入，其他后端通过临时数组传输。
    if constexpr (requires { { derived().contiguous_span(*output) } -> std::same_as<std::span<T>>; }) {
        if (auto status = source.read(input, derived().contiguous_span(*output)); !status) {
            return std::unexpected(status.error());
        }
    } else {
        try {
            auto host = std::make_unique_for_overwrite<T[]>(shape.numel());
            std::span<T> values(host.get(), shape.numel());
            if (auto status = source.read(input, values); !status) {
                return std::unexpected(status.error());
            }
            if (auto status = derived().write_impl(*output, std::span<const T>{values}); !status) {
                return std::unexpected(status.error());
            }
        } catch (const std::bad_alloc&) {
            return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
        }
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Kernel>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::compute_matrix(const Shape& shape, Kernel kernel) const {
    // 广播视图本身可能只有一个元素，先检查内核的索引范围再分配连续输出。
    if constexpr (requires { context().max_kernel_elements(); }) {
        if (shape.numel() > context().max_kernel_elements()) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
    }
    auto output = allocate<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }
    if (auto status = kernel(*output); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::matmul(const Tensor<T>& left, const Tensor<T>& right) const requires supports_matmul<T> {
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
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    // 空内积的每个输出元素都为零，不能交给需要非空输入的内核。
    if (a[1] == 0) {
        return zeros<T>(*shape);
    }
    return compute_matrix<T>(*shape, [&](Tensor<T>& output) {
        return derived().matmul_impl(left, right, output);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::add_column_bias(const Tensor<T>& input, const Tensor<T>& bias) const requires supports_add_column_bias<T> {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_matrix(bias); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = input.layout_.shape();
    const auto bias_dims = bias.layout_.shape().dimensions();
    if (bias_dims[0] != shape.dimensions()[0] || bias_dims[1] != 1) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    return compute_matrix<T>(shape, [&](Tensor<T>& output) {
        return derived().add_column_bias_impl(input, bias, output);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::sum_columns(const Tensor<T>& input) const requires supports_sum_columns<T> {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = input.layout_.shape();
    auto output_shape = Shape::create({shape.dimensions()[0], 1});
    if (!output_shape) {
        const auto code = output_shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    if (shape.empty()) {
        return zeros<T>(*output_shape);
    }
    return compute_matrix<T>(*output_shape, [&](Tensor<T>& output) {
        return derived().sum_columns_impl(input, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::where_positive(const Tensor<T>& condition, const Tensor<T>& values) const requires supports_where_positive<T> {
    if (auto status = check_matrix_pair(condition, values); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<T>(condition.layout_.shape(), [&](Tensor<T>& output) {
        return derived().where_positive_impl(condition, values, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, typename Kernel>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::compute_exp_columns(const Tensor<T>& input, Kernel kernel) const {
    const auto& shape = input.layout_.shape();
    if (shape.dimensions()[0] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    // 需要额外工作区的后端在分配输出前检查容量，避免超大广播视图掩盖溢出。
    if constexpr (requires { derived().check_exp_capacity(input); }) {
        if (auto status = derived().check_exp_capacity(input); !status) {
            return std::unexpected(status.error());
        }
    }
    return compute_matrix<T>(shape, kernel);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::normalized_exp_columns(const Tensor<T>& input) const requires supports_normalized_exp_columns<T> {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    return compute_exp_columns(input, [&](Tensor<T>& output) {
        return derived().normalized_exp_columns_impl(input, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::normalized_exp_columns_backward(const Tensor<T>& input, const Tensor<T>& dy) const
    requires supports_normalized_exp_columns_backward<T> {
    if (auto status = check_matrix_pair(input, dy); !status) {
        return std::unexpected(status.error());
    }
    return compute_exp_columns(input, [&](Tensor<T>& output) {
        return derived().normalized_exp_columns_backward_impl(input, dy, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<accumulator_t<T>> EngineBase<Derived, Context>::squared_distance(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor) const
    requires supports_squared_distance<T> {
    if (auto status = check_matrix_pair(a, b); !status) {
        return std::unexpected(status.error());
    }
    if (divisor == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    if (a.layout_.shape().empty()) {
        return accumulator_t<T>{};
    }
    return derived().squared_distance_impl(a, b, divisor);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::scaled_difference(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale) const
    requires supports_scaled_difference<T> {
    if (auto status = check_matrix_pair(a, b); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<T>(a.layout_.shape(), [&](Tensor<T>& output) {
        return derived().scaled_difference_impl(a, b, scale, output);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::zero_inplace(Tensor<T>& dst) const requires supports_storage<T> {
    if (auto status = check_access(dst.storage_); !status) {
        return status;
    }
    if (!dst.layout_.is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    if (dst.layout_.shape().empty()) {
        return {};
    }
    return derived().zero_impl(dst);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::add_inplace(Tensor<T>& dst, const Tensor<T>& src) const requires supports_add<T> {
    if (auto status = check_inplace(dst, src); !status || dst.layout_.shape().empty()) {
        return status;
    }
    return derived().add_inplace_impl(dst, src);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<void> EngineBase<Derived, Context>::add_scaled_inplace(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const requires supports_add_scaled<T> {
    if (auto status = check_inplace(dst, src); !status || dst.layout_.shape().empty()) {
        return status;
    }
    return derived().add_scaled_inplace_impl(dst, src, alpha);
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Transform>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::transform_view(const Tensor<T>& input, Transform transform) const {
    if (auto status = check_access(input.storage_); !status) {
        return std::unexpected(status.error());
    }
    auto layout = transform(input.layout_);
    if (!layout) {
        return std::unexpected(translate(layout.error()));
    }
    return make_tensor(input.storage_, std::move(*layout));
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::reshape_view(const Tensor<T>& input, const Shape& target) const requires supports_storage<T> {
    return transform_view(input, [&target](const TensorLayout& layout) {
        return layout.reshape_view(target);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::transpose_view(const Tensor<T>& input) const requires supports_storage<T> {
    return transform_view(input, [](const TensorLayout& layout) { return layout.transpose(); });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::slice_view(const Tensor<T>& input, std::size_t axis, std::size_t start, std::size_t count, std::ptrdiff_t step) const requires supports_storage<T> {
    return transform_view(input, [axis, start, count, step](const TensorLayout& layout) {
        return layout.slice(axis, start, count, step);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::broadcast_view(const Tensor<T>& input, const Shape& target) const requires supports_storage<T> {
    return transform_view(input, [&target](const TensorLayout& layout) {
        return layout.broadcast_to(target);
    });
}

} // namespace neuralforge::detail
