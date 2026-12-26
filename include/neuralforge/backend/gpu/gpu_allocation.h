#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

#include <neuralforge/backend/gpu/gpu_context.h>
#include <neuralforge/core/allocation.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>

namespace neuralforge {
class GpuEngine;
}

namespace neuralforge::detail {

// 这里只约束按字节存储的元素，算子支持的精度由各后端另行检查。
template<typename T>
concept GpuStorageValue = std::same_as<T, std::remove_cv_t<T>> && !std::same_as<T, bool> &&
    (std::is_arithmetic_v<T> || std::same_as<T, f16>);

template<typename T>
class GpuAllocation final : public Allocation<GpuAllocation<T>, T, GpuContext> {
    using Base = Allocation<GpuAllocation<T>, T, GpuContext>;

public:
    using value_type = typename Base::value_type;
    using size_type = typename Base::size_type;
    using context_type = typename Base::context_type;
    using Result = std::expected<std::shared_ptr<GpuAllocation>, AllocationError>;

    // context 的共享所有权须覆盖其生命周期。空资源也保留上下文。
    [[nodiscard]] static Result create(std::shared_ptr<context_type> context, size_type count) requires GpuStorageValue<T>;

    [[nodiscard]] DeviceInfo device_impl() const noexcept;
    [[nodiscard]] size_type size_impl() const noexcept;
    [[nodiscard]] bool belongs_to_impl(const context_type& context) const noexcept;

private:
    friend class neuralforge::GpuEngine;

    // 仅供同步传输使用，禁止将原生缓冲区当作已构造的 T 数组解引用。
    [[nodiscard]] std::span<const std::byte> bytes() const & noexcept;
    [[nodiscard]] std::span<std::byte> writable_bytes() & noexcept;

    GpuAllocation(std::shared_ptr<context_type> context, GpuContext::BufferHandle buffer, size_type count) noexcept;

    // 成员逆序析构，先释放设备缓冲区，再释放上下文。
    std::shared_ptr<context_type> context_;
    GpuContext::BufferHandle buffer_;
    size_type size_;
};

template<typename T>
GpuAllocation<T>::Result GpuAllocation<T>::create(std::shared_ptr<context_type> context, size_type count) requires GpuStorageValue<T> {
    if (!context || context.use_count() == 0) {
        return std::unexpected(AllocationError::invalid_context);
    }
    if (count > std::numeric_limits<size_type>::max() / sizeof(value_type)) {
        return std::unexpected(AllocationError::size_overflow);
    }

    try {
        auto buffer = context->allocate(count * sizeof(value_type));
        if (!buffer) {
            return std::unexpected(buffer.error());
        }
        return std::shared_ptr<GpuAllocation>(new GpuAllocation(std::move(context), std::move(*buffer), count));
    } catch (const std::bad_alloc&) {
        return std::unexpected(AllocationError::allocation_failure);
    }
}

template<typename T>
DeviceInfo GpuAllocation<T>::device_impl() const noexcept {
    return context_->device();
}

template<typename T>
GpuAllocation<T>::size_type GpuAllocation<T>::size_impl() const noexcept {
    return size_;
}

template<typename T>
bool GpuAllocation<T>::belongs_to_impl(const context_type& context) const noexcept {
    return context_.get() == std::addressof(context);
}

template<typename T>
std::span<const std::byte> GpuAllocation<T>::bytes() const & noexcept {
    return context_->map(buffer_.get(), size_ * sizeof(T));
}

template<typename T>
std::span<std::byte> GpuAllocation<T>::writable_bytes() & noexcept {
    return context_->map(buffer_.get(), size_ * sizeof(T));
}

template<typename T>
GpuAllocation<T>::GpuAllocation(std::shared_ptr<context_type> context, GpuContext::BufferHandle buffer, size_type count) noexcept
    : context_(std::move(context)), buffer_(std::move(buffer)), size_(count) {}

} // namespace neuralforge::detail
