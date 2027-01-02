#pragma once

#include <cassert>
#include <concepts>
#include <expected>
#include <limits>
#include <memory>
#include <utility>
#include <variant>

#include <neuralforge/backend/cpu/cpu_allocation.h>
#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/backend/gpu/gpu_allocation.h>
#include <neuralforge/backend/gpu/gpu_context.h>
#include <neuralforge/core/device.h>

namespace neuralforge {

class CpuEngine;
class GpuEngine;

namespace detail {
class TensorInterval;
}

enum class StorageError {
    invalid_allocation,
    size_overflow
};

template<typename T>
class Storage {
    using CpuAllocation = detail::CpuAllocation<T>;
    using GpuAllocation = detail::GpuAllocation<T>;

    using CpuHandle = std::shared_ptr<CpuAllocation>;
    using GpuHandle = std::shared_ptr<GpuAllocation>;

    using Handle = std::variant<std::monostate, CpuHandle, GpuHandle>;

public:
    using value_type = typename CpuAllocation::value_type;
    using size_type = typename CpuAllocation::size_type;
    using Result = std::expected<Storage, StorageError>;

    Storage(const Storage&) noexcept = default;
    Storage(Storage&& other) noexcept;
    Storage& operator=(Storage other) noexcept;

    // 调用方须保证该句柄的共享所有权覆盖所指 allocation 的生命周期。
    // 后端通常直接传入 allocation 工厂返回的 shared_ptr。
    template<typename A>
    requires(std::same_as<A, CpuAllocation> || std::same_as<A, GpuAllocation>)
    [[nodiscard]] static Result from_allocation(std::shared_ptr<A> allocation) noexcept;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] DeviceInfo device() const noexcept;
    [[nodiscard]] size_type size() const noexcept;
    [[nodiscard]] size_type size_bytes() const noexcept;

    // 两个有效句柄指向同一分配时返回 true。视图是否重叠由引擎结合布局判断。
    [[nodiscard]] bool shares_allocation(const Storage& other) const noexcept;
    [[nodiscard]] bool belongs_to(const detail::CpuContext& context) const noexcept;
    [[nodiscard]] bool belongs_to(const detail::GpuContext& context) const noexcept;

    void swap(Storage& other) noexcept;

private:
    friend class CpuEngine;
    friend class GpuEngine;
    friend class detail::TensorInterval;
    Storage() noexcept = default;
    Storage(Handle handle, size_type count, DeviceInfo device) noexcept;

    // 各引擎完成上下文检查后才能访问对应的句柄。
    [[nodiscard]] const void* allocation_id() const noexcept;
    [[nodiscard]] const CpuHandle& cpu_handle() const noexcept;
    [[nodiscard]] const GpuHandle& gpu_handle() const noexcept;

    Handle handle_;
    size_type size_{0};
    DeviceInfo device_{};
};

template<typename T>
Storage<T>::Storage(Storage&& other) noexcept {
    swap(other);
}

template<typename T>
Storage<T>& Storage<T>::operator=(Storage other) noexcept {
    swap(other);
    return *this;
}

template<typename T>
template<typename A>
requires(std::same_as<A, typename Storage<T>::CpuAllocation> || std::same_as<A, typename Storage<T>::GpuAllocation>)
auto Storage<T>::from_allocation(std::shared_ptr<A> allocation) noexcept -> Result {
    static_assert(std::same_as<typename A::value_type, value_type>);
    static_assert(std::same_as<typename A::size_type, size_type>);

    // 空所有者的别名 shared_ptr 也可能有非空的 get()。
    if (!allocation || allocation.use_count() == 0) {
        return std::unexpected(StorageError::invalid_allocation);
    }

    const auto count = allocation->size();
    if (count > std::numeric_limits<size_type>::max() / sizeof(value_type)) {
        return std::unexpected(StorageError::size_overflow);
    }

    const auto device = allocation->device();
    return Storage(Handle{std::move(allocation)}, count, device);
}

template<typename T>
[[nodiscard]] bool Storage<T>::valid() const noexcept {
    return !std::holds_alternative<std::monostate>(handle_);
}

template<typename T>
[[nodiscard]] DeviceInfo Storage<T>::device() const noexcept {
    assert(valid());
    return device_;
}

template<typename T>
[[nodiscard]] Storage<T>::size_type Storage<T>::size() const noexcept {
    return size_;
}

template<typename T>
[[nodiscard]] Storage<T>::size_type Storage<T>::size_bytes() const noexcept {
    return size_ * sizeof(value_type);
}

template<typename T>
bool Storage<T>::shares_allocation(const Storage& other) const noexcept {
    return valid() && handle_ == other.handle_;
}

template<typename T>
[[nodiscard]] bool Storage<T>::belongs_to(const detail::CpuContext& context) const noexcept {
    const auto* owner = std::get_if<CpuHandle>(&handle_);
    return owner && (*owner)->belongs_to(context);
}

template<typename T>
[[nodiscard]] bool Storage<T>::belongs_to(const detail::GpuContext& context) const noexcept {
    const auto* owner = std::get_if<GpuHandle>(&handle_);
    return owner && (*owner)->belongs_to(context);
}

template<typename T>
const void* Storage<T>::allocation_id() const noexcept {
    // 与 shares_allocation 一样按分配对象区分视图，CPU 与 GPU 均无需映射数据。
    assert(valid());
    if (const auto* cpu = std::get_if<CpuHandle>(&handle_)) {
        return cpu->get();
    }
    return gpu_handle().get();
}

template<typename T>
auto Storage<T>::cpu_handle() const noexcept -> const CpuHandle& {
    return std::get<CpuHandle>(handle_);
}

template<typename T>
auto Storage<T>::gpu_handle() const noexcept -> const GpuHandle& {
    return std::get<GpuHandle>(handle_);
}

template<typename T>
void Storage<T>::swap(Storage<T>& other) noexcept {
    handle_.swap(other.handle_);
    std::swap(size_, other.size_);
    std::swap(device_, other.device_);
}

template<typename T>
Storage<T>::Storage(Storage<T>::Handle handle, size_type count, DeviceInfo device) noexcept
    : handle_(std::move(handle)), size_(count), device_(device) {}

template<typename T>
void swap(Storage<T>& lhs, Storage<T>& rhs) noexcept {
    lhs.swap(rhs);
}

} // namespace neuralforge
