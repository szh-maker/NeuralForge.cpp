#pragma once

// Storage prototype: not yet part of the public library API.
#include <cassert>
#include <concepts>
#include <expected>
#include <limits>
#include <memory>
#include <utility>
#include <variant>

#include <neuralforge/backend/cpu/cpu_allocation.h>
#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/core/device.h>

namespace neuralforge::detail {

class GpuContext;
template<class T>
class GpuAllocation;

} // namespace neuralforge::detail

namespace neuralforge::design {

class CpuEngine;

enum class StorageError {
    invalid_allocation,
    size_overflow
};

template<class T>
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

    Storage(Storage&& other) noexcept : Storage() {
        swap(other);
    }

    Storage& operator=(Storage other) noexcept {
        swap(other);
        return *this;
    }

    // The shared owner must keep the pointed-to allocation alive.
    template<class A>
        requires (std::same_as<A, CpuAllocation> || std::same_as<A, GpuAllocation>)
    [[nodiscard]] static Result from_allocation(std::shared_ptr<A> allocation) noexcept {
        static_assert(std::same_as<typename A::value_type, value_type>);
        static_assert(std::same_as<typename A::size_type, size_type>);

        if (!allocation || allocation.use_count() == 0) {
            return std::unexpected(StorageError::invalid_allocation);
        }
        const auto count = allocation->size();
        constexpr auto maximum = std::numeric_limits<size_type>::max();
        if (count > maximum / sizeof(value_type)) {
            return std::unexpected(StorageError::size_overflow);
        }

        // Capture immutable metadata before transferring the shared pointer.
        const auto device = allocation->device();
        return Storage(Handle{std::move(allocation)}, count, device);
    }

    [[nodiscard]] bool valid() const noexcept {
        return !std::holds_alternative<std::monostate>(handle_);
    }

    // Requires valid(); the device field of an invalid object has no meaning.
    [[nodiscard]] DeviceInfo device() const noexcept {
        assert(valid());
        return device_;
    }

    [[nodiscard]] size_type size() const noexcept {
        return size_;
    }

    [[nodiscard]] size_type size_bytes() const noexcept {
        return size_ * sizeof(value_type);
    }

    [[nodiscard]] bool belongs_to(const detail::CpuContext& context) const noexcept {
        const auto* owner = std::get_if<CpuHandle>(&handle_);
        return owner && *owner && (*owner)->belongs_to(context);
    }

    // Instantiated only when used, after the concrete GPU allocation is defined.
    [[nodiscard]] bool belongs_to(const detail::GpuContext& context) const noexcept {
        const auto* owner = std::get_if<GpuHandle>(&handle_);
        return owner && *owner && (*owner)->belongs_to(context);
    }

    void swap(Storage& other) noexcept {
        handle_.swap(other.handle_);
        std::swap(size_, other.size_);
        std::swap(device_, other.device_);
    }

private:
    friend class CpuEngine;

    Storage() noexcept = default;

    Storage(Handle handle, size_type count, DeviceInfo device) noexcept
        : handle_(std::move(handle)), size_(count), device_(device) {}

    Handle handle_;
    size_type size_{0};
    DeviceInfo device_{};
};

template<class T>
void swap(Storage<T>& lhs, Storage<T>& rhs) noexcept {
    lhs.swap(rhs);
}

} // namespace neuralforge::design
