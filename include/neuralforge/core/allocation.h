#pragma once

#include <cstddef>
#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <utility>

#include <neuralforge/core/device.h>

namespace neuralforge::detail {

template<typename Derived, typename T, typename Context>
class Allocation {
public:
    using value_type = T;
    using size_type = std::size_t;
    using context_type = Context;

    // allocation 对象禁止复制和移动，所有权通过外部share_ptr进行实现
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    Allocation(Allocation&&) = delete;
    Allocation& operator=(Allocation&&) = delete;

    [[nodiscard]] DeviceInfo device() const noexcept;
    [[nodiscard]] size_type size() const noexcept;
    [[nodiscard]] bool belongs_to(const context_type& context) const noexcept;
    
protected:
    Allocation() noexcept = default;
    ~Allocation() = default;

private:
    [[nodiscard]] const Derived& derived() const noexcept;
};

template<typename Derived, typename T, typename Context>
[[nodiscard]] DeviceInfo Allocation<Derived, T, Context>::device() const noexcept {
    return derived().device_impl();
}

template<typename Derived, typename T, typename Context>
[[nodiscard]] Allocation<Derived, T, Context>::size_type Allocation<Derived, T, Context>::size() const noexcept {
    return derived().size_impl();
}

template<typename Derived, typename T, typename Context>
[[nodiscard]] bool Allocation<Derived, T, Context>::belongs_to(const context_type& context) const noexcept {
    return derived().belongs_to_impl(context);
}

template<typename Derived, typename T, typename Context>
[[nodiscard]] const Derived& Allocation<Derived, T, Context>::derived() const noexcept {
    return static_cast<const Derived&>(*this);
}

class CpuContext final {
public:
    CpuContext() noexcept = default;
    CpuContext(const CpuContext&) = delete;
    CpuContext& operator=(const CpuContext&) = delete;
    CpuContext(CpuContext&&) = delete;
    CpuContext& operator=(CpuContext&&) = delete;
};

enum class AllocationError {
    invalid_context,
    size_overflow,
    allocation_failure
};

template<typename T>
class CpuAllocation final : public Allocation<CpuAllocation<T>, T, CpuContext> {
    using Base = Allocation<CpuAllocation<T>, T, CpuContext>;
public:
    using value_type = typename Base::value_type;
    using size_type = typename Base::size_type;
    using context_type = typename Base::context_type;
    using Result = std::expected<std::shared_ptr<CpuAllocation>, AllocationError>;

    [[nodiscard]] static Result create(std::shared_ptr<context_type> context, size_type count);

    [[nodiscard]] DeviceInfo device_impl() const noexcept;
    [[nodiscard]] size_type size_impl() const noexcept;
    [[nodiscard]] bool belongs_to_impl(const context_type& context) const noexcept;

    // Backend-only borrowed access. The allocation must outlive the span;
    // callers check context ownership before using it for engine operations.
    [[nodiscard]] std::span<value_type> span() & noexcept {
        return {data_.get(), size_};
    }

    [[nodiscard]] std::span<const value_type> span() const & noexcept {
        return {data_.get(), size_};
    }

    std::span<value_type> span() && = delete;
    std::span<const value_type> span() const && = delete;

private:
    CpuAllocation(std::shared_ptr<context_type> context, std::unique_ptr<value_type[]> data, size_type count) noexcept;

private:
    std::shared_ptr<context_type> context_;
    std::unique_ptr<value_type[]> data_;
    size_type size_{0};
};

template<typename T>
[[nodiscard]] DeviceInfo CpuAllocation<T>::device_impl() const noexcept {
    return {DeviceKind::cpu, 0};
}

template<typename T>
[[nodiscard]] CpuAllocation<T>::size_type CpuAllocation<T>::size_impl() const noexcept {
    return size_;
}

template<typename T>
[[nodiscard]] bool CpuAllocation<T>::belongs_to_impl(const context_type& context) const noexcept {
    return context_.get() == std::addressof(context);
}

template<typename T>
CpuAllocation<T>::Result CpuAllocation<T>::create(std::shared_ptr<context_type> context, size_type count) {
    if(!context) {
        return std::unexpected(AllocationError::invalid_context);
    }
    constexpr auto maximum = std::numeric_limits<size_type>::max();
    if(count > maximum / sizeof(value_type)) {
        return std::unexpected(AllocationError::size_overflow);
    }

    try {
        std::unique_ptr<value_type[]> data;
        if(count != 0) {
            data = std::make_unique<value_type[]>(count);
        }
        auto allocation = new CpuAllocation(std::move(context), std::move(data), count);
        return std::shared_ptr<CpuAllocation>(std::move(allocation));
    } catch(const std::bad_alloc&) {
        return std::unexpected(AllocationError::allocation_failure);
    }
}

template<typename T>
CpuAllocation<T>::CpuAllocation(std::shared_ptr<context_type> context, std::unique_ptr<value_type[]> data, size_type count) noexcept 
    : context_(std::move(context)), data_(std::move(data)), size_(count) {}

}
