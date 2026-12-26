#pragma once

#include <cstddef>

#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>

namespace neuralforge::detail {

template<typename Derived, typename T, DeviceContext Context>
class Allocation {
public:
    using value_type = T;
    using size_type = std::size_t;
    using context_type = Context;

    // 资源对象的地址固定，后端通过共享句柄管理其生命周期。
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

template<typename Derived, typename T, DeviceContext Context>
[[nodiscard]] DeviceInfo Allocation<Derived, T, Context>::device() const noexcept {
    return derived().device_impl();
}

template<typename Derived, typename T, DeviceContext Context>
[[nodiscard]] Allocation<Derived, T, Context>::size_type Allocation<Derived, T, Context>::size() const noexcept {
    return derived().size_impl();
}

template<typename Derived, typename T, DeviceContext Context>
[[nodiscard]] bool Allocation<Derived, T, Context>::belongs_to(const context_type& context) const noexcept {
    return derived().belongs_to_impl(context);
}

template<typename Derived, typename T, DeviceContext Context>
[[nodiscard]] const Derived& Allocation<Derived, T, Context>::derived() const noexcept {
    return static_cast<const Derived&>(*this);
}

enum class AllocationError {
    invalid_context,
    size_overflow,
    allocation_failure
};

} // namespace neuralforge::detail
