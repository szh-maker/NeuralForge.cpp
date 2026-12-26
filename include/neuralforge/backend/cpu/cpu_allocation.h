#pragma once

#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <utility>

#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/core/allocation.h>
#include <neuralforge/core/device.h>

namespace neuralforge::detail {

template<typename T>
class CpuAllocation final : public Allocation<CpuAllocation<T>, T, CpuContext> {
    using Base = Allocation<CpuAllocation<T>, T, CpuContext>;

public:
    using value_type = typename Base::value_type;
    using size_type = typename Base::size_type;
    using context_type = typename Base::context_type;
    using Result = std::expected<std::shared_ptr<CpuAllocation>, AllocationError>;

    // context 必须持有上下文的共享所有权，零元素也会保留该上下文。
    [[nodiscard]] static Result create(std::shared_ptr<context_type> context, size_type count);

    // 仅供后端在发布前完整写入的路径使用。
    [[nodiscard]] static Result create_for_overwrite(std::shared_ptr<context_type> context, size_type count);

    [[nodiscard]] DeviceInfo device_impl() const noexcept;
    [[nodiscard]] size_type size_impl() const noexcept;
    [[nodiscard]] bool belongs_to_impl(const context_type& context) const noexcept;

    // 仅供后端在确认上下文归属后借用，视图的生命周期不能超过分配对象。
    [[nodiscard]] std::span<value_type> span() & noexcept;
    [[nodiscard]] std::span<const value_type> span() const & noexcept;
    std::span<value_type> span() && = delete;
    std::span<const value_type> span() const && = delete;

private:
    template<bool Initialize>
    [[nodiscard]] static Result allocate(std::shared_ptr<context_type> context, size_type count);

    CpuAllocation(std::shared_ptr<context_type> context, std::unique_ptr<value_type[]> data, size_type count) noexcept;

    std::shared_ptr<context_type> context_;
    std::unique_ptr<value_type[]> data_;
    size_type size_{0};
};

template<typename T>
[[nodiscard]] DeviceInfo CpuAllocation<T>::device_impl() const noexcept {
    return context_->device();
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
auto CpuAllocation<T>::span() & noexcept -> std::span<value_type> {
    return {data_.get(), size_};
}

template<typename T>
auto CpuAllocation<T>::span() const & noexcept -> std::span<const value_type> {
    return {data_.get(), size_};
}

template<typename T>
CpuAllocation<T>::Result CpuAllocation<T>::create(std::shared_ptr<context_type> context, size_type count) {
    return allocate<true>(std::move(context), count);
}

template<typename T>
CpuAllocation<T>::Result CpuAllocation<T>::create_for_overwrite(std::shared_ptr<context_type> context, size_type count) {
    return allocate<false>(std::move(context), count);
}

template<typename T>
template<bool Initialize>
CpuAllocation<T>::Result CpuAllocation<T>::allocate(std::shared_ptr<context_type> context, size_type count) {
    if (!context || context.use_count() == 0) {
        return std::unexpected(AllocationError::invalid_context);
    }
    constexpr auto maximum = std::numeric_limits<size_type>::max();
    if (count > maximum / sizeof(value_type)) {
        return std::unexpected(AllocationError::size_overflow);
    }

    try {
        std::unique_ptr<value_type[]> data;
        if (count != 0) {
            if constexpr (Initialize) {
                data = std::make_unique<value_type[]>(count);
            } else {
                data = std::make_unique_for_overwrite<value_type[]>(count);
            }
        }
        return std::shared_ptr<CpuAllocation>(new CpuAllocation(std::move(context), std::move(data), count));
    } catch (const std::bad_alloc&) {
        return std::unexpected(AllocationError::allocation_failure);
    }
}

template<typename T>
CpuAllocation<T>::CpuAllocation(std::shared_ptr<context_type> context, std::unique_ptr<value_type[]> data, size_type count) noexcept
    : context_(std::move(context)), data_(std::move(data)), size_(count) {}

} // namespace neuralforge::detail
