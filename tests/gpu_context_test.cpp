#include <neuralforge/backend/gpu/gpu_context.h>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <type_traits>

#include <neuralforge/backend/gpu/gpu_allocation.h>
#include <neuralforge/core/allocation.h>
#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>

namespace {

using neuralforge::BackendKind;
using neuralforge::ContextError;
using neuralforge::DeviceInfo;
using neuralforge::detail::AllocationError;
using neuralforge::detail::GpuAllocation;
using neuralforge::detail::GpuContext;

template<typename T>
concept CanAllocate = requires(std::shared_ptr<GpuContext> context) {
    GpuAllocation<T>::create(context, 1);
};

template<typename Allocation>
concept HasSpan = requires(Allocation& allocation) {
    allocation.span();
};

static_assert(neuralforge::DeviceContext<GpuContext>);
static_assert(!std::is_polymorphic_v<GpuContext>);
static_assert(!std::is_copy_constructible_v<GpuContext> && !std::is_copy_assignable_v<GpuContext>);
static_assert(!std::is_move_constructible_v<GpuContext> && !std::is_move_assignable_v<GpuContext>);
static_assert(!std::is_copy_constructible_v<GpuAllocation<float>> && !std::is_move_constructible_v<GpuAllocation<float>>);
static_assert(!HasSpan<GpuAllocation<float>> && !HasSpan<const GpuAllocation<float>>);
static_assert(CanAllocate<float> && CanAllocate<int> && CanAllocate<neuralforge::f16>);
static_assert(!CanAllocate<bool> && !CanAllocate<float*> && !CanAllocate<DeviceInfo>);
static_assert(!CanAllocate<const float> && !CanAllocate<volatile float>);

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void check_rejected(DeviceInfo device, ContextError error, const char* message) {
    const auto result = GpuContext::create(device);
    check(!result && result.error() == error, message);
}

} // namespace

int main() {
    check_rejected({}, ContextError::invalid_device, "a CPU device cannot create a GPU context");
    check_rejected({static_cast<BackendKind>(-1), 0}, ContextError::invalid_device, "reject an unknown backend");
    check_rejected({BackendKind::cuda, 0}, ContextError::backend_unavailable, "CUDA is unavailable");
    check_rejected({BackendKind::metal, 1}, ContextError::invalid_device, "only the default Metal device is supported");
#ifndef NEURALFORGE_WITH_METAL
    check_rejected({BackendKind::metal, 0}, ContextError::backend_unavailable, "Metal is disabled");
#endif

    using Allocation = GpuAllocation<float>;
    constexpr Allocation::size_type counts[]{0, 1, std::numeric_limits<Allocation::size_type>::max()};
    for (const auto count : counts) {
        const auto result = Allocation::create({}, count);
        check(!result && result.error() == AllocationError::invalid_context,
              "reject a missing context before checking the element count");
    }
    std::puts("GPU context checks passed");
}
