#include <neuralforge/backend/gpu/gpu_allocation.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <utility>

#include <neuralforge/backend/cpu/cpu_allocation.h>
#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/backend/gpu/gpu_context.h>
#include <neuralforge/core/allocation.h>
#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/engine/storage.h>

namespace {

using neuralforge::Storage;
using neuralforge::detail::AllocationError;
using neuralforge::detail::CpuAllocation;
using neuralforge::detail::CpuContext;
using neuralforge::detail::GpuAllocation;
using neuralforge::detail::GpuContext;

constexpr neuralforge::DeviceInfo metal{neuralforge::BackendKind::metal, 0};

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_limits(const std::shared_ptr<GpuContext>& context) {
    const std::shared_ptr<GpuContext> borrowed(std::shared_ptr<GpuContext>{}, context.get());
    const auto rejected = GpuAllocation<float>::create(borrowed, 1);
    check(!rejected && rejected.error() == AllocationError::invalid_context, "reject a non-owning context alias");

    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    const auto overflow = GpuAllocation<float>::create(context, maximum / sizeof(float) + 1);
    check(!overflow && overflow.error() == AllocationError::size_overflow, "detect byte count overflow");
    const auto oversized = GpuAllocation<unsigned char>::create(context, maximum);
    check(!oversized && oversized.error() == AllocationError::size_overflow, "respect the Metal buffer length limit");
}

void test_storage(const GpuContext& other, std::size_t count) {
    auto context = GpuContext::create(metal);
    check(context && *context && (*context)->device() == metal, "create an independent context on the same device");
    const auto cpu = std::make_shared<CpuContext>();
    const auto host = CpuAllocation<float>::create(cpu, 1);
    check(host.has_value(), "create CPU allocation");
    const auto host_storage = Storage<float>::from_allocation(*host);
    check(host_storage && !host_storage->belongs_to(**context), "a GPU context cannot own CPU storage");

    const std::weak_ptr<GpuContext> owner = *context;
    std::weak_ptr<GpuAllocation<float>> resource;
    {
        auto allocation = GpuAllocation<float>::create(*context, count);
        check(allocation && *allocation, "create Metal allocation");
        check((*allocation)->device() == metal && (*allocation)->size() == count, "retain allocation metadata");
        resource = *allocation;
        auto storage = Storage<float>::from_allocation(std::move(*allocation));
        check(storage && storage->valid() && storage->device() == metal, "wrap valid Metal storage");
        check(storage->size() == count && storage->size_bytes() == count * sizeof(float), "retain storage capacity");
        check(storage->belongs_to(**context) && !storage->belongs_to(other), "distinguish contexts on one device");
        check(!storage->belongs_to(*cpu), "a CPU context cannot own Metal storage");

        context->reset();
        check(!owner.expired() && !resource.expired(), "storage keeps the allocation and context alive");
    }
    check(resource.expired() && owner.expired(), "the final storage owner releases the allocation and context");
}

} // namespace

int main() {
    const auto context = GpuContext::create(metal);
    if (!context && context.error() == neuralforge::ContextError::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(context && *context && (*context)->device() == metal, "create default Metal context");
    test_limits(*context);
    test_storage(**context, 0);
    test_storage(**context, 6);
    std::puts("Metal allocation checks passed");
}
