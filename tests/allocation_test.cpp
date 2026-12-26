#include <neuralforge/backend/cpu/cpu_allocation.h>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/core/allocation.h>
#include <neuralforge/core/device.h>

namespace {

using neuralforge::BackendKind;
using neuralforge::DeviceInfo;
using neuralforge::detail::AllocationError;
using neuralforge::detail::CpuAllocation;
using neuralforge::detail::CpuContext;
using FloatAllocation = CpuAllocation<float>;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_invalid_context() {
    const FloatAllocation::size_type counts[]{
        0, 6, std::numeric_limits<FloatAllocation::size_type>::max()
    };
    for (const auto count : counts) {
        auto result = FloatAllocation::create({}, count);
        check(!result && result.error() == AllocationError::invalid_context,
              "missing context is reported before checking the element count");
    }

    CpuContext context;
    const std::shared_ptr<CpuContext> borrowed(std::shared_ptr<CpuContext>{}, &context);
    const auto result = FloatAllocation::create(borrowed, 1);
    check(!result && result.error() == AllocationError::invalid_context,
          "an alias without a shared owner cannot keep the context alive");
}

void test_creation_and_overflow() {
    auto context = std::make_shared<CpuContext>();
    auto other_context = std::make_shared<CpuContext>();
    check(context->device() == other_context->device(), "both contexts use the same device");
    const FloatAllocation::size_type counts[]{0, 6};
    for (const auto count : counts) {
        auto result = FloatAllocation::create(context, count);
        check(result.has_value() && static_cast<bool>(*result), "allocation creation succeeds");
        check((*result)->size() == count, "allocation preserves the element count");
        check((*result)->device() == DeviceInfo{BackendKind::cpu, 0}, "allocation uses the CPU device");
        check((*result)->device() == context->device(), "allocation reports its creating context's device");
        check((*result)->belongs_to(*context), "allocation belongs to its creating context");
        check(!(*result)->belongs_to(*other_context), "same device does not imply the same context");
    }

    constexpr auto maximum = std::numeric_limits<FloatAllocation::size_type>::max();
    constexpr auto overflowing_count = maximum / sizeof(FloatAllocation::value_type) + 1;
    auto overflow = FloatAllocation::create(context, overflowing_count);
    check(!overflow && overflow.error() == AllocationError::size_overflow,
          "byte count overflow is rejected before attempting allocation");
}

void test_shared_lifetime() {
    auto context = std::make_shared<CpuContext>();
    const std::weak_ptr<CpuContext> context_observer = context;
    auto result = FloatAllocation::create(context, 6);
    check(result.has_value(), "lifetime setup succeeds");
    const std::weak_ptr<FloatAllocation> allocation_observer = *result;
    auto shared = *result;

    context.reset();
    result->reset();
    check(!allocation_observer.expired(), "another owner keeps the allocation alive");
    check(!context_observer.expired(), "allocation keeps its context alive");
    check(shared->size() == 6, "shared allocation remains usable");

    shared.reset();
    check(allocation_observer.expired(), "last owner releases the allocation");
    check(context_observer.expired(), "releasing the allocation releases its context");
}

void test_backend_borrow() {
    static_assert(std::is_same_v<decltype(std::declval<FloatAllocation&>().span()), std::span<float>>);
    static_assert(std::is_same_v<decltype(std::declval<const FloatAllocation&>().span()), std::span<const float>>);
    auto context = std::make_shared<CpuContext>();
    auto result = FloatAllocation::create(context, 2);
    check(result.has_value(), "borrow setup succeeds");
    auto values = (*result)->span();
    check(values.size() == 2 && values[0] == 0 && values[1] == 0, "allocation value-initializes elements");
    values[1] = 42;
    const auto& allocation = **result;
    check(allocation.span()[1] == 42, "const backend borrow observes existing resource");
    auto empty = FloatAllocation::create(context, 0);
    check(empty.has_value() && (*empty)->span().empty(), "empty resource has an empty borrow");
}

} // namespace

int main() {
    test_invalid_context();
    test_creation_and_overflow();
    test_shared_lifetime();
    test_backend_borrow();
    std::puts("Allocation checks passed");
}
