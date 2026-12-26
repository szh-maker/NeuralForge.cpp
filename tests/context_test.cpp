#include <neuralforge/core/context.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include <neuralforge/backend/cpu/cpu_allocation.h>
#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::DeviceContext;
using neuralforge::DeviceInfo;
using neuralforge::detail::CpuAllocation;
using neuralforge::detail::CpuContext;

struct MutableContext {
    DeviceInfo device() noexcept;
};

struct ThrowingContext {
    DeviceInfo device() const;
};

struct BorrowingContext {
    const DeviceInfo& device() const noexcept;
};

static_assert(DeviceContext<CpuContext>);
static_assert(!DeviceContext<CpuContext&>);
static_assert(!DeviceContext<MutableContext>);
static_assert(!DeviceContext<MutableContext&>);
static_assert(!DeviceContext<MutableContext&&>);
static_assert(!DeviceContext<ThrowingContext>);
static_assert(!DeviceContext<BorrowingContext>);
static_assert(!std::is_polymorphic_v<CpuContext>);
static_assert(!std::is_polymorphic_v<CpuAllocation<float>>);
static_assert(!std::is_copy_constructible_v<CpuContext> && !std::is_copy_assignable_v<CpuContext>);
static_assert(!std::is_move_constructible_v<CpuContext> && !std::is_move_assignable_v<CpuContext>);

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

} // namespace

int main() {
    const CpuContext context;
    check(context.device() == DeviceInfo{}, "CPU context reports the default device");

    const auto owner = CpuEngine::create();
    const auto other = CpuEngine::create();
    check(owner && other, "create independent CPU engines");
    const CpuEngine shared = *owner;
    static_assert(noexcept(shared.device()));
    check(shared.device() == context.device() && shared.device() == other->device(),
          "both CPU contexts report the same device");

    const auto scalar = owner->from_host<float>(neuralforge::Shape{}, std::array{42.f});
    check(scalar && scalar->device() == shared.device(), "tensor reports its engine's device");
    std::array<float, 1> value{};
    check(shared.read(*scalar, value) && value[0] == 42.f, "engine copy shares the owning context");
    const auto rejected = other->read(*scalar, value);
    check(!rejected && rejected.error().code == neuralforge::EngineErrorCode::device_mismatch,
          "matching devices do not grant access across contexts");

    std::puts("Context checks passed");
}
