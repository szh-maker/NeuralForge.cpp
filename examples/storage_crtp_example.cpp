#include <neuralforge/engine/storage.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <type_traits>
#include <utility>

#include <neuralforge/backend/cpu/cpu_allocation.h>
#include <neuralforge/backend/cpu/cpu_context.h>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

} // namespace

// Backend-level example: a future engine performs this allocation/wrapping step.
// This exercises real CPU allocation; no GPU buffer or transfer is simulated.
int main() {
    using neuralforge::Storage;
    using neuralforge::StorageError;
    using neuralforge::detail::CpuAllocation;
    using neuralforge::detail::CpuContext;

    static_assert(!std::is_default_constructible_v<Storage<float>>);
    static_assert(std::is_nothrow_copy_constructible_v<Storage<float>>);
    static_assert(std::is_nothrow_move_constructible_v<Storage<float>>);

    auto context = std::make_shared<CpuContext>();
    auto other_context = std::make_shared<CpuContext>();
    auto allocation = CpuAllocation<float>::create(context, 6);
    check(allocation.has_value(), "CPU allocation succeeds");
    const std::weak_ptr<CpuAllocation<float>> resource_observer = *allocation;
    const std::weak_ptr<CpuContext> context_observer = context;

    // An alias of an empty shared_ptr can point at a live allocation without owning it.
    std::shared_ptr<CpuAllocation<float>> borrowed(std::shared_ptr<CpuAllocation<float>>{},
                                                   allocation->get());
    auto rejected = Storage<float>::from_allocation(std::move(borrowed));
    check(!rejected && rejected.error() == StorageError::invalid_allocation,
          "non-null handle without shared ownership is rejected");

    auto wrapped = Storage<float>::from_allocation(std::move(*allocation));
    check(wrapped.has_value(), "wrapping succeeds");
    check(!*allocation, "wrapping a moved handle transfers ownership");

    auto copied = *wrapped;
    auto moved = std::move(*wrapped);
    check(!wrapped->valid() && wrapped->size_bytes() == 0, "move clears the source");
    check(copied.valid() && moved.valid(), "copy and move retain the resource");
    check(moved.device() == context->device(), "device metadata is preserved");
    check(moved.size() == 6 && moved.size_bytes() == 6 * sizeof(float), "capacity is preserved");
    check(moved.belongs_to(*context) && !moved.belongs_to(*other_context),
          "typed context checks compare identity");

    // Self-assignment must preserve both the handle and its metadata.
    auto* self = &moved;
    moved = *self;
    moved = std::move(*self);
    check(moved.valid() && moved.size() == 6, "self-assignment preserves storage");

    context.reset();
    check(!context_observer.expired(), "storage retains the resource context");
    copied = *wrapped; // Assign the invalid state to release one shared owner.
    check(!resource_observer.expired(), "the other storage still owns the resource");
    moved = *wrapped;
    check(resource_observer.expired() && context_observer.expired(), "last owner releases resources");

    auto zero_allocation = CpuAllocation<float>::create(other_context, 0);
    check(zero_allocation.has_value(), "zero-sized allocation succeeds");
    auto zero = Storage<float>::from_allocation(std::move(*zero_allocation));
    check(zero.has_value() && zero->valid() && zero->size() == 0, "zero-sized storage is valid");
    check(zero->belongs_to(*other_context), "zero-sized storage retains its context");

    auto invalid = Storage<float>::from_allocation(std::shared_ptr<CpuAllocation<float>>{});
    check(!invalid && invalid.error() == StorageError::invalid_allocation, "null handle is rejected");

    std::puts("Storage CPU example passed: sharing, moves, typed contexts, empty storage and release.");
}
