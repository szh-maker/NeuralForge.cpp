#include <neuralforge/engine/tensor.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <memory>
#include <span>
#include <utility>
#include <variant>

#include <neuralforge/core/allocation.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>

namespace neuralforge {

// This example keeps the original LayoutError when a coordinate or layout is invalid.
enum class BindingError { invalid_tensor, device_mismatch };

template<typename V>
using BindingResult = std::expected<V, std::variant<BindingError, LayoutError>>;

// The caller owns the context for the lifetime of this example engine.
class CpuEngine {
public:
    explicit CpuEngine(detail::CpuContext& context) noexcept : context_(context) {}

    template<typename T>
    [[nodiscard]] BindingResult<Tensor<T>> make_tensor(
        Storage<T> storage, TensorLayout layout) const {
        if (auto ok = check_storage(storage); !ok) {
            return std::unexpected(ok.error());
        }
        if (auto ok = layout.validate_storage(storage.size()); !ok) {
            return std::unexpected(ok.error());
        }
        return Tensor<T>(std::move(storage), std::move(layout));
    }

    template<typename T>
    [[nodiscard]] BindingResult<Tensor<T>> broadcast_view(
        const Tensor<T>& input, const Shape& shape) const {
        if (auto ok = check_storage(input.storage_); !ok) {
            return std::unexpected(ok.error());
        }
        auto layout = input.layout().broadcast_to(shape);
        if (!layout) {
            return std::unexpected(layout.error());
        }
        return make_tensor(input.storage_, std::move(*layout));
    }

    template<typename T>
    [[nodiscard]] BindingResult<T> read_at(
        const Tensor<T>& input, std::initializer_list<std::size_t> indices) const {
        if (auto ok = check_storage(input.storage_); !ok) {
            return std::unexpected(ok.error());
        }
        auto offset = input.layout().offset_of(std::span<const std::size_t>{indices});
        if (!offset) {
            return std::unexpected(offset.error());
        }
        const auto& handle = std::get<typename Storage<T>::CpuHandle>(input.storage_.handle_);
        return std::as_const(*handle).span()[*offset];
    }

private:
    template<typename T>
    [[nodiscard]] BindingResult<void> check_storage(const Storage<T>& storage) const {
        if (!storage.valid()) {
            return std::unexpected(BindingError::invalid_tensor);
        }
        if (!storage.belongs_to(context_)) {
            return std::unexpected(BindingError::device_mismatch);
        }
        return {};
    }

    const detail::CpuContext& context_;
};

} // namespace neuralforge

namespace {

void check(bool ok, const char* operation) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", operation);
        std::exit(EXIT_FAILURE);
    }
}

template<class T, class Error>
T require(std::expected<T, Error> result, const char* operation) {
    check(result.has_value(), operation);
    return std::move(*result);
}

} // namespace

int main() {
    using neuralforge::BindingError;
    using neuralforge::CpuEngine;
    using neuralforge::LayoutError;
    using neuralforge::Shape;
    using neuralforge::Storage;
    using neuralforge::TensorLayout;
    using neuralforge::detail::CpuAllocation;
    using neuralforge::detail::CpuContext;

    auto context = std::make_shared<CpuContext>();
    CpuEngine cpu(*context);
    auto allocation = require(CpuAllocation<float>::create(context, 2), "allocate two floats");
    allocation->span()[0] = 10;
    allocation->span()[1] = 20;
    auto storage = require(Storage<float>::from_allocation(allocation), "wrap allocation");

    const auto column = require(Shape::create({2, 1}), "column shape");
    auto layout = require(TensorLayout::contiguous(column), "column layout");
    auto tensor = require(cpu.make_tensor(storage, std::move(layout)), "bind column to storage");
    const auto target = require(Shape::create({2, 3}), "broadcast shape");
    auto view = require(cpu.broadcast_view(tensor, target), "broadcast column");
    check(view.device() == storage.device(), "view preserves the storage device");
    auto copy = view;
    auto moved = std::move(copy);
    check(!copy.valid() && moved.valid(), "move transfers the tensor");
    check(tensor.layout().shape() == column && moved.layout().shape() == target, "independent layouts");

    allocation->span()[1] = 42;
    allocation.reset();
    check(require(cpu.read_at(tensor, {1, 0}), "read original column") == 42, "shared update");

    const auto dims = moved.layout().shape().dimensions();
    std::printf("capacity=%zu, logical elements=%zu\n", storage.size(), moved.layout().shape().numel());
    for (Shape::size_type row = 0; row < dims[0]; ++row) {
        for (Shape::size_type col = 0; col < dims[1]; ++col) {
            const auto value = require(cpu.read_at(moved, {row, col}), "read broadcast view");
            check(value == (row == 0 ? 10.0f : 42.0f), "broadcast observes shared data");
            std::printf("%s%g", col == 0 ? "" : " ", static_cast<double>(value));
        }
        std::puts("");
    }

    // With offset 1, the same two-element column would address elements 1 and 2.
    auto shifted = require(TensorLayout::contiguous(column, 1), "column with offset");
    auto status = cpu.make_tensor(storage, std::move(shifted));
    check(!status && std::get<LayoutError>(status.error()) == LayoutError::storage_too_small,
          "reject offset past end");
    std::puts("shifted column: storage_too_small");

    CpuContext other_context;
    auto foreign = CpuEngine(other_context).read_at(view, {0, 0});
    check(!foreign && std::get<BindingError>(foreign.error()) == BindingError::device_mismatch,
          "reject a different CPU context");
    auto invalid = cpu.broadcast_view(copy, target);
    check(!invalid && std::get<BindingError>(invalid.error()) == BindingError::invalid_tensor,
          "reject a moved-from tensor");
    copy = tensor;
    check(copy.valid() && copy.layout().shape() == column, "reassign a moved-from tensor");

    auto empty_shape = require(Shape::create({0}), "empty shape");
    auto empty_layout = require(TensorLayout::contiguous(empty_shape), "empty layout");
    auto empty_allocation = require(CpuAllocation<float>::create(context, 0), "empty allocation");
    auto empty_storage = require(Storage<float>::from_allocation(std::move(empty_allocation)), "empty storage");
    auto empty = cpu.make_tensor(std::move(empty_storage), empty_layout);
    check(empty && empty->valid() && empty->layout().shape().numel() == 0, "valid empty tensor");
    auto no_storage = cpu.make_tensor(empty_storage, std::move(empty_layout));
    check(!no_storage && std::get<BindingError>(no_storage.error()) == BindingError::invalid_tensor,
          "empty layout still requires valid storage");
}
