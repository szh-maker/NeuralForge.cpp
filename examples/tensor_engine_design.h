#pragma once

// Executable CPU prototype; not part of the public library API.
#include "storage_crtp_design.h"

#include <cassert>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

#include <neuralforge/backend/cpu/cpu_allocation.h>
#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/core/allocation.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>

namespace neuralforge::design {

enum class EngineErrorCode {
    invalid_engine,
    invalid_tensor,
    device_mismatch,
    element_count_mismatch,
    size_overflow,
    allocation_failure,
    layout_error,
    unsupported_layout,
    overlapping_write
};

struct EngineError {
    EngineErrorCode code;
    std::optional<LayoutError> layout{};
};

template<class T>
using EngineResult = std::expected<T, EngineError>;

// Host storage operations only; accepting integers does not imply training support.
template<class T>
concept CpuValue = std::same_as<T, std::remove_cv_t<T>> &&
    (std::is_arithmetic_v<T> || std::same_as<T, f16>);

template<class T>
class Tensor {
public:
    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) noexcept = default;

    // The argument is copied before either member is replaced.
    Tensor& operator=(Tensor other) noexcept {
        swap(other);
        return *this;
    }

    [[nodiscard]] bool valid() const noexcept { return storage_.valid(); }

    [[nodiscard]] DeviceInfo device() const noexcept { return storage_.device(); }

    // Requires valid(); borrowed metadata lives as long as this unchanged Tensor.
    [[nodiscard]] const TensorLayout& layout() const & noexcept {
        assert(valid());
        return layout_;
    }
    const TensorLayout& layout() const && = delete;

    void swap(Tensor& other) noexcept {
        storage_.swap(other.storage_);
        layout_.swap(other.layout_);
    }

    friend void swap(Tensor& left, Tensor& right) noexcept { left.swap(right); }

private:
    friend class CpuEngine;

    Tensor(Storage<T> storage, TensorLayout layout) noexcept
        : storage_(std::move(storage)), layout_(std::move(layout)) {}

    Storage<T> storage_;
    TensorLayout layout_;
};

class CpuEngine {
public:
    CpuEngine(const CpuEngine&) noexcept = default;
    CpuEngine(CpuEngine&&) noexcept = default;

    CpuEngine& operator=(CpuEngine other) noexcept {
        context_.swap(other.context_);
        return *this;
    }

    // A new engine owns a distinct context; copying an engine shares that context.
    [[nodiscard]] static EngineResult<CpuEngine> create() {
        try {
            return CpuEngine(std::make_shared<detail::CpuContext>());
        } catch (const std::bad_alloc&) {
            return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
        }
    }

    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(context_); }

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> zeros(const Shape& shape) const {
        if (!valid()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
        }
        if (shape.numel() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        auto layout = TensorLayout::contiguous(shape);
        if (!layout) {
            return std::unexpected(layout_error(layout.error()));
        }
        // CpuAllocation currently value-initializes every element, including f16.
        auto allocation = detail::CpuAllocation<T>::create(context_, shape.numel());
        if (!allocation) {
            switch (allocation.error()) {
            case detail::AllocationError::size_overflow:
                return std::unexpected(EngineError{EngineErrorCode::size_overflow});
            case detail::AllocationError::allocation_failure:
                return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
            case detail::AllocationError::invalid_context:
                return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
            }
            std::unreachable();
        }
        auto storage = Storage<T>::from_allocation(std::move(*allocation));
        if (!storage) {
            return std::unexpected(EngineError{storage.error() == StorageError::size_overflow
                ? EngineErrorCode::size_overflow : EngineErrorCode::invalid_tensor});
        }
        return make_tensor(std::move(*storage), std::move(*layout));
    }

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> from_host(const Shape& shape, std::span<const T> values) const {
        if (!valid()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
        }
        if (values.size() != shape.numel()) {
            return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
        }
        auto output = zeros<T>(shape);
        if (!output) {
            return std::unexpected(output.error());
        }
        auto status = write(*output, values);
        if (!status) {
            return std::unexpected(status.error());
        }
        return output;
    }

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> transpose_view(const Tensor<T>& input) const {
        return transform_view(input, [](const TensorLayout& layout) { return layout.transpose(); });
    }

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> reshape_view(const Tensor<T>& input, const Shape& shape) const {
        return transform_view(input, [&](const TensorLayout& layout) { return layout.reshape_view(shape); });
    }

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> slice_view(
        const Tensor<T>& input, std::size_t axis, std::size_t start,
        std::size_t count, std::ptrdiff_t step = 1) const {
        return transform_view(input, [&](const TensorLayout& layout) {
            return layout.slice(axis, start, count, step);
        });
    }

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> broadcast_view(const Tensor<T>& input, const Shape& shape) const {
        return transform_view(input, [&](const TensorLayout& layout) { return layout.broadcast_to(shape); });
    }

    // Logical row-major traversal supports offsets, negative and zero strides.
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> read(const Tensor<T>& input, std::span<T> destination) const {
        if (auto status = validate(input); !status) {
            return status;
        }
        if (destination.size() != input.layout_.shape().numel()) {
            return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
        }
        const auto values = cpu_allocation(input).span();
        for (std::size_t i = 0; i < destination.size(); ++i) {
            destination[i] = values[logical_offset(input.layout_, i)];
        }
        return {};
    }

    // Validate before mutation; keep the same allocation so aliases see writes.
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> write(Tensor<T>& output, std::span<const T> values) const {
        if (auto status = validate(output); !status) {
            return status;
        }
        const auto& layout = output.layout_;
        if (values.size() != layout.shape().numel()) {
            return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
        }
        if (!values.empty()) {
            const auto dimensions = layout.shape().dimensions();
            const auto strides = layout.strides();
            for (std::size_t axis = 0; axis < dimensions.size(); ++axis) {
                if (dimensions[axis] > 1 && strides[axis] == 0) {
                    return std::unexpected(EngineError{EngineErrorCode::overlapping_write});
                }
            }
        }
        if (!layout.is_contiguous()) {
            return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
        }
        auto destination = cpu_allocation(output).span();
        const auto offset = static_cast<std::size_t>(layout.offset());
        for (std::size_t i = 0; i < values.size(); ++i) {
            destination[offset + i] = values[i];
        }
        return {};
    }

    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> clone(const Tensor<T>& input) const {
        return copy_from(*this, input);
    }

    // This prototype implements CPU-to-CPU transfers between real contexts.
    // The source engine validates and reads its own resource; no GPU is simulated.
    template<CpuValue T>
    [[nodiscard]] EngineResult<Tensor<T>> copy_from(const CpuEngine& source_engine, const Tensor<T>& input) const {
        if (auto status = source_engine.validate(input); !status) {
            return std::unexpected(status.error());
        }
        auto output = zeros<T>(input.layout_.shape());
        if (!output) {
            return std::unexpected(output.error());
        }
        auto status = source_engine.read(input, cpu_allocation(*output).span());
        if (!status) {
            return std::unexpected(status.error());
        }
        return output;
    }

private:
    explicit CpuEngine(std::shared_ptr<detail::CpuContext> context) noexcept
        : context_(std::move(context)) {}

    [[nodiscard]] static EngineError layout_error(LayoutError error) noexcept {
        return {error == LayoutError::allocation_failure
            ? EngineErrorCode::allocation_failure : EngineErrorCode::layout_error, error};
    }

    template<class T>
    [[nodiscard]] EngineResult<void> validate(const Tensor<T>& tensor) const noexcept {
        if (!tensor.valid()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
        }
        if (!valid()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
        }
        if (!tensor.storage_.belongs_to(*context_)) {
            return std::unexpected(EngineError{EngineErrorCode::device_mismatch});
        }
        if (auto status = tensor.layout_.validate_storage(tensor.storage_.size()); !status) {
            return std::unexpected(layout_error(status.error()));
        }
        return {};
    }

    template<class T>
    [[nodiscard]] static EngineResult<Tensor<T>> make_tensor(Storage<T> storage, TensorLayout layout) {
        if (auto status = layout.validate_storage(storage.size()); !status) {
            return std::unexpected(layout_error(status.error()));
        }
        return Tensor<T>(std::move(storage), std::move(layout));
    }

    template<class T, class Transform>
    [[nodiscard]] EngineResult<Tensor<T>> transform_view(const Tensor<T>& input, Transform transform) const {
        if (auto status = validate(input); !status) {
            return std::unexpected(status.error());
        }
        auto layout = transform(input.layout_);
        if (!layout) {
            return std::unexpected(layout_error(layout.error()));
        }
        return make_tensor(input.storage_, std::move(*layout));
    }

    // Only called after validate(), or for an output just created by this engine.
    template<class T>
    [[nodiscard]] static detail::CpuAllocation<T>& cpu_allocation(Tensor<T>& tensor) noexcept {
        return *std::get<typename Storage<T>::CpuHandle>(tensor.storage_.handle_);
    }

    template<class T>
    [[nodiscard]] static const detail::CpuAllocation<T>& cpu_allocation(const Tensor<T>& tensor) noexcept {
        return *std::get<typename Storage<T>::CpuHandle>(tensor.storage_.handle_);
    }

    // Validated nonempty layout, flat < numel. Unsigned magnitudes also handle
    // PTRDIFF_MIN without negating it in its signed type.
    [[nodiscard]] static std::size_t logical_offset(const TensorLayout& layout, std::size_t flat) noexcept {
        auto position = static_cast<std::size_t>(layout.offset());
        const auto dimensions = layout.shape().dimensions();
        const auto strides = layout.strides();
        for (auto axis = dimensions.size(); axis > 0;) {
            --axis;
            const auto coordinate = flat % dimensions[axis];
            flat /= dimensions[axis];
            if (strides[axis] >= 0) {
                position += coordinate * static_cast<std::size_t>(strides[axis]);
            } else {
                position -= coordinate * (std::size_t{0} - static_cast<std::size_t>(strides[axis]));
            }
        }
        return position;
    }

    std::shared_ptr<detail::CpuContext> context_;
};

} // namespace neuralforge::design
