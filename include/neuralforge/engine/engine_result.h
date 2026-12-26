#pragma once

#include <expected>
#include <optional>

#include <neuralforge/core/tensor_layout.h>

namespace neuralforge {

enum class EngineErrorCode {
    invalid_engine,
    invalid_tensor,
    device_mismatch,
    element_count_mismatch,
    unsupported_layout,
    size_overflow,
    allocation_failure,
    layout_error,
    overlapping_write,
    shape_mismatch,
    empty_reduction,
    invalid_argument,
    io_error,
    invalid_format,
    unsupported_version,
    type_mismatch,
    unsupported_operator,
    unsupported_model,
    arithmetic_overflow,
    invalid_device,
    backend_unavailable,
    initialization_failure,
    transfer_failure,
    execution_failure
};

struct EngineError {
    EngineErrorCode code;
    std::optional<LayoutError> layout{};
};

template<typename T>
using EngineResult = std::expected<T, EngineError>;

} // namespace neuralforge
