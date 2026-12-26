#pragma once

#include <concepts>
#include <type_traits>

#include <neuralforge/core/device.h>

namespace neuralforge {

// 上下文提供设备信息。资源归属由具体后端按上下文身份判断。
template<typename Context>
concept DeviceContext = std::is_object_v<Context> && requires(const Context& context) {
    { context.device() } noexcept -> std::same_as<DeviceInfo>;
};

enum class ContextError {
    invalid_device,
    backend_unavailable,
    initialization_failure,
    allocation_failure
};

} // namespace neuralforge
