#pragma once

#include <cstddef>

namespace neuralforge {

enum class DeviceKind {
    cpu,
    gpu
};

enum class BackendKind {
    cpu,
    metal,
    cuda
};

// ordinal 是后端内的设备编号。描述符只标识设备，不保证后端可用或上下文相同。
struct DeviceInfo {
    BackendKind backend{BackendKind::cpu};
    std::size_t ordinal{0};

    [[nodiscard]] constexpr DeviceKind kind() const noexcept;
    friend bool operator==(const DeviceInfo&, const DeviceInfo&) = default;
};

constexpr DeviceKind DeviceInfo::kind() const noexcept {
    return backend == BackendKind::cpu ? DeviceKind::cpu : DeviceKind::gpu;
}

} // namespace neuralforge
