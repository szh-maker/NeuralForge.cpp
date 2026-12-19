#pragma once

#include <cstddef>

namespace neuralforge {

enum class DeviceKind {
    cpu,
    gpu
};

struct DeviceInfo {
    DeviceKind kind;
    std::size_t ordinal;
    friend bool operator==(const DeviceInfo&, const DeviceInfo&) = default;
};

}   // namespace nerualforge