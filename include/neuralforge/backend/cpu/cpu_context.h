#pragma once

#include <neuralforge/core/device.h>

namespace neuralforge::detail {

// 上下文对象的地址标识资源归属，复制引擎时共享同一对象。
class CpuContext final {
public:
    CpuContext() noexcept = default;
    CpuContext(const CpuContext&) = delete;
    CpuContext& operator=(const CpuContext&) = delete;
    CpuContext(CpuContext&&) = delete;
    CpuContext& operator=(CpuContext&&) = delete;

    [[nodiscard]] constexpr DeviceInfo device() const noexcept;
};

constexpr DeviceInfo CpuContext::device() const noexcept {
    return {BackendKind::cpu, 0};
}

} // namespace neuralforge::detail
