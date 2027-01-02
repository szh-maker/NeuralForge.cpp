#pragma once

#include <array>
#include <cstddef>

namespace neuralforge::detail::metal {

enum class AdamWKernel { automatic, scalar, float4 };

struct AdamWPlan {
    AdamWKernel kernel;
    std::size_t threads;
};

// 偏移以 float 元素计。向量入口要求四个独立缓冲区，末尾不足四项由同一次派发处理。
// 在取得不同设备和尺寸的对照数据前，自动选择沿用标量路径。
[[nodiscard]] constexpr AdamWPlan adamw_plan(AdamWKernel requested, std::size_t count, std::size_t buffers, const std::array<std::size_t, 4>& offsets) noexcept {
    if (requested != AdamWKernel::float4 || buffers != 4 || count < 4) {
        return {AdamWKernel::scalar, count};
    }
    for (auto offset : offsets) {
        if (offset % 4 != 0) {
            return {AdamWKernel::scalar, count};
        }
    }
    return {AdamWKernel::float4, 1 + (count - 1) / 4};
}

} // namespace neuralforge::detail::metal
