#pragma once

#include <cstddef>
#include <optional>
#include <utility>

#include "adamw_plan.h"

namespace neuralforge::detail::metal {

// 仅在基准构建中覆盖选择，并核对同一轮测量使用的实际入口。
class AdamWProbe {
public:
    // 0 沿用所选路径的默认宽度。显式宽度超过上限时拒绝派发。
    explicit AdamWProbe(AdamWKernel requested, std::size_t threadgroup = 0) noexcept;
    ~AdamWProbe();
    AdamWProbe(const AdamWProbe&) = delete;
    AdamWProbe& operator=(const AdamWProbe&) = delete;

    [[nodiscard]] static AdamWProbe* active() noexcept;
    [[nodiscard]] AdamWKernel requested() const noexcept;
    [[nodiscard]] std::size_t dispatched(AdamWKernel kernel, std::size_t automatic_width, std::size_t limit) noexcept;
    void prepared_fusion() noexcept;
    [[nodiscard]] bool fused() const noexcept;
    [[nodiscard]] std::optional<AdamWKernel> selected() const noexcept;
    [[nodiscard]] std::size_t threadgroup() const noexcept;
    [[nodiscard]] std::size_t max_threadgroup() const noexcept;
    [[nodiscard]] bool valid() const noexcept;

private:
    inline static thread_local AdamWProbe* active_ = nullptr;
    AdamWProbe* previous_;
    AdamWKernel requested_;
    std::size_t requested_width_;
    std::optional<AdamWKernel> selected_;
    std::size_t width_ = 0;
    std::size_t limit_ = 0;
    bool fused_ = false;
    bool valid_ = true;
};

inline AdamWProbe::AdamWProbe(AdamWKernel requested, std::size_t threadgroup) noexcept
    : previous_(std::exchange(active_, this)), requested_(requested), requested_width_(threadgroup) {}

inline AdamWProbe::~AdamWProbe() {
    active_ = previous_;
}

inline AdamWProbe* AdamWProbe::active() noexcept {
    return active_;
}

inline AdamWKernel AdamWProbe::requested() const noexcept {
    return requested_;
}

inline std::size_t AdamWProbe::dispatched(AdamWKernel kernel, std::size_t automatic_width, std::size_t limit) noexcept {
    const auto width = requested_width_ == 0 ? automatic_width : requested_width_;
    limit_ = limit;
    if (!valid_ || kernel == AdamWKernel::automatic || width == 0 || width > limit ||
        (selected_ && (*selected_ != kernel || width_ != width))) {
        valid_ = false;
        return 0;
    }
    selected_ = kernel;
    width_ = width;
    return width_;
}

inline void AdamWProbe::prepared_fusion() noexcept {
    fused_ = true;
}

inline bool AdamWProbe::fused() const noexcept {
    return fused_;
}

inline std::optional<AdamWKernel> AdamWProbe::selected() const noexcept {
    return selected_;
}

inline std::size_t AdamWProbe::threadgroup() const noexcept {
    return width_;
}

inline std::size_t AdamWProbe::max_threadgroup() const noexcept {
    return limit_;
}

inline bool AdamWProbe::valid() const noexcept {
    return valid_ && selected_.has_value();
}

} // namespace neuralforge::detail::metal
