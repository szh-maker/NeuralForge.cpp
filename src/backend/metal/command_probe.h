#pragma once

#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>

namespace neuralforge::detail::metal {

// 按整组累计派发、GPU 执行和宿主等待。提供编码时间数组时才对每次派发计时。
class CommandProbe {
public:
    CommandProbe(
        std::size_t warmup, std::size_t dispatches, std::span<double> gpu_ms, std::span<double> wait_ms, std::span<double> encode_ms = {}
    ) noexcept;
    ~CommandProbe();
    CommandProbe(const CommandProbe&) = delete;
    CommandProbe& operator=(const CommandProbe&) = delete;

    [[nodiscard]] static CommandProbe* active() noexcept;
    [[nodiscard]] bool measuring() const noexcept;
    [[nodiscard]] bool measuring_encode() const noexcept;
    void dispatched(std::optional<double> encode_ms = std::nullopt) noexcept;
    void submitted() noexcept;
    void completed(double start, double end, bool waited, double wait_ms) noexcept;
    [[nodiscard]] bool complete() const noexcept;
    [[nodiscard]] std::size_t dispatches_per_sample() const noexcept;
    [[nodiscard]] std::size_t commits_per_sample() const noexcept;
    [[nodiscard]] std::size_t waits_per_sample() const noexcept;

private:
    inline static thread_local CommandProbe* active_ = nullptr;
    CommandProbe* previous_;
    std::size_t warmup_;
    std::size_t expected_dispatches_;
    std::span<double> gpu_samples_;
    std::span<double> wait_samples_;
    std::span<double> encode_samples_;
    std::size_t dispatches_ = 0;
    std::size_t submitted_dispatches_ = 0;
    std::size_t pending_ = 0;
    std::size_t commits_ = 0;
    std::size_t waits_ = 0;
    std::size_t dispatches_per_sample_ = 0;
    std::size_t commits_per_sample_ = 0;
    std::size_t waits_per_sample_ = 0;
    double gpu_ms_ = 0.;
    double wait_ms_ = 0.;
    double encode_ms_ = 0.;
    bool valid_;
};

inline CommandProbe::CommandProbe(
    std::size_t warmup, std::size_t dispatches, std::span<double> gpu_ms, std::span<double> wait_ms, std::span<double> encode_ms
) noexcept
    : previous_(std::exchange(active_, this)), warmup_(warmup), expected_dispatches_(dispatches),
      gpu_samples_(gpu_ms), wait_samples_(wait_ms), encode_samples_(encode_ms),
      valid_(dispatches != 0 && !gpu_ms.empty() && gpu_ms.size() == wait_ms.size() &&
             (encode_ms.empty() || encode_ms.size() == gpu_ms.size())) {}

inline CommandProbe::~CommandProbe() {
    active_ = previous_;
}

inline CommandProbe* CommandProbe::active() noexcept {
    return active_;
}

inline bool CommandProbe::measuring() const noexcept {
    return valid_ && warmup_ == 0 && !gpu_samples_.empty();
}

inline bool CommandProbe::measuring_encode() const noexcept {
    return !encode_samples_.empty() && measuring();
}

inline void CommandProbe::dispatched(std::optional<double> encode_ms) noexcept {
    if (dispatches_ == expected_dispatches_ || gpu_samples_.empty()) {
        valid_ = false;
        return;
    }
    if (measuring_encode()) {
        if (!encode_ms || *encode_ms < 0 || !std::isfinite(encode_ms_ + *encode_ms)) {
            valid_ = false;
            return;
        }
        encode_ms_ += *encode_ms;
    }
    ++dispatches_;
}

inline void CommandProbe::submitted() noexcept {
    if (dispatches_ == submitted_dispatches_) {
        valid_ = false;
        return;
    }
    submitted_dispatches_ = dispatches_;
    ++commits_;
    ++pending_;
}

inline void CommandProbe::completed(double start, double end, bool waited, double wait_ms) noexcept {
    if (!valid_ || pending_ == 0) {
        valid_ = false;
        return;
    }
    --pending_;
    if (measuring()) {
        // 任一命令缺少时间戳时整组 GPU 时间不可用，等待计时仍有效。
        const double ms = (end - start) * 1000.;
        gpu_ms_ = gpu_ms_ >= 0 && start > 0 && ms > 0 && std::isfinite(ms) ? gpu_ms_ + ms : -1.;
        if (waited) {
            ++waits_;
            wait_ms_ += wait_ms;
            if (wait_ms < 0 || !std::isfinite(wait_ms_)) {
                valid_ = false;
                return;
            }
        }
    }
    if (pending_ != 0 || submitted_dispatches_ != expected_dispatches_) {
        return;
    }
    if (warmup_ != 0) {
        --warmup_;
    } else {
        if (commits_per_sample_ != 0 && (commits_ != commits_per_sample_ || waits_ != waits_per_sample_)) {
            valid_ = false;
            return;
        }
        dispatches_per_sample_ = dispatches_;
        commits_per_sample_ = commits_;
        waits_per_sample_ = waits_;
        gpu_samples_.front() = std::isfinite(gpu_ms_) ? gpu_ms_ : -1.;
        wait_samples_.front() = wait_ms_;
        gpu_samples_ = gpu_samples_.subspan(1);
        wait_samples_ = wait_samples_.subspan(1);
        if (!encode_samples_.empty()) {
            encode_samples_.front() = encode_ms_;
            encode_samples_ = encode_samples_.subspan(1);
        }
    }
    dispatches_ = submitted_dispatches_ = commits_ = waits_ = 0;
    gpu_ms_ = wait_ms_ = encode_ms_ = 0.;
}

inline bool CommandProbe::complete() const noexcept {
    return valid_ && warmup_ == 0 && gpu_samples_.empty() && dispatches_ == 0;
}

inline std::size_t CommandProbe::dispatches_per_sample() const noexcept {
    return dispatches_per_sample_;
}

inline std::size_t CommandProbe::commits_per_sample() const noexcept {
    return commits_per_sample_;
}

inline std::size_t CommandProbe::waits_per_sample() const noexcept {
    return waits_per_sample_;
}

} // namespace neuralforge::detail::metal
