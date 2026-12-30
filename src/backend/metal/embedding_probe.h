#pragma once

#include <cmath>
#include <cstddef>
#include <span>
#include <utility>

namespace neuralforge::detail::metal {

// 每组可能逐次提交，也可能合并为一条命令。按整组累计 GPU 执行和宿主等待，两段时间可能重叠。
class EmbeddingProbe {
public:
    EmbeddingProbe(std::size_t warmup, std::size_t operations, std::span<double> gpu_ms, std::span<double> wait_ms) noexcept;
    ~EmbeddingProbe();
    EmbeddingProbe(const EmbeddingProbe&) = delete;
    EmbeddingProbe& operator=(const EmbeddingProbe&) = delete;

    [[nodiscard]] static EmbeddingProbe* active() noexcept;
    [[nodiscard]] bool measuring() const noexcept;
    void dispatched() noexcept;
    void submitted() noexcept;
    void completed(double start, double end, bool waited, double wait_ms) noexcept;
    [[nodiscard]] bool complete() const noexcept;
    [[nodiscard]] std::size_t commits_per_sample() const noexcept;
    [[nodiscard]] std::size_t waits_per_sample() const noexcept;

private:
    inline static thread_local EmbeddingProbe* active_ = nullptr;
    EmbeddingProbe* previous_;
    std::size_t warmup_;
    std::size_t operations_;
    std::span<double> gpu_samples_;
    std::span<double> wait_samples_;
    std::size_t dispatches_ = 0;
    std::size_t submitted_ops_ = 0;
    std::size_t pending_ = 0;
    std::size_t commits_ = 0;
    std::size_t waits_ = 0;
    std::size_t commits_per_sample_ = 0;
    std::size_t waits_per_sample_ = 0;
    double gpu_ms_ = 0.;
    double wait_ms_ = 0.;
    bool valid_;
};

inline EmbeddingProbe::EmbeddingProbe(std::size_t warmup, std::size_t operations, std::span<double> gpu_ms, std::span<double> wait_ms) noexcept
    : previous_(std::exchange(active_, this)), warmup_(warmup), operations_(operations), gpu_samples_(gpu_ms), wait_samples_(wait_ms),
      valid_(operations != 0 && !gpu_ms.empty() && gpu_ms.size() == wait_ms.size()) {}

inline EmbeddingProbe::~EmbeddingProbe() {
    active_ = previous_;
}

inline EmbeddingProbe* EmbeddingProbe::active() noexcept {
    return active_;
}

inline bool EmbeddingProbe::measuring() const noexcept {
    return valid_ && warmup_ == 0 && !gpu_samples_.empty();
}

inline void EmbeddingProbe::dispatched() noexcept {
    if (dispatches_ == operations_ || gpu_samples_.empty()) {
        valid_ = false;
        return;
    }
    ++dispatches_;
}

inline void EmbeddingProbe::submitted() noexcept {
    if (dispatches_ == submitted_ops_) {
        valid_ = false;
        return;
    }
    submitted_ops_ = dispatches_;
    ++commits_;
    ++pending_;
}

inline void EmbeddingProbe::completed(double start, double end, bool waited, double wait_ms) noexcept {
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
    if (pending_ != 0 || submitted_ops_ != operations_) {
        return;
    }
    if (warmup_ != 0) {
        --warmup_;
    } else {
        if (commits_per_sample_ != 0 && (commits_ != commits_per_sample_ || waits_ != waits_per_sample_)) {
            valid_ = false;
            return;
        }
        commits_per_sample_ = commits_;
        waits_per_sample_ = waits_;
        gpu_samples_.front() = std::isfinite(gpu_ms_) ? gpu_ms_ : -1.;
        wait_samples_.front() = wait_ms_;
        gpu_samples_ = gpu_samples_.subspan(1);
        wait_samples_ = wait_samples_.subspan(1);
    }
    dispatches_ = submitted_ops_ = commits_ = waits_ = 0;
    gpu_ms_ = wait_ms_ = 0.;
}

inline bool EmbeddingProbe::complete() const noexcept {
    return valid_ && warmup_ == 0 && gpu_samples_.empty() && dispatches_ == 0;
}

inline std::size_t EmbeddingProbe::commits_per_sample() const noexcept {
    return commits_per_sample_;
}

inline std::size_t EmbeddingProbe::waits_per_sample() const noexcept {
    return waits_per_sample_;
}

} // namespace neuralforge::detail::metal
