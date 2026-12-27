#pragma once

#include <chrono>
#include <cmath>
#include <cstddef>
#include <optional>
#include <ratio>
#include <span>
#include <utility>

#include "command_schedule.h"
#include "matmul_plan.h"

namespace neuralforge::detail::metal {

// 与 GpuEngine 的 metal:0 一致，检查默认设备，无需预先编译管线。
[[nodiscard]] bool supports_simdgroup_matmul() noexcept;

// 同一组正式样本的宿主累计耗时。GPU 时间和提交、等待区间可能重叠，另行统计。
struct MatmulProfile {
    using Duration = std::chrono::duration<double, std::micro>;

    Duration allocate{};
    Duration plan{};
    Duration encode{};
    Duration commit{};
    Duration wait{};
    std::size_t new_buffers = 0;
    std::size_t reused_buffers = 0;
};

// 仅基准程序设置。一个样本可以提交多个命令缓冲区，最后一次回收后才推进采样。
class MatmulProbe {
public:
    MatmulProbe(
        std::optional<MatmulKernel> requested, std::size_t warmup, std::size_t operations, std::span<double> samples,
        MatmulEpilogue epilogue = MatmulEpilogue::none, MatmulProfile* profile = nullptr,
        CommandSchedule schedule = {}, bool reuse_buffers = true
    ) noexcept;
    ~MatmulProbe();
    MatmulProbe(const MatmulProbe&) = delete;
    MatmulProbe& operator=(const MatmulProbe&) = delete;

    [[nodiscard]] static MatmulProbe* active() noexcept;
    [[nodiscard]] static MatmulProfile* profile() noexcept;
    [[nodiscard]] std::optional<MatmulKernel> requested() const noexcept;
    [[nodiscard]] std::optional<MatmulKernel> selected() const noexcept;
    [[nodiscard]] CommandSchedule schedule() const noexcept;
    [[nodiscard]] bool reuse_buffers() const noexcept;
    [[nodiscard]] bool first_sample() const noexcept;
    [[nodiscard]] std::size_t commits_per_sample() const noexcept;
    [[nodiscard]] std::size_t waits_per_sample() const noexcept;
    void dispatched(MatmulKernel kernel, MatmulEpilogue epilogue = MatmulEpilogue::none) noexcept;
    void submitted() noexcept;
    void completed(double start, double end, bool waited = true) noexcept;
    [[nodiscard]] bool complete() const noexcept;

private:
    inline static thread_local MatmulProbe* active_ = nullptr;
    MatmulProbe* previous_;
    std::optional<MatmulKernel> requested_;
    std::optional<MatmulKernel> selected_;
    MatmulEpilogue epilogue_;
    std::size_t warmup_;
    std::size_t operations_;
    std::span<double> remaining_;
    MatmulProfile* profile_;
    CommandSchedule schedule_;
    bool reuse_buffers_;
    bool first_sample_ = true;
    std::size_t dispatches_ = 0;
    std::size_t submitted_ops_ = 0;
    std::size_t commits_ = 0;
    std::size_t completions_ = 0;
    std::size_t waits_ = 0;
    double gpu_ms_ = 0;
    bool valid_ = true;
};

inline MatmulProbe::MatmulProbe(
    std::optional<MatmulKernel> requested, std::size_t warmup, std::size_t operations, std::span<double> samples,
    MatmulEpilogue epilogue, MatmulProfile* profile, CommandSchedule schedule, bool reuse_buffers
) noexcept
    : previous_(std::exchange(active_, this)), requested_(requested), epilogue_(epilogue),
      warmup_(warmup), operations_(operations), remaining_(samples), profile_(profile), schedule_(schedule),
      reuse_buffers_(reuse_buffers), valid_(operations != 0 && schedule.valid()) {}

inline MatmulProbe::~MatmulProbe() {
    active_ = previous_;
}

inline MatmulProbe* MatmulProbe::active() noexcept {
    return active_;
}

inline MatmulProfile* MatmulProbe::profile() noexcept {
    // 最后一次提交完成后探针仍在作用域内，结果读回和验证不参加计时。
    return active_ && active_->warmup_ == 0 && !active_->remaining_.empty() ? active_->profile_ : nullptr;
}

inline std::optional<MatmulKernel> MatmulProbe::requested() const noexcept {
    return requested_;
}

inline std::optional<MatmulKernel> MatmulProbe::selected() const noexcept {
    return selected_;
}

inline CommandSchedule MatmulProbe::schedule() const noexcept {
    return schedule_;
}

inline bool MatmulProbe::reuse_buffers() const noexcept {
    return reuse_buffers_;
}

inline bool MatmulProbe::first_sample() const noexcept {
    return first_sample_;
}

inline std::size_t MatmulProbe::commits_per_sample() const noexcept {
    return schedule_.command_count(operations_);
}

inline std::size_t MatmulProbe::waits_per_sample() const noexcept {
    return schedule_.wait_count(operations_);
}

inline void MatmulProbe::dispatched(MatmulKernel kernel, MatmulEpilogue epilogue) noexcept {
    if (epilogue != epilogue_ || (requested_ && *requested_ != kernel) || (selected_ && *selected_ != kernel)) {
        valid_ = false;
    }
    selected_ = kernel;
    ++dispatches_;
}

inline void MatmulProbe::submitted() noexcept {
    const auto limit = schedule_.mode == SubmissionMode::asynchronous ? schedule_.max_in_flight : 1;
    if (dispatches_ == 0 || dispatches_ != schedule_.command_size(operations_ - submitted_ops_)
        || commits_ - completions_ >= limit) {
        valid_ = false;
        return;
    }
    submitted_ops_ += std::exchange(dispatches_, 0);
    ++commits_;
}

inline void MatmulProbe::completed(double start, double end, bool waited) noexcept {
    // 窗口满时可以提前回收最早的提交，计时样本仍要等最后一条命令完成。
    const bool retiring = schedule_.mode == SubmissionMode::asynchronous && submitted_ops_ < operations_;
    if (completions_ >= commits_ || (retiring && (!waited || commits_ - completions_ != schedule_.max_in_flight))) {
        valid_ = false;
        return;
    }
    ++completions_;
    waits_ += waited;
    // 逐个相加，避免将相邻命令之间的空闲时间计入 GPU 执行时间。
    const double ms = (end - start) * 1000.0;
    gpu_ms_ = gpu_ms_ >= 0 && start > 0 && ms > 0 && std::isfinite(ms) ? gpu_ms_ + ms : -1.0;
    if (submitted_ops_ != operations_ || completions_ != commits_) {
        return;
    }
    if (commits_ != commits_per_sample() || waits_ != waits_per_sample()) {
        valid_ = false;
    }
    first_sample_ = false;
    if (warmup_ != 0) {
        --warmup_;
    } else if (remaining_.empty()) {
        valid_ = false;
    } else {
        remaining_.front() = std::isfinite(gpu_ms_) ? gpu_ms_ : -1.0;
        remaining_ = remaining_.subspan(1);
    }
    submitted_ops_ = 0;
    commits_ = 0;
    completions_ = 0;
    waits_ = 0;
    gpu_ms_ = 0;
}

inline bool MatmulProbe::complete() const noexcept {
    return valid_ && selected_.has_value() && dispatches_ == 0 && commits_ == 0 && warmup_ == 0 && remaining_.empty();
}

} // namespace neuralforge::detail::metal
