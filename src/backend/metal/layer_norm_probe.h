#pragma once

#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>

namespace neuralforge::detail::metal {

enum class LayerNormKernel { threadgroup, simdgroup };
enum class LayerNormParamsKernel { column, tiled };
enum class LayerNormOperation { forward, backward, params };

// 一个样本合并为一条命令。完整反向的一次操作包含一次 dX 和一次参数梯度派发。
class LayerNormProbe {
public:
    LayerNormProbe(
        std::optional<LayerNormKernel> requested, std::size_t warmup, std::size_t operations, std::span<double> samples,
        LayerNormOperation operation = LayerNormOperation::forward, std::optional<LayerNormParamsKernel> requested_params = std::nullopt
    ) noexcept;
    ~LayerNormProbe();
    LayerNormProbe(const LayerNormProbe&) = delete;
    LayerNormProbe& operator=(const LayerNormProbe&) = delete;

    [[nodiscard]] static LayerNormProbe* active() noexcept;
    [[nodiscard]] std::optional<LayerNormKernel> requested() const noexcept;
    [[nodiscard]] std::optional<LayerNormKernel> selected() const noexcept;
    [[nodiscard]] std::optional<LayerNormParamsKernel> requested_params() const noexcept;
    [[nodiscard]] std::optional<LayerNormParamsKernel> selected_params() const noexcept;
    void dispatched(LayerNormKernel kernel) noexcept;
    void dispatched_params(LayerNormParamsKernel kernel) noexcept;
    void completed(double start, double end) noexcept;
    [[nodiscard]] bool complete() const noexcept;

private:
    inline static thread_local LayerNormProbe* active_ = nullptr;
    LayerNormProbe* previous_;
    std::optional<LayerNormKernel> requested_;
    std::optional<LayerNormKernel> selected_;
    std::optional<LayerNormParamsKernel> requested_params_;
    std::optional<LayerNormParamsKernel> selected_params_;
    LayerNormOperation operation_;
    std::size_t warmup_;
    std::size_t operations_;
    std::span<double> remaining_;
    std::size_t dispatches_ = 0;
    std::size_t params_dispatches_ = 0;
    bool valid_;
};

inline LayerNormProbe::LayerNormProbe(
    std::optional<LayerNormKernel> requested, std::size_t warmup, std::size_t operations, std::span<double> samples,
    LayerNormOperation operation, std::optional<LayerNormParamsKernel> requested_params
) noexcept
    : previous_(std::exchange(active_, this)), requested_(requested), requested_params_(requested_params), operation_(operation),
      warmup_(warmup), operations_(operations), remaining_(samples), valid_(operations > 0 && !samples.empty()) {}

inline LayerNormProbe::~LayerNormProbe() {
    active_ = previous_;
}

inline LayerNormProbe* LayerNormProbe::active() noexcept {
    return active_;
}

inline std::optional<LayerNormKernel> LayerNormProbe::requested() const noexcept {
    return requested_;
}

inline std::optional<LayerNormKernel> LayerNormProbe::selected() const noexcept {
    return selected_;
}

inline std::optional<LayerNormParamsKernel> LayerNormProbe::requested_params() const noexcept {
    return requested_params_;
}

inline std::optional<LayerNormParamsKernel> LayerNormProbe::selected_params() const noexcept {
    return selected_params_;
}

inline void LayerNormProbe::dispatched(LayerNormKernel kernel) noexcept {
    // 允许整组回退，由基准根据实际选择决定是否输出。
    if ((selected_ && *selected_ != kernel) || (requested_ == LayerNormKernel::threadgroup && kernel != *requested_) ||
        (operation_ == LayerNormOperation::backward && dispatches_ != params_dispatches_)) {
        valid_ = false;
    }
    selected_ = kernel;
    ++dispatches_;
}

inline void LayerNormProbe::dispatched_params(LayerNormParamsKernel kernel) noexcept {
    if ((selected_params_ && *selected_params_ != kernel) || (requested_params_ == LayerNormParamsKernel::column && kernel != *requested_params_) ||
        (operation_ == LayerNormOperation::backward && dispatches_ != params_dispatches_ + 1)) {
        valid_ = false;
    }
    selected_params_ = kernel;
    ++params_dispatches_;
}

inline void LayerNormProbe::completed(double start, double end) noexcept {
    const auto rows = std::exchange(dispatches_, 0);
    const auto params = std::exchange(params_dispatches_, 0);
    if (rows != (operation_ == LayerNormOperation::params ? 0 : operations_) ||
        params != (operation_ == LayerNormOperation::forward ? 0 : operations_)) {
        valid_ = false;
    }
    if (warmup_ != 0) {
        --warmup_;
    } else if (remaining_.empty()) {
        valid_ = false;
    } else {
        const double ms = (end - start) * 1000.;
        remaining_.front() = start > 0 && ms > 0 && std::isfinite(ms) ? ms : -1.;
        remaining_ = remaining_.subspan(1);
    }
}

inline bool LayerNormProbe::complete() const noexcept {
    return valid_ && dispatches_ == 0 && params_dispatches_ == 0 && warmup_ == 0 && remaining_.empty();
}

} // namespace neuralforge::detail::metal
