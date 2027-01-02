#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace neuralforge::detail {

enum class AdamWFormula { original, precomputed, memory };

// 仅用于基准。调用线程在 CPU 分块或 Metal 编码前选定一次公式，工作线程无需访问探针。
class AdamWFormulaProbe {
public:
    explicit AdamWFormulaProbe(AdamWFormula requested) noexcept;
    ~AdamWFormulaProbe();
    AdamWFormulaProbe(const AdamWFormulaProbe&) = delete;
    AdamWFormulaProbe& operator=(const AdamWFormulaProbe&) = delete;

    [[nodiscard]] static AdamWFormulaProbe* active() noexcept;
    template<typename Coefficients>
    [[nodiscard]] AdamWFormula select(Coefficients& coefficients, float sqrt_correction2, bool supported = true) noexcept;
    void select_fused() noexcept;
    [[nodiscard]] std::optional<AdamWFormula> selected() const noexcept;
    [[nodiscard]] bool fused() const noexcept;
    [[nodiscard]] bool valid() const noexcept;

private:
    inline static thread_local AdamWFormulaProbe* active_ = nullptr;
    AdamWFormulaProbe* previous_;
    AdamWFormula requested_;
    std::optional<AdamWFormula> selected_;
    bool fused_ = false;
    bool matched_ = true;
};

inline AdamWFormulaProbe::AdamWFormulaProbe(AdamWFormula requested) noexcept
    : previous_(std::exchange(active_, this)), requested_(requested) {}

inline AdamWFormulaProbe::~AdamWFormulaProbe() {
    active_ = previous_;
}

inline AdamWFormulaProbe* AdamWFormulaProbe::active() noexcept {
    return active_;
}

template<typename Coefficients>
AdamWFormula AdamWFormulaProbe::select(Coefficients& coefficients, float sqrt_correction2, bool supported) noexcept {
    auto formula = supported ? requested_ : AdamWFormula::original;
    if (formula == AdamWFormula::precomputed) {
        // 在 double 中计算，避免先乘后除时发生中间下溢。新系数都可表示为正规数后才替换副本。
        const double root = sqrt_correction2;
        const double alpha = coefficients.learning_rate * root / coefficients.correction1;
        const double epsilon = coefficients.epsilon * root;
        const auto representable = [](double x) {
            return x >= std::numeric_limits<float>::min() && x <= std::numeric_limits<float>::max();
        };
        if (representable(alpha) && representable(epsilon)) {
            coefficients.learning_rate = static_cast<float>(alpha);
            coefficients.epsilon = static_cast<float>(epsilon);
        } else {
            formula = AdamWFormula::original;
        }
    }
    matched_ = matched_ && formula == requested_ && !fused_;
    selected_ = formula;
    return formula;
}

inline void AdamWFormulaProbe::select_fused() noexcept {
    // 融合入口只执行原公式。同一轮测量中不能混入逐张量更新。
    matched_ = matched_ && requested_ == AdamWFormula::original && (!selected_ || fused_);
    selected_ = AdamWFormula::original;
    fused_ = true;
}

inline std::optional<AdamWFormula> AdamWFormulaProbe::selected() const noexcept {
    return selected_;
}

inline bool AdamWFormulaProbe::fused() const noexcept {
    return fused_;
}

inline bool AdamWFormulaProbe::valid() const noexcept {
    return matched_ && selected_.has_value();
}

// 四读三写，每步轮换三份状态。保留一次加法，让参数和梯度都影响后续结果。
inline void adamw_memory_span(std::span<float> value, std::span<const float> gradient, std::span<float> first, std::span<float> second) noexcept {
    for (std::size_t i = 0; i < value.size(); ++i) {
        const float next = value[i] + gradient[i];
        value[i] = first[i];
        first[i] = second[i];
        second[i] = next;
    }
}

} // namespace neuralforge::detail
