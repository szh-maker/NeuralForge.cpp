#pragma once

#include <cstddef>
#include <optional>
#include <utility>

#include "embedding_plan.h"

namespace neuralforge::detail::metal {

// 只在基准准备快照时指定内核。记录分组决策、构造索引和上传的总耗时。
class EmbeddingPreparationProbe {
public:
    explicit EmbeddingPreparationProbe(EmbeddingKernel requested) noexcept;
    ~EmbeddingPreparationProbe();
    EmbeddingPreparationProbe(const EmbeddingPreparationProbe&) = delete;
    EmbeddingPreparationProbe& operator=(const EmbeddingPreparationProbe&) = delete;

    [[nodiscard]] static EmbeddingPreparationProbe* active() noexcept;
    [[nodiscard]] EmbeddingKernel requested() const noexcept;
    void prepared(std::size_t groups, std::size_t max_frequency, double ms) noexcept;
    [[nodiscard]] std::size_t group_count() const noexcept;
    [[nodiscard]] std::size_t max_frequency() const noexcept;
    [[nodiscard]] double group_ms() const noexcept;

private:
    inline static thread_local EmbeddingPreparationProbe* active_ = nullptr;
    EmbeddingPreparationProbe* previous_;
    EmbeddingKernel requested_;
    std::size_t groups_ = 0;
    std::size_t max_frequency_ = 0;
    double group_ms_ = 0;
};

inline EmbeddingPreparationProbe::EmbeddingPreparationProbe(EmbeddingKernel requested) noexcept
    : previous_(std::exchange(active_, this)), requested_(requested) {}

inline EmbeddingPreparationProbe::~EmbeddingPreparationProbe() {
    active_ = previous_;
}

inline EmbeddingPreparationProbe* EmbeddingPreparationProbe::active() noexcept {
    return active_;
}

inline EmbeddingKernel EmbeddingPreparationProbe::requested() const noexcept {
    return requested_;
}

inline void EmbeddingPreparationProbe::prepared(std::size_t groups, std::size_t max_frequency, double ms) noexcept {
    groups_ = groups;
    max_frequency_ = max_frequency;
    group_ms_ = ms;
}

inline std::size_t EmbeddingPreparationProbe::group_count() const noexcept {
    return groups_;
}

inline std::size_t EmbeddingPreparationProbe::max_frequency() const noexcept {
    return max_frequency_;
}

inline double EmbeddingPreparationProbe::group_ms() const noexcept {
    return group_ms_;
}

// 只跟踪查表方向和实际选择的反向内核。命令耗时由 CommandProbe 统一收集。
class EmbeddingProbe {
public:
    EmbeddingProbe() noexcept;
    ~EmbeddingProbe();
    EmbeddingProbe(const EmbeddingProbe&) = delete;
    EmbeddingProbe& operator=(const EmbeddingProbe&) = delete;

    [[nodiscard]] static EmbeddingProbe* active() noexcept;
    void dispatched(std::optional<EmbeddingKernel> kernel = std::nullopt) noexcept;
    [[nodiscard]] std::optional<EmbeddingKernel> selected() const noexcept;
    [[nodiscard]] bool valid() const noexcept;

private:
    inline static thread_local EmbeddingProbe* active_ = nullptr;
    EmbeddingProbe* previous_;
    std::optional<EmbeddingKernel> selected_;
    bool seen_ = false;
    bool valid_ = true;
};

inline EmbeddingProbe::EmbeddingProbe() noexcept : previous_(std::exchange(active_, this)) {}

inline EmbeddingProbe::~EmbeddingProbe() {
    active_ = previous_;
}

inline EmbeddingProbe* EmbeddingProbe::active() noexcept {
    return active_;
}

inline void EmbeddingProbe::dispatched(std::optional<EmbeddingKernel> kernel) noexcept {
    if (kernel == EmbeddingKernel::automatic || (seen_ && selected_ != kernel)) {
        valid_ = false;
        return;
    }
    seen_ = true;
    selected_ = kernel;
}

inline std::optional<EmbeddingKernel> EmbeddingProbe::selected() const noexcept {
    return selected_;
}

inline bool EmbeddingProbe::valid() const noexcept {
    return seen_ && valid_;
}

} // namespace neuralforge::detail::metal
