#pragma once

#include <cmath>
#include <concepts>
#include <expected>
#include <limits>
#include <numbers>
#include <optional>
#include <random>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

struct Zeros {};
struct Ones {};
struct Uniform {
    double low = 0.;
    double high = 1.;
};
struct Normal {
    double mean = 0.;
    double stddev = 1.;
};
struct HeNormal {};
struct HeUniform {};
struct XavierNormal {};
struct XavierUniform {};

template<typename Policy>
concept Initializer = std::same_as<Policy, Zeros> || std::same_as<Policy, Ones> ||
    std::same_as<Policy, Uniform> || std::same_as<Policy, Normal> ||
    std::same_as<Policy, HeNormal> || std::same_as<Policy, HeUniform> ||
    std::same_as<Policy, XavierNormal> || std::same_as<Policy, XavierUniform>;

// 每个线程使用一个持续推进的默认随机流。可复现实验建议显式传入自己的生成器。
inline std::mt19937_64& default_initializer_rng() {
    thread_local std::mt19937_64 rng;
    return rng;
}

namespace detail {

template<typename E, typename T, typename Policy>
concept InitializesTensor = (std::same_as<Policy, Zeros> && CreatesZeros<E, T>) ||
    (!std::same_as<Policy, Zeros> && GeneratesTensor<E, T>);

// 固定取高 53 位，得到 [0,1) 上的均匀样本，避免依赖标准库的分布映射方式。
inline double unit_uniform(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

// Box-Muller 一次产生两个独立标准正态样本，备用值只在本次张量初始化中使用。
inline double standard_normal(std::mt19937_64& rng, std::optional<double>& spare) {
    if (spare) {
        const auto sample = *spare;
        spare.reset();
        return sample;
    }
    const double radius = std::sqrt(-2. * std::log(1. - unit_uniform(rng)));
    const double angle = 2. * std::numbers::pi * unit_uniform(rng);
    spare = radius * std::sin(angle);
    return radius * std::cos(angle);
}

template<TrainingValue T>
inline constexpr auto sample_limit = [] {
    if constexpr (std::same_as<T, f16>) {
        return static_cast<float>(f16::max_finite());
    } else {
        return std::numeric_limits<T>::max();
    }
}();

template<TrainingValue T, typename Engine, typename Draw>
EngineResult<Tensor<T>> sample_tensor(const Engine& engine, const Shape& shape, Draw draw) {
    bool overflow = false;
    auto result = engine.template generate<T>(shape, [&]() -> T {
        const double value = draw();
        if (!std::isfinite(value) || std::abs(value) > sample_limit<T>) {
            overflow = true;
            return T{};
        }
        return static_cast<T>(static_cast<accumulator_t<T>>(value));
    });
    if (overflow) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return result;
}

} // namespace detail

// 创建独立的连续张量。He 和 Xavier 使用非空权重矩阵 [fan_out, fan_in]。
// 常量、空张量和校验失败不取随机数。生成过程中检测到数值越界时不回退随机流。
template<TrainingValue T, typename Engine, Initializer Policy>
requires detail::InitializesTensor<Engine, T, Policy>
[[nodiscard]] EngineResult<Tensor<T>> initialize(const Engine& engine, const Shape& shape, Policy policy, std::mt19937_64& rng = default_initializer_rng()) {
    if constexpr (std::same_as<Policy, Zeros>) {
        return engine.template zeros<T>(shape);
    } else if constexpr (std::same_as<Policy, Ones>) {
        return engine.template generate<T>(shape, [] { return T{1}; });
    } else if constexpr (std::same_as<Policy, Uniform>) {
        if (!std::isfinite(policy.low) || !std::isfinite(policy.high) || policy.low >= policy.high ||
            policy.low < -detail::sample_limit<T> || policy.high > detail::sample_limit<T>) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        return detail::sample_tensor<T>(engine, shape, [&] {
            return std::lerp(policy.low, policy.high, detail::unit_uniform(rng));
        });
    } else if constexpr (std::same_as<Policy, Normal>) {
        if (!std::isfinite(policy.mean) || !std::isfinite(policy.stddev) || policy.stddev <= 0.) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        std::optional<double> spare;
        return detail::sample_tensor<T>(engine, shape, [&] {
            return std::fma(policy.stddev, detail::standard_normal(rng, spare), policy.mean);
        });
    } else {
        if (shape.rank() != 2 || shape.empty()) {
            return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
        }
        const auto dims = shape.dimensions();
        const double fan_in = static_cast<double>(dims[1]);
        const double fan_out = static_cast<double>(dims[0]);
        constexpr bool he = std::same_as<Policy, HeNormal> || std::same_as<Policy, HeUniform>;
        const double variance = 2. / (he ? fan_in : fan_in + fan_out);
        if constexpr (std::same_as<Policy, HeNormal> || std::same_as<Policy, XavierNormal>) {
            return initialize<T>(engine, shape, Normal{0., std::sqrt(variance)}, rng);
        } else {
            const double bound = std::sqrt(3. * variance);
            return initialize<T>(engine, shape, Uniform{-bound, bound}, rng);
        }
    }
}

} // namespace neuralforge
