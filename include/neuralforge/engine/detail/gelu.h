#pragma once

#include <cmath>

#include <neuralforge/core/precision.h>

namespace neuralforge::detail {

// (1 + tanh(z/2)) / 2 = sigmoid(z)。用 exp(-|z|) 同时求出 p 和 1-p，
// 避免 tanh 在负尾部舍入到 -1 时丢失仍可表示的输出和梯度。
template<bool Backward, TrainingValue T>
[[nodiscard]] T gelu_element(T input, T dy = {}) noexcept {
    using Acc = accumulator_t<T>;
    const Acc x = static_cast<Acc>(input);
    // 在计算三次项前处理饱和区和无穷大，避免溢出以及无穷大乘零。
    if (x <= -32) {
        return Backward ? T{} : -T{};
    }
    if (x >= 32) {
        return Backward ? dy : input;
    }

    constexpr Acc scale = static_cast<Acc>(1.59576912160573071176L);  // 2 * sqrt(2/pi)
    const Acc q = static_cast<Acc>(0.044715L) * x * x;
    const Acc z = scale * x * (1 + q);
    if (z < -80) {
        // 此时 1 + exp(z) 已舍入为 1。将指数拆成四份，先缩小导数系数再乘 dy，
        // 即使 exp(z/2) 也进入次正规范围，仍能保留最终可表示的梯度。
        const Acc root = std::exp(z / 4);
        if constexpr (Backward) {
            const Acc scaled = (1 + scale * x * (1 + 3 * q)) * root;
            const Acc upstream = static_cast<Acc>(dy);
            if (!std::isfinite(upstream) && scaled * root * root * root == 0) {
                return T{};
            }
            return static_cast<T>(scaled * upstream * root * root * root);
        } else {
            return static_cast<T>(x * root * root * root * root);
        }
    }
    const Acc tail = std::exp(-std::abs(z));
    const Acc high = 1 / (1 + tail);
    const Acc low = tail * high;
    const Acc p = x < 0 ? low : high;
    if constexpr (Backward) {
        // d(x * p)/dx = p + x * z' * p * (1-p)。零导数不与非有限梯度相乘。
        const Acc derivative = p + scale * x * (1 + 3 * q) * low * high;
        return derivative == 0 ? T{} : static_cast<T>(derivative * static_cast<Acc>(dy));
    } else {
        return static_cast<T>(x * p);
    }
}

} // namespace neuralforge::detail
