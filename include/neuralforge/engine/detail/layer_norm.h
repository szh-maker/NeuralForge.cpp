#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include <neuralforge/core/precision.h>

namespace neuralforge::detail {

// 按行计算 z = (x - mean) / sqrt(var + epsilon)。使用行首作为原点，避免在大偏置上丢失小差异。
// 调用方保证输入非空、各行等宽。训练时 cache 的末元素记录标准差倒数。
template<TrainingValue T>
void layer_norm_row(
    std::span<const T> input, std::span<const T> gamma, std::span<const T> beta,
    accumulator_t<T> epsilon, std::span<T> output, std::span<accumulator_t<T>> cache
) noexcept {
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;
    const auto width = input.size();
    const auto count = static_cast<Wide>(width);
    const auto value = [](T x) { return static_cast<Wide>(static_cast<Acc>(x)); };
    const auto normalize = [&](Wide scale, bool retry) {
        const auto origin = value(input.front()) / scale;
        Wide sum = 0;
        for (const T x : input) {
            sum += value(x) / scale - origin;
        }
        const auto mean = sum / count;
        Wide squares = 0;
        for (const T x : input) {
            const auto delta = (value(x) / scale - origin) - mean;
            squares += delta * delta;
        }
        const auto variance = squares / count;
        const auto denominator = scale == 1 ? std::sqrt(variance + epsilon)
                                            : std::hypot(std::sqrt(variance), std::sqrt(static_cast<Wide>(epsilon)) / scale);
        if (retry && !std::isfinite(denominator)) {
            return false;
        }
        const auto inverse = 1 / denominator;
        for (std::size_t j = 0; j < width; ++j) {
            const auto z = ((value(input[j]) / scale - origin) - mean) * inverse;
            output[j] = static_cast<T>(static_cast<Acc>(z * value(gamma[j]) + value(beta[j])));
            if (!cache.empty()) {
                cache[j] = static_cast<Acc>(z);
            }
        }
        if (!cache.empty()) {
            cache.back() = static_cast<Acc>(inverse / scale);
        }
        return true;
    };
    if (!normalize(1, true)) {
        // 有限 double 的差或平方也可能溢出。只在这种情况下缩放整行，再还原缓存的量纲。
        Wide scale = 0;
        for (const T x : input) {
            scale = std::max(scale, std::abs(value(x)));
        }
        // 只改变二进制指数，保留大数之间相差一个 ULP 的间隔。
        if (std::isfinite(scale) && scale > 0) {
            scale = std::scalbn(Wide{1}, std::ilogb(scale));
        }
        normalize(scale, false);
    }
}

// 每行 sum(abs(z)) <= C。按元素总数的位宽为归约留出余量，另留两位给中心化和舍入。
inline constexpr int layer_norm_sum_bits = std::numeric_limits<std::size_t>::digits + 2;

// g = dy * gamma，dx = inv_std * (g - mean(g) - z * mean(g*z))。
template<TrainingValue T>
void layer_norm_input_gradient(std::span<const accumulator_t<T>> cache, std::span<const T> gamma, std::span<const T> dy, std::span<T> dx) noexcept {
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;
    const auto value = [](T x) { return static_cast<Wide>(static_cast<Acc>(x)); };
    const auto count = static_cast<Wide>(dx.size());
    const auto project = [&](int shift) {
        const auto gradient = [&](std::size_t j) {
            const auto a = value(dy[j]), b = value(gamma[j]);
            if (shift == 0) {
                return a * b;
            }
            // 先缩放较大的乘数，避免小乘数过早下溢。
            return std::abs(a) >= std::abs(b) ? std::scalbn(a, -shift) * b : a * std::scalbn(b, -shift);
        };
        const auto origin = gradient(0);
        Wide sum = 0, dot = 0;
        for (std::size_t j = 0; j < dx.size(); ++j) {
            const auto g = gradient(j) - origin;
            sum += g;
            dot += g * cache[j];
        }
        if (shift == 0 && (!std::isfinite(sum) || !std::isfinite(dot))) {
            return false;
        }
        const auto mean = sum / count;
        const auto projection = dot / count;
        // 合并标准差倒数的指数与还原量，避免先还原过大的 g 或先乘极小的倒数。
        int exponent = 0;
        Wide inverse = cache.back();
        if (shift != 0 && std::isfinite(inverse)) {
            inverse = 2 * std::frexp(inverse, &exponent);
            --exponent;
        }
        for (std::size_t j = 0; j < dx.size(); ++j) {
            const auto centered = (gradient(j) - origin) - mean;
            const auto residual = centered - cache[j] * projection;
            // 归约和有限时，减去反号的均值仍可能越界。float 输入的 double 中间量范围足够。
            if (std::is_same_v<Wide, Acc> && shift == 0 && !std::isfinite(residual)) {
                return false;
            }
            const auto result = residual * inverse;
            dx[j] = static_cast<T>(static_cast<Acc>(shift == 0 ? result : std::scalbn(result, shift + exponent)));
        }
        return true;
    };
    if (!project(0)) {
        // 乘积本身也可能溢出。由两个乘数的指数估算整行所需的缩放量。
        int shift = layer_norm_sum_bits;
        for (std::size_t j = 0; j < dx.size(); ++j) {
            const auto a = value(dy[j]), b = value(gamma[j]);
            if (a != 0 && b != 0 && std::isfinite(a) && std::isfinite(b)) {
                const auto bits = std::ilogb(a) + std::ilogb(b) + 2;
                shift = std::max(shift, bits + layer_norm_sum_bits - std::numeric_limits<Wide>::max_exponent);
            }
        }
        project(shift);
    }
}

// 各任务独占一组相邻特征。按固定行序累加，避免工作线程间共享部分和。
inline constexpr std::size_t layer_norm_block = 32;

template<TrainingValue T>
void layer_norm_parameter_gradients(
    std::span<const accumulator_t<T>> cache, std::span<const T> dy,
    std::span<T> dgamma, std::span<T> dbeta, std::size_t first
) noexcept {
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;
    const auto width = dgamma.size();
    const auto count = std::min(width - first, layer_norm_block);
    std::array<Wide, layer_norm_block> scales{}, shifts{};
    const auto rows = dy.size() / width;
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
            const auto g = static_cast<Wide>(static_cast<Acc>(dy[i * width + first + j]));
            scales[j] += g * cache[i * (width + 1) + first + j];
            shifts[j] += g;
        }
    }
    for (std::size_t j = 0; j < count; ++j) {
        // 只重算发生溢出的列。每个 |z| <= C，故行数乘 C 已能覆盖两种归约。
        if (!std::isfinite(scales[j]) || !std::isfinite(shifts[j])) {
            Wide scale = 0, shift = 0;
            const auto col = first + j;
            for (std::size_t i = 0; i < rows; ++i) {
                const auto g = std::scalbn(static_cast<Wide>(static_cast<Acc>(dy[i * width + col])), -layer_norm_sum_bits);
                scale += g * cache[i * (width + 1) + col];
                shift += g;
            }
            if (!std::isfinite(scales[j])) {
                scales[j] = std::scalbn(scale, layer_norm_sum_bits);
            }
            if (!std::isfinite(shifts[j])) {
                shifts[j] = std::scalbn(shift, layer_norm_sum_bits);
            }
        }
        dgamma[first + j] = static_cast<T>(static_cast<Acc>(scales[j]));
        dbeta[first + j] = static_cast<T>(static_cast<Acc>(shifts[j]));
    }
}

} // namespace neuralforge::detail
