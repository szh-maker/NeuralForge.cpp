#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <ratio>
#include <span>
#include <vector>

namespace neuralforge::benchmark {

struct Statistics {
    double mean_ms;
    double median_ms;
    double min_ms;
};

// 字节数和有效耗时均按单次操作统计，1 GB = 10^9 字节。
[[nodiscard]] constexpr double effective_gbps(std::size_t bytes, double milliseconds) noexcept {
    return static_cast<double>(bytes) / (milliseconds * 1e6);
}

// 输入为各组的总耗时（毫秒）。校验后原地排序，返回每次运算的摊销耗时。
[[nodiscard]] inline std::optional<Statistics> summarize(std::span<double> samples, std::size_t operations_per_sample = 1) {
    if (samples.empty() || operations_per_sample == 0 || samples.size() > std::numeric_limits<std::size_t>::max() / operations_per_sample) {
        return std::nullopt;
    }
    double mean = 0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const double value = samples[i];
        if (!std::isfinite(value) || value < 0) {
            return std::nullopt;
        }
        // 逐次更新均值，避免有限样本的总和溢出。
        mean += (value - mean) / static_cast<double>(i + 1);
    }
    std::ranges::sort(samples);
    const auto mid = samples.size() / 2;
    const double median = samples.size() % 2 ? samples[mid] : std::midpoint(samples[mid - 1], samples[mid]);
    const double count = static_cast<double>(operations_per_sample);
    return Statistics{mean / count, median / count, samples.front() / count};
}

// 每组调用一次 run()，由它完成 operations_per_sample 次运算并同步。仅读回并检查最后一组结果。
// 预热、结果销毁和 check(result) 均在计时区间外。分配及回调异常交给调用方处理。
template<typename Operation, typename Check>
[[nodiscard]] std::optional<Statistics> measure(
    std::size_t warmup, std::size_t iterations, Operation&& run, Check&& check, std::size_t operations_per_sample = 1
) {
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    std::vector<double> samples;
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (iterations == 0 || iterations > samples.max_size() || operations_per_sample == 0 ||
        warmup > max - iterations || warmup + iterations > max / operations_per_sample) {
        return std::nullopt;
    }
    samples.resize(iterations);
    for (std::size_t i = 0; i < warmup; ++i) {
        static_cast<void>(run());
    }
    for (std::size_t i = 0; i < iterations; ++i) {
        const auto start = Clock::now();
        const auto& result = run();
        const auto end = Clock::now();
        samples[i] = Milliseconds(end - start).count();
        if (i + 1 == iterations) {
            check(result);
        }
    }
    return summarize(samples, operations_per_sample);
}

} // namespace neuralforge::benchmark
