#pragma once

#include "benchmark.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <neuralforge/engine/engine_result.h>

namespace neuralforge::benchmark {

// 零表示未指定该轴。矩阵乘法用它区分三维的 --batch 1 与四维的 --batch 1x1。
struct Batch {
    std::size_t batches = 0;
    std::size_t heads = 0;
    std::size_t matrices = 1;
};

inline void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, const char* message) {
    check(result.has_value(), message);
    return std::move(*result);
}

inline std::size_t number(std::string_view text, bool allow_zero = false) {
    std::size_t value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    check(result.ec == std::errc{} && result.ptr == end && (allow_zero || value > 0), "Invalid integer or zero dimension");
    return value;
}

inline Batch parse_batch(std::string_view text) {
    const auto split = text.find('x');
    const auto batches = number(text.substr(0, split));
    if (split == std::string_view::npos) {
        return {batches, 0, batches};
    }
    const auto heads = number(text.substr(split + 1));
    check(batches <= std::numeric_limits<std::size_t>::max() / heads, "Batch count overflow");
    return {batches, heads, batches * heads};
}

// 每个样本保留全部输出。Metal 在同一个批处理作用域内按指定策略提交，退出时确保全部完成。
template<typename Engine, typename Operation>
auto run_group(const Engine& engine, const Operation& compute, std::size_t count, const char* failure) {
    // 每次运算也可能同时返回 dQ、dK 和 dV，全部保留到计时结束。
    std::vector<typename decltype(compute())::value_type> outputs;
    outputs.reserve(count);
    auto run = [&]() -> EngineResult<void> {
        for (std::size_t i = 0; i < count; ++i) {
            auto output = compute();
            if (!output) {
                return std::unexpected(output.error());
            }
            outputs.push_back(std::move(*output));
        }
        return {};
    };
    if constexpr (requires { engine.with_command_batch(run); }) {
        check(engine.with_command_batch(run).has_value(), failure);
    } else {
        check(run().has_value(), failure);
    }
    return outputs;
}

struct Samples {
    std::size_t warmup;
    std::size_t iterations;
    std::size_t operations;
    bool force_group = false;
};

// 返回每次运算的耗时统计和最后一组所有输出中最大的绝对误差。
template<typename Engine, typename Operation, typename Verify>
[[nodiscard]] std::pair<Statistics, double> measure_tensor(
    const Engine& engine, Samples samples, const Operation& compute, const Verify& verify, const char* failure
) {
    double error = 0;
    std::optional<Statistics> stats;
    // 显式比较复用时，单次运算也走相同的批处理路径，避免将作用域开销只计入其中一组。
    if (samples.operations == 1 && !samples.force_group) {
        stats = measure(samples.warmup, samples.iterations, [&] {
            return take(compute(), failure);
        }, [&](const auto& output) {
            error = verify(output);
        });
    } else {
        stats = measure(samples.warmup, samples.iterations, [&] {
            return run_group(engine, compute, samples.operations, failure);
        }, [&](const auto& outputs) {
            check(outputs.size() == samples.operations, "Incomplete operation group");
            for (const auto& output : outputs) {
                error = std::max(error, verify(output));
            }
        }, samples.operations);
    }
    check(stats && stats->median_ms > 0, "Invalid timing samples or clock resolution too low");
    return {*stats, error};
}

} // namespace neuralforge::benchmark
