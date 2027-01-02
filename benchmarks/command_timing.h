#pragma once

#include "benchmark_runner.h"

#include <cstddef>
#include <cstdio>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <backend/metal/command_probe.h>
#include <neuralforge/core/device.h>

namespace neuralforge::benchmark {

struct CommandTiming {
    std::optional<double> gpu_ms;
    double wait_ms;
    std::size_t commits;
    std::size_t waits;
    std::size_t dispatches;
    double encode_ms;
};

[[nodiscard]] constexpr std::size_t command_dispatch_count(std::size_t operations, std::size_t dispatches_per_op) noexcept {
    if (operations == 0 || dispatches_per_op > std::numeric_limits<std::size_t>::max() / operations) {
        return 0;
    }
    return operations * dispatches_per_op;
}

// 显式指定每步派发数时采集编码时间。预热和计时共用同一执行序列，不增加提交、等待或读回。
template<typename Measure>
[[nodiscard]] auto measure_commands(BackendKind backend, const Samples& samples, const Measure& measure, std::optional<std::size_t> dispatches_per_op = std::nullopt) {
    std::optional<CommandTiming> timing;
    if (backend != BackendKind::metal) {
        return std::pair{measure(), timing};
    }
    const auto dispatches = command_dispatch_count(samples.operations, dispatches_per_op.value_or(1));
    check(dispatches != 0, "Invalid Metal dispatch count or overflow");
    std::vector<double> gpu_samples(samples.iterations), wait_samples(samples.iterations);
    std::vector<double> encode_samples(dispatches_per_op ? samples.iterations : 0);
    detail::metal::CommandProbe probe(samples.warmup, dispatches, gpu_samples, wait_samples, encode_samples);
    auto result = measure();
    check(probe.complete(), "Inconsistent Metal command samples");

    // 按组内完整步数摊销时间，派发、提交和等待次数保留整组计数。
    const auto gpu = summarize(gpu_samples, samples.operations);
    const auto wait = summarize(wait_samples, samples.operations);
    check(wait.has_value(), "Invalid Metal wait samples");
    timing.emplace(std::nullopt, wait->median_ms, probe.commits_per_sample(), probe.waits_per_sample(), probe.dispatches_per_sample(), 0.);
    if (dispatches_per_op) {
        const auto encode = summarize(encode_samples, samples.operations);
        check(encode.has_value(), "Invalid Metal encode samples");
        timing->encode_ms = encode->median_ms;
    }
    if (gpu && gpu->median_ms > 0) {
        timing->gpu_ms = gpu->median_ms;
    }
    return std::pair{std::move(result), timing};
}

inline void print_command_timing(const std::optional<CommandTiming>& timing) {
    if (!timing) {
        std::printf(" %11s %11s %7s %5s", "-", "-", "-", "-");
        return;
    }
    if (timing->gpu_ms) {
        std::printf(" %11.6f", *timing->gpu_ms);
    } else {
        std::printf(" %11s", "-");
    }
    std::printf(" %11.6f %7zu %5zu", timing->wait_ms, timing->commits, timing->waits);
}

} // namespace neuralforge::benchmark
