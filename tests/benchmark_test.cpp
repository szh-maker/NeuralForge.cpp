#include "benchmark.h"
#include "command_timing.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>

namespace {

using neuralforge::benchmark::command_dispatch_count;
using neuralforge::benchmark::measure;
using neuralforge::benchmark::measure_commands;
using neuralforge::benchmark::summarize;
using neuralforge::BackendKind;
using neuralforge::detail::metal::CommandProbe;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_statistics() {
    std::array odd{9., 0., 3.};
    const auto a = summarize(odd);
    check(a && a->mean_ms == 4 && a->median_ms == 3 && a->min_ms == 0, "odd sample count and zero duration");
    std::array even{10., 1., 3., 2.};
    const auto b = summarize(even);
    check(b && b->mean_ms == 4 && b->median_ms == 2.5 && b->min_ms == 1, "average the two middle samples");
    std::array groups{40., 4., 12., 8.};
    const auto per_operation = summarize(groups, 4);
    check(per_operation && per_operation->mean_ms == 4 && per_operation->median_ms == 2.5 && per_operation->min_ms == 1,
          "report per-operation statistics from group durations");
    check(groups.front() == 4 && groups.back() == 40, "preserve raw group durations after sorting");
    check(!summarize(groups, 0) && !summarize(groups, std::numeric_limits<std::size_t>::max()),
          "reject empty groups and operation count overflow");
    constexpr double max = std::numeric_limits<double>::max();
    std::array large{max, max};
    const auto c = summarize(large);
    check(c && c->mean_ms == max && c->median_ms == max, "finite statistics when the sum overflows");
    check(!summarize({}), "reject an empty sample set");
    for (double value : std::array{-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        std::array invalid{1., value, 2.};
        check(!summarize(invalid), "reject negative and non-finite samples");
    }
}

void test_measurement() {
    std::size_t calls = 0;
    std::size_t checks = 0;
    auto run = [&] { return std::make_unique<std::size_t>(++calls); };
    auto verify = [&](const auto& result) {
        ++checks;
        check(*result == 5, "check only the last measured result");
    };
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    check(!measure(2, 0, run, verify) && !measure(0, max, run, verify) && !measure(max, 1, run, verify),
          "reject missing iterations and impossible counts");
    check(!measure(1, 2, run, verify, 0) && !measure(0, 2, run, verify, max) && !measure(1, 1, run, verify, max / 2 + 1),
          "reject invalid group sizes and include warmup in the total operation count");
    check(calls == 0 && checks == 0, "reject invalid counts before warmup");
    const auto stats = measure(2, 3, run, verify);
    check(calls == 5 && checks == 1, "run the warmup and timed iterations");
    check(stats && std::isfinite(stats->mean_ms) && stats->min_ms >= 0 && stats->median_ms >= stats->min_ms,
          "report valid measured times");
    const auto single = measure(0, 1, run, [&](const auto& result) {
        ++checks;
        check(*result == 6, "check the single result");
    });
    check(single && single->mean_ms == single->min_ms && single->median_ms == single->min_ms &&
          calls == 6 && checks == 2, "one timed sample without warmup");
    const auto grouped = measure(1, 2, run, [&](const auto& result) {
        ++checks;
        check(*result == 9, "check only the final group");
    }, 8);
    check(grouped && calls == 9 && checks == 3, "call run once per group regardless of group size");
}

void test_command_timing() {
    const neuralforge::benchmark::Samples samples{1, 2, 2};
    const auto [cpu_result, cpu] = measure_commands(BackendKind::cpu, samples, [] {
        check(!CommandProbe::active(), "no probe on CPU");
        return 42;
    });
    check(cpu_result == 42 && !cpu, "CPU reports only end-to-end timing");

    // 预热组不提供时间戳。两个计时组的 GPU 时间分别为 125 和 250 ms，每组两步。
    const auto [result, timing] = measure_commands(BackendKind::metal, samples, [] {
        auto* probe = CommandProbe::active();
        check(probe != nullptr, "activate the probe for measured commands");
        for (int i = 0; i < 3; ++i) {
            probe->dispatched();
            probe->dispatched();
            probe->submitted();
            probe->completed(1., 1. + i * .125, true, 70. + i * 20.);
        }
        return 6;
    });
    check(result == 6 && !CommandProbe::active(), "preserve the result and release the probe before readback");
    check(timing && timing->gpu_ms == 93.75 && timing->wait_ms == 50., "amortize the two independent medians exactly once");
    check(timing->commits == 1 && timing->waits == 1 && timing->dispatches == 2 && timing->encode_ms == 0.,
          "preserve counts per sample without enabling encode timing by default");

    const auto [single, missing] = measure_commands(BackendKind::metal, {0, 1, 1}, [] {
        auto* probe = CommandProbe::active();
        probe->dispatched();
        probe->submitted();
        probe->completed(0., 0., true, 2.);
        return 1;
    });
    check(single == 1 && missing && !missing->gpu_ms && missing->wait_ms == 2., "missing GPU timestamps keep wait timing");
    constexpr auto bytes = 1048576 * 7 * sizeof(float);
    check(std::abs(neuralforge::benchmark::effective_gbps(bytes, .125) - 234.881024) < 1e-10,
          "seven f32 accesses per element use decimal GB/s");
}

void test_multi_dispatch_timing() {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    check(command_dispatch_count(0, 3) == 0 && command_dispatch_count(3, 0) == 0 &&
          command_dispatch_count(limit / 3 + 1, 3) == 0 && command_dispatch_count(1, limit) == limit,
          "check per-group dispatch multiplication before measuring");

    // 每组两步，每步三个参数。预热后编码耗时为 24、6、12 ms，按完整步数均摊。
    const auto [steps, timing] = measure_commands(BackendKind::metal, {1, 3, 2}, [] {
        auto* probe = CommandProbe::active();
        for (const double ms : std::array{0., 4., 1., 2.}) {
            check(probe->measuring_encode() == (ms != 0.), "exclude warmup from encode timing");
            for (int i = 0; i < 6; ++i) {
                probe->dispatched(ms);
            }
            probe->submitted();
            probe->completed(1., 1. + .125 * ms, true, 5. * ms);
        }
        return 8;
    }, 3);
    check(steps == 8 && timing && timing->dispatches == 6 && timing->commits == 1 && timing->waits == 1,
          "one command contains multiple optimizer steps and all parameter updates");
    check(timing->encode_ms == 6. && timing->gpu_ms == 125. && timing->wait_ms == 5.,
          "normalize each duration by complete optimizer steps");

    const auto [one, no_gpu] = measure_commands(BackendKind::metal, {0, 1, 1}, [] {
        auto* probe = CommandProbe::active();
        check(probe->measuring_encode(), "explicitly requesting one dispatch enables encode timing");
        probe->dispatched(.25);
        probe->submitted();
        probe->completed(0., 0., true, .5);
        return 1;
    }, 1);
    check(one == 1 && no_gpu && !no_gpu->gpu_ms && no_gpu->encode_ms == .25 && no_gpu->wait_ms == .5,
          "missing GPU timestamps preserve both host timings");
}

} // namespace

int main() {
    test_statistics();
    test_measurement();
    test_command_timing();
    test_multi_dispatch_timing();
}
