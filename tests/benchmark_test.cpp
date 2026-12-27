#include "benchmark.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>

namespace {

using neuralforge::benchmark::measure;
using neuralforge::benchmark::summarize;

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

} // namespace

int main() {
    test_statistics();
    test_measurement();
}
