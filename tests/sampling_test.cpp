#include <neuralforge/inference/sampling.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <span>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/engine_result.h>

namespace {

using neuralforge::EngineErrorCode;
using neuralforge::SamplingConfig;
using neuralforge::sample_token;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_invalid() {
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    std::mt19937_64 rng{11};
    const auto initial = rng;
    const auto reject = [&](std::span<const double> logits, SamplingConfig config = {}) {
        const auto result = sample_token(logits, rng, config);
        check(!result && result.error().code == EngineErrorCode::invalid_argument && rng == initial,
              "reject invalid sampling inputs before drawing");
    };
    constexpr std::array scores{1., 2.};
    reject({});
    reject(scores, {.temperature = -1});
    reject(scores, {.temperature = inf});
    reject(scores, {.temperature = nan});
    reject(scores, {.temperature = 0, .top_k = 3});
    reject(std::array{-inf, -inf});
    reject(std::array{1., nan}, {.top_k = 1});
    reject(std::array{1., inf}, {.temperature = 0});
}

void test_selection() {
    std::mt19937_64 rng{73};
    const auto initial = rng;
    constexpr std::array scores{-3.f, -1.f, -1.f, -1.f, -2.f};
    check(sample_token<float>(scores, rng, {.temperature = 0}) == 1u, "greedy chooses the first maximum");
    check(sample_token<float>(scores, rng, {.top_k = 1}) == 1u, "top one is greedy");
    check(sample_token<neuralforge::f16>(std::array<neuralforge::f16, 2>{-2.f, 3.f}, rng, {.temperature = 0}) == 1u,
          "greedy half precision scores");
    check(sample_token<double>(std::array{1.}, rng) == 0u && rng == initial, "deterministic choices keep the seed");

    auto replay = initial;
    std::array<bool, 2> seen{};
    for (int step = 0; step < 64; ++step) {
        const auto id = sample_token<float>(scores, rng, {.top_k = 2});
        check(id && (*id == 1 || *id == 2), "exact top-k with a tie at the boundary");
        seen[*id - 1] = true;
        const auto repeated = sample_token<float>(scores, replay, {.top_k = 2});
        check(repeated && *id == *repeated, "seeded top-k sequence");
    }
    check(seen[0] && seen[1] && rng == replay, "sample both tied candidates");
}

void test_temperature() {
    constexpr auto largest = std::numeric_limits<double>::max();
    constexpr auto tiny = std::numeric_limits<double>::denorm_min();
    constexpr auto masked = -std::numeric_limits<double>::infinity();
    std::mt19937_64 rng{59}, reference{59};
    for (int step = 0; step < 128; ++step) {
        const auto id = sample_token<double>(std::array{largest, -largest}, rng, {.temperature = largest});
        const auto scaled = sample_token<double>(std::array{1., -1.}, reference, {.top_k = 2});
        check(id && scaled && *id == *scaled, "finite scaled scores despite overflowing difference");
        // 最大有限值附近，一个舍入到相邻浮点数的差也可能越过溢出边界。
        constexpr auto spacing = 0x1p971;
        const auto boundary = sample_token<double>(std::array{largest - spacing, -1.5 * spacing}, rng, {.temperature = largest});
        const auto unit = sample_token<double>(std::array{0., -1.}, reference);
        check(boundary && unit && *boundary == *unit, "keep probability mass at the rounding boundary");
        check(sample_token<double>(std::array{masked, -100., -101.}, rng, {.temperature = tiny}) == 1u,
              "tiny temperature and a masked score");
        reference.discard(1);
    }
    check(rng == reference, "one draw per stochastic sample");

    constexpr std::size_t draws = 10000;
    std::size_t first = 0;
    const std::array scores{10000. + 2 * std::log(3.), 10000., masked};
    for (std::size_t i = 0; i < draws; ++i) {
        const auto id = sample_token<double>(scores, rng, {.temperature = 2.});
        check(id && *id < 2, "negative infinity is never selected");
        first += static_cast<std::size_t>(*id == 0);
    }
    check(first > 7200 && first < 7800, "stable temperature softmax with a 3:1 probability ratio");
}

} // namespace

int main() {
    test_invalid();
    test_selection();
    test_temperature();
}
