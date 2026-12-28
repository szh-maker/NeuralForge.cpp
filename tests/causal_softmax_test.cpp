#include <neuralforge/engine/cpu_engine.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

#include <neuralforge/core/f16.h>

#include "causal_softmax_checks.h"

namespace {

using namespace causal_softmax_test;
using neuralforge::CpuEngine;
using neuralforge::f16;

void test_gradient(const CpuEngine& cpu) {
    const auto dims = shape({1, 1, 3, 3});
    constexpr double scale = 0.375, step = 1e-5;
    constexpr std::array scores{0.3, 2., -1., -1.5, 0.25, 4., 0., 2.5, -0.5};
    constexpr std::array upstream{1., 3., 4., -2., 1., 0.5, 2., -1., 3.};
    const auto x = take(cpu.from_host<double>(dims, scores));
    const auto dy = take(cpu.from_host<double>(dims, upstream));
    const auto p = take(cpu.causal_softmax(x, scale));
    const auto dx = read(cpu, take(cpu.causal_softmax_backward(p, dy, scale)));
    const auto objective = [&](std::size_t i, double delta) {
        auto shifted = scores;
        shifted[i] += delta;
        const auto input = take(cpu.from_host<double>(dims, shifted));
        const auto values = read(cpu, take(cpu.causal_softmax(input, scale)));
        return std::inner_product(values.begin(), values.end(), upstream.begin(), 0.);
    };
    for (std::size_t i = 0; i < dx.size(); ++i) {
        const auto numerical = (objective(i, step) - objective(i, -step)) / (2 * step);
        check(std::abs(dx[i] - numerical) < 1e-9, "central difference with respect to unscaled scores");
    }
}

void test_f16(const CpuEngine& cpu) {
    const auto dims = shape({1, 1, 2, 2});
    const auto x = take(cpu.from_host<f16>(dims, std::array<f16, 4>{-65504.f, 65504.f, 65504.f, 65504.f}));
    const auto dy = take(cpu.from_host<f16>(dims, std::array<f16, 4>{0.f, 1.f, 65504.f, -65504.f}));
    const auto p = take(cpu.causal_softmax(x, 2.f));
    const auto dx = take(cpu.causal_softmax_backward(p, dy, 2.f));
    check(read(cpu, p) == std::vector<f16>{1.f, 0.f, 0.5f, 0.5f}, "scale large half-precision scores in float");
    check(read(cpu, dx) == std::vector<f16>{0.f, 0.f, 65504.f, -65504.f}, "accumulate half-precision gradients in float");

    const auto three = shape({1, 1, 3, 3});
    const auto uniform = take(cpu.causal_softmax(take(cpu.zeros<f16>(three)), 1.f));
    const auto upstream = take(cpu.from_host<f16>(three, std::array<f16, 9>{
        0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 65504.f, -65504.f, 0.f}));
    const auto grad = read(cpu, take(cpu.causal_softmax_backward(uniform, upstream, 1.f)));
    check(grad[6] == f16{65504.f / 3.f} && grad[7] == f16{-65504.f / 3.f} && grad[8] == f16{0.f},
          "rounded half probabilities preserve antisymmetric gradients");
}

void test_tiny_gradient(const CpuEngine& cpu) {
    constexpr double scale = 1e300;
    const auto dims = shape({1, 1, 3, 3});
    constexpr double inf = std::numeric_limits<double>::infinity();
    const auto x = take(cpu.from_host<double>(dims, std::array{0., 0., 0., 0., -100. / scale, 0., 0., -100. / scale, -inf}));
    const auto dy = take(cpu.from_host<double>(dims, std::array{0., 0., 0., 0., 1. / scale, 0., 0., 1. / scale, 1.}));
    const auto p = take(cpu.causal_softmax(x, scale));
    const auto dx = read(cpu, take(cpu.causal_softmax_backward(p, dy, scale)));
    const double tail = std::exp(-100.);
    check(std::abs(dx[3] / tail + 1.) < 1e-12 && std::abs(dx[4] / tail - 1.) < 1e-12,
          "a small probability times a tiny upstream gradient must not underflow before scaling");
    check(dx[6] == dx[3] && dx[7] == dx[4] && dx[8] == 0., "a zero probability must not affect other gradients");
}

void test_parallel(const CpuEngine& cpu) {
    const auto parallel = take(CpuEngine::create(4));
    const auto dims = shape({2, 4, 129, 129});
    std::size_t i = 0;
    const auto x = take(cpu.generate<float>(dims, [&] { return static_cast<float>(i++ % 37); }));
    const auto dy = take(cpu.broadcast_view(take(cpu.slice_view(x, 0, 1, 1)), dims));
    const auto p = take(cpu.causal_softmax(x, 0.125f));
    const auto dx = take(cpu.causal_softmax_backward(p, dy, 0.125f));
    const auto scores = take(parallel.copy_from(cpu, x));
    const auto upstream = take(parallel.copy_from(cpu, dy));
    const auto result = take(parallel.causal_softmax(scores, 0.125f));
    const auto gradient = take(parallel.causal_softmax_backward(result, upstream, 0.125f));
    check(read(cpu, p) == read(parallel, result) && read(cpu, dx) == read(parallel, gradient),
          "parallel rows preserve batch, head and tail order");
    const auto foreign = cpu.causal_softmax(scores, 1.f);
    const auto foreign_dy = cpu.causal_softmax_backward(p, upstream, 1.f);
    check(!foreign && !foreign_dy && foreign.error().code == EngineErrorCode::device_mismatch
          && foreign_dy.error().code == foreign.error().code, "reject foreign scores and gradients");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_attention_chain(cpu);
    test_views(cpu);
    test_symmetric_gradient(cpu);
    test_symmetric_gradient<double>(cpu);
    test_extremes(cpu);
    test_nonfinite(cpu);
    test_inputs(cpu);
    test_gradient(cpu);
    test_f16(cpu);
    test_tiny_gradient(cpu);
    test_parallel(cpu);
}
