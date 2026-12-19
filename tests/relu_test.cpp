#include <neuralforge/nn/relu.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <utility>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/cpu_engine.h>

namespace {
using namespace neuralforge;

static_assert(std::is_empty_v<ReLU<float>>);

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result) {
    check(result.has_value(), "expected success");
    return std::move(*result);
}

template<TrainingValue T>
void test_basic(const CpuEngine& cpu) {
    const ReLU<T> relu;
    const auto s = take(Shape::create({2, 3}));
    const T nan = std::numeric_limits<float>::quiet_NaN();
    const T inf = std::numeric_limits<float>::infinity();
    const auto x = take(cpu.from_host<T>(s, std::array<T, 6>{-2, -0.f, 0, 3, nan, 4}));
    const auto dy = take(cpu.from_host<T>(s, std::array<T, 6>{nan, -3, inf, -5, 7, nan}));
    auto dx = take(relu.backward(cpu, x, dy));
    auto y = take(relu.forward(cpu, x));
    std::array<T, 6> a{}, g{};
    check(y.layout().shape() == s && dx.layout().shape() == s && cpu.read(y, a) && cpu.read(dx, g),
          "forward and backward preserve shape");
    for (std::size_t i = 0; i < 3; ++i) {
        check(a[i] == T{} && !std::signbit(static_cast<float>(a[i])) &&
              g[i] == T{} && !std::signbit(static_cast<float>(g[i])), "nonpositive input masks dy to +0");
    }
    check(a[3] == T{3} && g[3] == T{-5} && a[5] == T{4} && std::isnan(static_cast<float>(g[5])),
          "positive input passes dy through");
    check(std::isnan(static_cast<float>(a[4])) && std::isnan(static_cast<float>(g[4])), "propagate NaN input");
    check(cpu.zero_inplace(y) && cpu.zero_inplace(dx) && cpu.read(x, a) && cpu.read(dy, g) &&
          a[0] == T{-2} && a[3] == T{3} && g[1] == T{-3} && g[3] == T{-5}, "independent output storage");
}

void test_views(const CpuEngine& cpu) {
    const ReLU<float> relu;
    const auto s = take(Shape::create({2, 3}));
    const auto base = take(cpu.from_host<float>(s, std::array{1.f, -2.f, 3.f, -4.f, 5.f, 0.f}));
    const auto x = take(cpu.slice_view(base, 1, 2, 3, -1));
    const auto col = take(cpu.from_host<float>(take(Shape::create({2, 1})), std::array{2.f, -3.f}));
    const auto dy = take(cpu.broadcast_view(col, s));
    const auto y = take(relu.forward(cpu, x));
    const auto dx = take(relu.backward(cpu, x, dy));
    std::array<float, 6> values{};
    check(y.layout().is_contiguous() && cpu.read(y, values) && values == std::array{3.f, 0.f, 1.f, 0.f, 5.f, 0.f},
          "forward with negative stride");
    check(dx.layout().is_contiguous() && cpu.read(dx, values) && values == std::array{2.f, 0.f, 2.f, 0.f, -3.f, 0.f},
          "backward with reversed input and broadcast dy");
}

void test_gradient(const CpuEngine& cpu) {
    const ReLU<double> relu;
    const auto s = take(Shape::create({1, 2}));
    constexpr std::array input{-1., 2.};
    constexpr std::array upstream{3., -2.};
    const auto x = take(cpu.from_host<double>(s, input));
    const auto dy = take(cpu.from_host<double>(s, upstream));
    std::array<double, 2> g{};
    check(cpu.read(take(relu.backward(cpu, x, dy)), g).has_value(), "read analytic gradient");
    const auto objective = [&](std::size_t i, double delta) {
        auto values = input;
        values[i] += delta;
        const auto perturbed = take(cpu.from_host<double>(s, values));
        std::array<double, 2> a{};
        check(cpu.read(take(relu.forward(cpu, perturbed)), a).has_value(), "read perturbed output");
        return upstream[0] * a[0] + upstream[1] * a[1];
    };
    constexpr double h = 1e-5;
    for (std::size_t i = 0; i < g.size(); ++i) {
        const double numerical = (objective(i, h) - objective(i, -h)) / (2 * h);
        check(std::abs(numerical - g[i]) < 1e-8, "ReLU gradient away from zero");
    }
}

void test_inputs(const CpuEngine& cpu) {
    const ReLU<float> relu;
    for (const auto& s : {take(Shape::create({2, 0})), take(Shape::create({0, 3}))}) {
        const auto x = take(cpu.zeros<float>(s));
        const auto y = take(relu.forward(cpu, x));
        const auto dx = take(relu.backward(cpu, x, x));
        check(y.layout().shape() == s && dx.layout().shape() == s, "preserve empty matrices");
    }
    const auto s = take(Shape::create({2, 2}));
    const auto x = take(cpu.zeros<float>(s));
    const auto wrong = take(cpu.zeros<float>(take(Shape::create({1, 4}))));
    const auto mismatch = relu.backward(cpu, x, wrong);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "require matching shapes");
    const auto reject = [&](const auto& bad, EngineErrorCode code) {
        const auto y = relu.forward(cpu, bad);
        const auto dx = relu.backward(cpu, bad, x);
        const auto grad = relu.backward(cpu, x, bad);
        check(!y && !dx && !grad && y.error().code == code && dx.error().code == code && grad.error().code == code,
              "validate both operands");
        if (code == EngineErrorCode::layout_error) {
            check(y.error().layout == LayoutError::rank_mismatch && dx.error().layout == y.error().layout &&
                  grad.error().layout == y.error().layout, "preserve rank mismatch");
        }
    };
    reject(take(cpu.zeros<float>(take(Shape::create({4})))), EngineErrorCode::layout_error);
    const auto other = take(CpuEngine::create());
    reject(take(other.zeros<float>(s)), EngineErrorCode::device_mismatch);
    auto source = x;
    const auto moved = std::move(source);
    check(moved.valid(), "move tensor");
    reject(source, EngineErrorCode::invalid_tensor);
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_basic<float>(cpu);
    test_basic<double>(cpu);
    test_basic<f16>(cpu);
    test_views(cpu);
    test_gradient(cpu);
    test_inputs(cpu);
}
