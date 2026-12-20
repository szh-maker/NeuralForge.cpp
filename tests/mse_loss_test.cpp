#include <neuralforge/nn/mse_loss.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <type_traits>
#include <utility>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/cpu_engine.h>

namespace {
using namespace neuralforge;

static_assert(std::is_empty_v<MSELoss<float>>);
static_assert(std::is_same_v<MSELoss<f16>::scalar_type, float>);
static_assert(std::is_same_v<MSELoss<double>::scalar_type, double>);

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

Shape matrix(std::size_t r, std::size_t c) {
    return take(Shape::create({r, c}));
}

template<TrainingValue T>
void test_basic(const CpuEngine& cpu) {
    const MSELoss<T> loss;
    const auto s = matrix(2, 2);
    const auto p = take(cpu.from_host<T>(s, std::array<T, 4>{1, 2, 3, 4}));
    const auto y = take(cpu.from_host<T>(s, std::array<T, 4>{1, 0, 2, 5}));
    auto dy = take(loss.backward(cpu, p, y));
    std::array<T, 4> a{};
    check(dy.layout().shape() == s && dy.layout().is_contiguous(), "gradient shape and layout");
    check(cpu.read(dy, a) && a == std::array<T, 4>{0, 1, 0.5, -0.5}, "backward without forward");
    check(take(loss.forward(cpu, p, y)) == 1.5, "mean over all elements");
    check(cpu.zero_inplace(dy).has_value() && take(loss.forward(cpu, p, y)) == 1.5, "independent output storage");
    auto zero = take(loss.backward(cpu, p, p));
    check(take(loss.forward(cpu, p, p)) == 0 && cpu.read(zero, a) && a == std::array<T, 4>{}, "equal inputs");
}

void test_views(const CpuEngine& cpu) {
    const MSELoss<double> loss;
    const auto base = take(cpu.from_host<double>(matrix(2, 2), std::array{2., 4., 1., 3.}));
    const auto reverse = take(cpu.slice_view(base, 0, 1, 2, -1));
    const auto p = take(cpu.transpose_view(reverse));  // [[1,2],[3,4]]
    const auto column = take(cpu.from_host<double>(matrix(2, 1), std::array{1., 2.}));
    const auto y = take(cpu.broadcast_view(column, matrix(2, 2)));
    const auto dy = take(loss.backward(cpu, p, y));
    std::array<double, 4> g{};
    check(take(loss.forward(cpu, p, y)) == 1.5 && cpu.read(dy, g) &&
          g == std::array{0., 0.5, 0.5, 1.}, "transpose, negative stride and broadcast");
}

void test_gradient(const CpuEngine& cpu) {
    const MSELoss<double> loss;
    const auto s = matrix(2, 3);
    auto a = std::array{1., -2., 0.25, 0., 3., -0.75};
    auto p = take(cpu.from_host<double>(s, a));
    const auto y = take(cpu.from_host<double>(s, std::array{2., 3., 1., 0., -1., -2.}));
    const auto dy = take(loss.backward(cpu, p, y));
    std::array<double, 6> g{};
    check(cpu.read(dy, g).has_value(), "read analytic gradient");
    constexpr double h = 1e-5;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto old = a[i];
        a[i] = old + h;
        check(cpu.write(p, a).has_value(), "positive perturbation");
        const double plus = take(loss.forward(cpu, p, y));
        a[i] = old - h;
        check(cpu.write(p, a).has_value(), "negative perturbation");
        const double minus = take(loss.forward(cpu, p, y));
        a[i] = old;
        check(std::abs((plus - minus) / (2 * h) - g[i]) < 1e-8, "finite differences");
    }
}

void test_f16(const CpuEngine& cpu) {
    const auto s = matrix(1, 4);
    const auto p = take(cpu.from_host<f16>(s, std::array<f16, 4>{40000, 0, 0, 0}));
    const auto y = take(cpu.from_host<f16>(s, std::array<f16, 4>{-40000, 0, 0, 0}));
    const MSELoss<f16> loss;
    const auto dy = take(loss.backward(cpu, p, y));
    std::array<f16, 4> g{};
    check(take(loss.forward(cpu, p, y)) == 1.6e9f && cpu.read(dy, g) && g[0] == f16{40000},
          "promote to float before subtraction");
}

template<TrainingValue T>
void test_accumulation(const CpuEngine& cpu) {
    // At 4096^2 = 2^24, adding one at a time in float loses all 4095 remaining terms.
    std::array<T, 4096> values;
    values.fill(T{1});
    values[0] = T{4096};
    const auto s = matrix(1, values.size());
    const auto p = take(cpu.from_host<T>(s, values));
    const auto y = take(cpu.zeros<T>(s));
    const auto mean = take(MSELoss<T>{}.forward(cpu, p, y));
    constexpr double expected = (4096. * 4096. + 4095.) / 4096.;
    check(std::abs(mean - expected) < 1e-3, "retain small squares after a large first term");
}

template<typename T>
void test_finite_mean(const CpuEngine& cpu, T x) {
    // The sum exceeds T's range, but each mean is representable.
    const auto s = matrix(1, 4);
    const auto y = take(cpu.zeros<T>(s));
    const auto check_mean = [&](std::array<T, 4> values, T expected, const char* name) {
        const auto p = take(cpu.from_host<T>(s, values));
        const auto mean = take(MSELoss<T>{}.forward(cpu, p, y));
        check(std::isfinite(mean) && std::abs(mean / expected - 1) <= 4 * std::numeric_limits<T>::epsilon(), name);
    };
    const T square = x * x;
    check_mean({x, x, x, x}, square, "finite mean when the sum of squares overflows");
    check_mean({2 * x, 0, 0, 0}, square, "finite mean when a single square overflows");
    check_mean({2 * x, x / 4, 0, 0}, square + square / 64, "combine large and ordinary squares");
}

template<TrainingValue T>
void test_finite_gradient(const CpuEngine& cpu) {
    constexpr T max = std::numeric_limits<T>::max();
    const auto s = matrix(1, 4);
    const auto p = take(cpu.from_host<T>(s, std::array<T, 4>{max, -max, 1, 2}));
    const auto y = take(cpu.from_host<T>(s, std::array<T, 4>{-max, max, 2, 1}));
    const auto gradient = take(MSELoss<T>{}.backward(cpu, p, y));
    std::array<T, 4> actual{};
    check(cpu.read(gradient, actual) && actual == std::array<T, 4>{max, -max, -0.5, 0.5},
          "finite gradient when the unscaled difference overflows");
}

void test_errors(const CpuEngine& cpu) {
    const MSELoss<float> loss;
    auto p = take(cpu.zeros<float>(matrix(2, 2)));
    const auto other = take(CpuEngine::create());
    const auto foreign = take(other.zeros<float>(matrix(2, 2)));
    const auto wrong = take(cpu.zeros<float>(matrix(1, 4)));
    const auto flat = take(cpu.zeros<float>(take(Shape::create({4}))));
    const auto check_rejected = [&](const auto& a, const auto& b, EngineErrorCode code) {
        auto value = loss.forward(cpu, a, b);
        auto dy = loss.backward(cpu, a, b);
        check(!value && !dy && value.error().code == code && dy.error().code == code, "error propagation");
        if (code == EngineErrorCode::layout_error) {
            check(value.error().layout == LayoutError::rank_mismatch &&
                  dy.error().layout == LayoutError::rank_mismatch, "rank mismatch");
        }
    };
    check_rejected(p, wrong, EngineErrorCode::shape_mismatch);
    check_rejected(p, flat, EngineErrorCode::layout_error);
    check_rejected(p, foreign, EngineErrorCode::device_mismatch);
    for (const auto& s : {matrix(2, 0), matrix(0, 3)}) {
        const auto empty = take(cpu.zeros<float>(s));
        check_rejected(empty, empty, EngineErrorCode::empty_reduction);
    }
    auto moved = std::move(p);
    check_rejected(p, moved, EngineErrorCode::invalid_tensor);
    check_rejected(moved, p, EngineErrorCode::invalid_tensor);
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_basic<float>(cpu);
    test_basic<double>(cpu);
    test_basic<f16>(cpu);
    test_views(cpu);
    test_gradient(cpu);
    test_f16(cpu);
    test_accumulation<float>(cpu);
    test_accumulation<f16>(cpu);
    test_finite_mean(cpu, 1e19f);
    test_finite_mean(cpu, 1e154);
    test_finite_gradient<float>(cpu);
    test_finite_gradient<double>(cpu);
    test_errors(cpu);
}
