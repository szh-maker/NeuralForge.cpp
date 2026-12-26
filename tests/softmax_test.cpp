#include <neuralforge/nn/softmax.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {
using namespace neuralforge;

static_assert(std::is_empty_v<Softmax<float>>);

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

Shape matrix(std::size_t classes, std::size_t batch) {
    return take(Shape::create({classes, batch}));
}

template<std::size_t N, TrainingValue T>
std::array<T, N> read(const CpuEngine& cpu, const Tensor<T>& tensor) {
    std::array<T, N> values{};
    check(cpu.read(tensor, values).has_value(), "read tensor");
    return values;
}

template<TrainingValue T>
void test_columns(const CpuEngine& cpu) {
    const Softmax<T> softmax;
    const auto s = matrix(3, 3);
    const std::array<T, 9> logits{1000, -1000, 0, 1001, -999, 0, 999, -1001, 0};
    const auto x = take(cpu.from_host<T>(s, logits));
    const auto row = take(cpu.from_host<T>(matrix(1, 3), std::array<T, 3>{2, -3, 1}));
    const auto dy = take(cpu.broadcast_view(row, s));
    const auto dx = take(softmax.backward(cpu, x, dy));
    const auto y = take(softmax.forward(cpu, x));
    check(y.layout().shape() == s && dx.layout().shape() == s, "preserve class and batch axes");
    const auto p = read<9>(cpu, y);
    const auto g = read<9>(cpu, dx);
    constexpr double tolerance = std::is_same_v<T, f16> ? 5e-4 : std::is_same_v<T, float> ? 5e-7 : 1e-13;
    const std::array weights{1., std::exp(1.), std::exp(-1.)};
    const double total = std::accumulate(weights.begin(), weights.end(), 0.);
    for (std::size_t col = 0; col < 3; ++col) {
        double sum = 0.;
        for (std::size_t cls = 0; cls < 3; ++cls) {
            const auto i = cls * 3 + col;
            const double expected = col == 2 ? 1. / 3 : weights[cls] / total;
            const auto prob = static_cast<accumulator_t<T>>(p[i]);
            check(std::abs(prob - expected) < tolerance, "large shifts preserve column probabilities");
            check(std::abs(static_cast<accumulator_t<T>>(g[i])) < tolerance, "constant upstream gradient cancels");
            sum += prob;
        }
        check(std::abs(sum - 1.) < tolerance, "each column sums to one");
    }
}

void test_f16_accumulation(const CpuEngine& cpu) {
    // A half-precision sum would lose the small terms after the first large contribution.
    const auto s = matrix(4096, 1);
    const auto x = take(cpu.zeros<f16>(s));
    std::array<f16, 4096> upstream;
    upstream.fill(f16{1});
    upstream[0] = f16{4096};
    const auto dy = take(cpu.from_host<f16>(s, upstream));
    const Softmax<f16> softmax;
    const auto p = read<4096>(cpu, take(softmax.forward(cpu, x)));
    const auto g = read<4096>(cpu, take(softmax.backward(cpu, x, dy)));
    constexpr float mean = (4096.f + 4095.f) / 4096.f;
    check(p[0] == f16{1.f / 4096} && g[1] == f16{(1.f - mean) / 4096}, "float reductions for f16");

    // 输出概率会舍入为零，但乘以上游梯度后仍能用 f16 表示。
    const auto pair = matrix(2, 1);
    const auto logits = take(cpu.from_host<f16>(pair, std::array<f16, 2>{0, -18}));
    const auto grad = take(cpu.from_host<f16>(pair, std::array<f16, 2>{0, 60000}));
    const auto probabilities = read<2>(cpu, take(softmax.forward(cpu, logits)));
    const auto dx = read<2>(cpu, take(softmax.backward(cpu, logits, grad)));
    const double small = 1. / (1. + std::exp(18.));
    const auto expected = static_cast<float>(60000 * small * (1 - small));
    check(probabilities[1] == f16{} && dx[0] == f16{-expected} && dx[1] == f16{expected},
          "use unrounded probabilities in backward");
}

void test_views(const CpuEngine& cpu) {
    const Softmax<double> softmax;
    const auto s = matrix(2, 3);
    const std::array logits{0., 0., 0., std::log(3.), std::log(2.), 0.};
    const auto base = take(cpu.from_host<double>(s, logits));
    const auto x = take(cpu.slice_view(base, 0, 1, 2, -1));
    const auto column = take(cpu.from_host<double>(matrix(2, 1), std::array{3., -1.}));
    const auto dy = take(cpu.broadcast_view(column, s));
    auto y = take(softmax.forward(cpu, x));
    auto dx = take(softmax.backward(cpu, x, dy));
    check(y.layout().is_contiguous() && dx.layout().is_contiguous(), "contiguous outputs from strided inputs");
    const auto p = read<6>(cpu, y);
    check(cpu.zero_inplace(y).has_value(), "clear probabilities independently");
    const auto g = read<6>(cpu, dx);
    constexpr std::array first{0.75, 2. / 3, 0.5};
    for (std::size_t j = 0; j < 3; ++j) {
        const double grad = 4 * first[j] * (1 - first[j]);
        check(std::abs(p[j] - first[j]) < 1e-14 && std::abs(p[j + 3] - (1 - first[j])) < 1e-14,
              "negative class stride");
        check(std::abs(g[j] - grad) < 1e-14 && std::abs(g[j + 3] + grad) < 1e-14, "broadcast upstream gradient");
    }
    check(cpu.zero_inplace(dx) && read<6>(cpu, base) == logits && read<2>(cpu, column) == std::array{3., -1.},
          "both outputs own independent storage");
}

void test_gradient(const CpuEngine& cpu) {
    const Softmax<double> softmax;
    const auto s = matrix(3, 2);
    constexpr std::array logits{0.1, -1.5, 2., 0., -0.75, 1.};
    constexpr std::array upstream{3., 2., -1., 0., 0.25, -2.};
    const auto x = take(cpu.from_host<double>(s, logits));
    const auto dy = take(cpu.from_host<double>(s, upstream));
    const auto g = read<6>(cpu, take(softmax.backward(cpu, x, dy)));
    const auto objective = [&](std::size_t i, double delta) {
        auto values = logits;
        values[i] += delta;
        const auto perturbed = take(cpu.from_host<double>(s, values));
        const auto p = read<6>(cpu, take(softmax.forward(cpu, perturbed)));
        return std::inner_product(p.begin(), p.end(), upstream.begin(), 0.);
    };
    constexpr double h = 1e-5;
    for (std::size_t i = 0; i < g.size(); ++i) {
        const double numerical = (objective(i, h) - objective(i, -h)) / (2 * h);
        check(std::abs(numerical - g[i]) < 1e-8, "finite differences of the weighted probabilities");
    }
}

void test_extreme_gradients(const CpuEngine& cpu) {
    const Softmax<double> softmax;
    constexpr auto limit = std::numeric_limits<double>::max();
    const auto s = matrix(2, 2);
    const auto x = take(cpu.from_host<double>(s, std::array{-40., 0., 0., -std::log(3.)}));
    const auto dy = take(cpu.from_host<double>(s, std::array{0., limit, 1e20, -limit}));
    const auto g = read<4>(cpu, take(softmax.backward(cpu, x, dy)));
    // 二分类时两个梯度互为相反数，绝对值是 p0 * p1 * |dy0 - dy1|。
    const auto small = 1. / (1. + std::exp(40.));
    const auto magnitude = 1e20 * small * (1. - small);
    check(std::abs(g[0] + magnitude) < 1e-11 && std::abs(g[2] - magnitude) < 1e-11,
          "retain the dominant class gradient when its probability rounds to one");
    check(std::abs(g[1] / limit - 0.375) < 1e-14 && std::abs(g[3] / limit + 0.375) < 1e-14,
          "avoid overflow when finite upstream gradients have opposite signs");

    // exp(-750) 已下溢，但和上游梯度相乘后的两项仍可用 double 表示。
    const auto pair = matrix(2, 1);
    const auto logits = take(cpu.from_host<double>(pair, std::array{0., -750.}));
    const auto grad = take(cpu.from_host<double>(pair, std::array{0., limit}));
    const auto dx = read<2>(cpu, take(softmax.backward(cpu, logits, grad)));
    constexpr double expected = 3.418646003509913e-18;
    check(std::abs(dx[0] / expected + 1) < 1e-14 && std::abs(dx[1] / expected - 1) < 1e-14,
          "recover double gradients when a probability underflows before multiplication");
}

void test_nonfinite(const CpuEngine& cpu) {
    const Softmax<float> softmax;
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    const auto s = matrix(2, 4);
    const auto x = take(cpu.from_host<float>(s, std::array{nan, 0.f, -inf, -inf, 1.f, inf, -inf, 3.f}));
    const auto dy = take(cpu.from_host<float>(s, std::array<float, 8>{1, 2, 3, 4, 5, 6, 7, 8}));
    const auto p = read<8>(cpu, take(softmax.forward(cpu, x)));
    const auto g = read<8>(cpu, take(softmax.backward(cpu, x, dy)));
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (i % 4 != 3) {
            check(std::isnan(p[i]) && std::isnan(g[i]), "invalid logits affect their whole column only");
        }
    }
    check(p[3] == 0 && p[7] == 1 && g[3] == 0 && g[7] == 0, "finite logits coexist with negative infinity");
}

void test_inputs(const CpuEngine& cpu) {
    const Softmax<float> softmax;
    const auto single = take(cpu.from_host<float>(matrix(1, 2), std::array{1e30f, -1e30f}));
    check(read<2>(cpu, take(softmax.forward(cpu, single))) == std::array{1.f, 1.f} &&
          read<2>(cpu, take(softmax.backward(cpu, single, single))) == std::array{0.f, 0.f},
          "one class has unit probability and zero derivative");
    const auto empty = take(cpu.zeros<float>(matrix(3, 0)));
    const auto output = take(softmax.forward(cpu, empty));
    const auto gradient = take(softmax.backward(cpu, empty, empty));
    check(output.layout().shape() == matrix(3, 0) && gradient.layout().shape() == matrix(3, 0), "empty batch");
    for (const auto& s : {matrix(0, 3), matrix(0, 0)}) {
        const auto x = take(cpu.zeros<float>(s));
        const auto y = softmax.forward(cpu, x);
        const auto g = softmax.backward(cpu, x, x);
        check(!y && !g && y.error().code == EngineErrorCode::empty_reduction && g.error().code == y.error().code,
              "reject zero classes even for an empty batch");
    }
    const auto x = take(cpu.zeros<float>(matrix(2, 2)));
    const auto mismatch = softmax.backward(cpu, x, take(cpu.zeros<float>(matrix(1, 4))));
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "require the same gradient shape");
    const auto reject = [&](const auto& bad, EngineErrorCode code) {
        const auto y = softmax.forward(cpu, bad);
        const auto dx = softmax.backward(cpu, bad, x);
        const auto grad = softmax.backward(cpu, x, bad);
        check(!y && !dx && !grad && y.error().code == code && dx.error().code == code && grad.error().code == code,
              "validate both operands");
        if (code == EngineErrorCode::layout_error) {
            check(y.error().layout == LayoutError::rank_mismatch && dx.error().layout == y.error().layout &&
                  grad.error().layout == y.error().layout, "preserve rank mismatch");
        }
    };
    reject(take(cpu.zeros<float>(take(Shape::create({4})))), EngineErrorCode::layout_error);
    const auto other = take(CpuEngine::create());
    reject(take(other.zeros<float>(matrix(2, 2))), EngineErrorCode::device_mismatch);
    auto moved = x;
    const auto retained = std::move(moved);
    reject(moved, EngineErrorCode::invalid_tensor);
    auto invalid = cpu;
    const auto retained_engine = std::move(invalid);
    const auto y = softmax.forward(invalid, retained);
    const auto dx = softmax.backward(invalid, retained, x);
    check(retained_engine.valid() && !y && !dx && y.error().code == EngineErrorCode::invalid_engine &&
          dx.error().code == EngineErrorCode::invalid_engine, "reject a moved-from engine");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_columns<float>(cpu);
    test_columns<double>(cpu);
    test_columns<f16>(cpu);
    test_f16_accumulation(cpu);
    test_views(cpu);
    test_gradient(cpu);
    test_extreme_gradients(cpu);
    test_nonfinite(cpu);
    test_inputs(cpu);
}
