#include <neuralforge/nn/linear.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::EngineErrorCode;
using neuralforge::EngineResult;
using neuralforge::LayoutError;
using neuralforge::Linear;
using neuralforge::LinearGradients;
using neuralforge::Shape;
using neuralforge::Tensor;
using neuralforge::TrainingValue;
using neuralforge::f16;

static_assert(TrainingValue<float> && TrainingValue<double> && TrainingValue<f16>);
static_assert(!TrainingValue<int> && !TrainingValue<const float> && !TrainingValue<volatile double>);
static_assert(!std::is_constructible_v<Linear<float>, Tensor<float>, Tensor<float>>);
static_assert(!std::is_nothrow_copy_assignable_v<Linear<float>>);
static_assert(std::is_nothrow_move_assignable_v<Linear<float>>);
static_assert(!std::is_nothrow_copy_assignable_v<LinearGradients<float>>);
static_assert(std::is_nothrow_move_assignable_v<LinearGradients<float>>);

// 仅实现带偏置的乘法，确保融合路径不依赖分步原语或 ReLU。
struct BiasOnly {
    const CpuEngine& cpu;
    EngineResult<Tensor<float>> matmul_bias(const Tensor<float>& weight, const Tensor<float>& input, const Tensor<float>& bias) const;
};

EngineResult<Tensor<float>> BiasOnly::matmul_bias(const Tensor<float>& weight, const Tensor<float>& input, const Tensor<float>& bias) const {
    auto product = cpu.matmul(weight, input);
    if (!product) {
        return product;
    }
    return cpu.add_column_bias(*product, bias);
}

template<typename E>
concept HasForwardReLU = requires(const E& engine, const Linear<float>& layer, const Tensor<float>& x) {
    layer.forward_relu(engine, x);
};

static_assert(!HasForwardReLU<CpuEngine> && !HasForwardReLU<BiasOnly>);

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename Error>
T take(std::expected<T, Error> result) {
    check(result.has_value(), "expected a successful operation");
    return std::move(*result);
}

Shape shape(std::size_t rows, std::size_t cols) {
    return take(Shape::create({rows, cols}));
}

template<typename T, std::size_t N>
void check_values(const CpuEngine& cpu, const Tensor<T>& tensor, const std::array<T, N>& expected, const char* message) {
    std::array<T, N> actual{};
    check(cpu.read(tensor, actual) && actual == expected, message);
}

template<TrainingValue T>
void test_rectangular_layer(const CpuEngine& cpu) {
    auto w = take(cpu.from_host<T>(shape(2, 3), std::array<T, 6>{1, 2, 0, -1, 0, 3}));
    auto b = take(cpu.from_host<T>(shape(2, 1), std::array<T, 2>{1, -2}));
    const auto layer = take(Linear<T>::create(cpu, w, b));

    // Reverse and transpose to obtain X = [[1, 2], [3, 4], [5, 6]] with a negative stride.
    auto base = take(cpu.from_host<T>(shape(2, 3), std::array<T, 6>{2, 4, 6, 1, 3, 5}));
    auto x = take(cpu.transpose_view(take(cpu.slice_view(base, 0, 1, 2, -1))));
    auto dy = take(cpu.from_host<T>(shape(2, 2), std::array<T, 4>{1, 2, 3, 4}));
    auto y = take(layer.forward(cpu, x));
    auto grad = take(layer.backward(cpu, x, dy));
    check(y.layout().shape() == dy.layout().shape() && grad.dx.layout().shape() == x.layout().shape()
          && grad.dw.layout().shape() == shape(2, 3) && grad.db.layout().shape() == shape(2, 1),
          "rectangular layer preserves output and gradient shapes");
    check_values(cpu, y, std::array<T, 4>{8, 11, 12, 14}, "forward with column bias");
    check_values(cpu, grad.dx, std::array<T, 6>{-2, -2, 2, 4, 9, 12}, "input gradient");
    check_values(cpu, grad.dw, std::array<T, 6>{5, 11, 17, 11, 25, 39}, "weight gradient");
    check_values(cpu, grad.db, std::array<T, 2>{3, 7}, "bias gradient sums both samples");
    const auto [dw, db] = take(layer.backward_parameters(cpu, x, dy));
    check_values(cpu, dw, std::array<T, 6>{5, 11, 17, 11, 25, 39}, "weight gradient without dx");
    check_values(cpu, db, std::array<T, 2>{3, 7}, "bias gradient without dx");

    const auto rows = take(cpu.transpose_view(x));
    const auto projected = take(layer.forward_rows(cpu, rows));
    const auto gradient = take(layer.backward_rows(cpu, rows, take(cpu.transpose_view(dy))));
    check(projected.layout().is_contiguous() && gradient.dx.layout().is_contiguous()
          && gradient.dx.layout().shape() == rows.layout().shape(), "row projections preserve contiguous token features");
    check_values(cpu, projected, std::array<T, 4>{8, 12, 11, 14}, "forward with row bias");
    check_values(cpu, gradient.dx, std::array<T, 6>{-2, 2, 9, -2, 4, 12}, "row input gradient");
    check_values(cpu, gradient.dw, std::array<T, 6>{5, 11, 17, 11, 25, 39}, "row weight gradient");
    check_values(cpu, gradient.db, std::array<T, 2>{3, 7}, "row bias gradient");
    const auto invalid = layer.backward_rows(cpu, rows, rows);
    check(!invalid && invalid.error().code == EngineErrorCode::shape_mismatch, "reject the wrong output width");

    auto empty = take(cpu.zeros<T>(shape(3, 0)));
    auto empty_y = take(layer.forward(cpu, empty));
    auto empty_grad = take(layer.backward(cpu, empty, empty_y));
    check(empty_y.layout().shape() == shape(2, 0) && empty_grad.dx.layout().shape() == shape(3, 0),
          "zero batch preserves feature counts");
    check_values(cpu, empty_grad.dw, std::array<T, 6>{}, "zero batch weight gradient");
    check_values(cpu, empty_grad.db, std::array<T, 2>{}, "zero batch bias gradient");
}

void test_fused_bias(const CpuEngine& cpu) {
    const auto w = take(cpu.from_host<float>(shape(1, 2), std::array{2.f, -1.f}));
    const auto b = take(cpu.from_host<float>(shape(1, 1), std::array{3.f}));
    const auto layer = take(Linear<float>::create(cpu, w, b));
    const auto x = take(cpu.from_host<float>(shape(2, 2), std::array{-2.f, 3.f, 1.f, 4.f}));
    const BiasOnly engine{cpu};
    check_values(cpu, take(layer.forward(engine, x)), std::array{-2.f, 5.f}, "fused bias preserves signed output");
    const auto invalid = layer.forward(engine, b);
    check(!invalid && invalid.error().code == EngineErrorCode::shape_mismatch, "propagate fused affine errors");
}

void test_assignment(const CpuEngine& cpu) {
    const auto source = take(Linear<float>::create(cpu,
        take(cpu.from_host<float>(shape(1, 2), std::array{2.f, 3.f})),
        take(cpu.from_host<float>(shape(1, 1), std::array{4.f}))));
    auto layer = take(Linear<float>::create(cpu, take(cpu.zeros<float>(shape(2, 1))),
                                          take(cpu.zeros<float>(shape(2, 1)))));
    auto zero = take(cpu.zeros<float>(shape(1, 1)));
    auto x = take(cpu.from_host<float>(shape(2, 1), std::array{5.f, 6.f}));
    auto grad = take(layer.backward(cpu, zero, x));
    layer = source;
    check_values(cpu, take(layer.forward(cpu, x)), std::array{32.f}, "assignment replaces both weight and bias");
    auto dy = take(cpu.from_host<float>(shape(1, 1), std::array{2.f}));
    const auto updated = take(layer.backward(cpu, x, dy));
    grad = updated;
    check_values(cpu, grad.dx, std::array{4.f, 6.f}, "assignment replaces input gradient");
    check_values(cpu, grad.dw, std::array{10.f, 12.f}, "assignment replaces weight gradient");
    check_values(cpu, grad.db, std::array{2.f}, "assignment replaces bias gradient");
}

void test_creation(const CpuEngine& cpu) {
    const auto w = take(cpu.zeros<float>(shape(2, 3)));
    auto b = take(cpu.zeros<float>(shape(2, 1)));
    const auto scalar = take(cpu.zeros<float>(Shape{}));
    const auto other = take(CpuEngine::create());

    auto wrong_rows = Linear<float>::create(cpu, w, take(cpu.zeros<float>(shape(3, 1))));
    auto wrong_cols = Linear<float>::create(cpu, w, take(cpu.zeros<float>(shape(2, 2))));
    check(!wrong_rows && wrong_rows.error().code == EngineErrorCode::shape_mismatch &&
          !wrong_cols && wrong_cols.error().code == EngineErrorCode::shape_mismatch,
          "bias must have one column and match the weight rows");
    auto bad_weight = Linear<float>::create(cpu, scalar, b);
    auto bad_bias = Linear<float>::create(cpu, w, scalar);
    check(!bad_weight && bad_weight.error().layout == LayoutError::rank_mismatch &&
          !bad_bias && bad_bias.error().layout == LayoutError::rank_mismatch,
          "reject non-matrix parameters before accessing their dimensions");
    auto foreign_w = Linear<float>::create(cpu, take(other.zeros<float>(shape(2, 3))), b);
    auto foreign_b = Linear<float>::create(cpu, w, take(other.zeros<float>(shape(2, 1))));
    check(!foreign_w && foreign_w.error().code == EngineErrorCode::device_mismatch &&
          !foreign_b && foreign_b.error().code == EngineErrorCode::device_mismatch,
          "both parameters must belong to the requested context");
    auto moved = std::move(b);
    auto invalid = Linear<float>::create(cpu, w, b);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_tensor, "reject moved-from bias");
    const auto shared = cpu;
    check(Linear<float>::create(shared, w, moved).has_value(), "an engine copy shares the same context");
}

void test_errors(const CpuEngine& cpu) {
    const auto layer = take(Linear<float>::create(cpu, take(cpu.zeros<float>(shape(2, 2))),
                                                 take(cpu.zeros<float>(shape(2, 1)))));
    auto dy = take(cpu.zeros<float>(shape(2, 4)));
    auto wrong_features = take(cpu.zeros<float>(shape(3, 4)));
    const auto check_backward_error = [&](const auto& input, const auto& gradient) {
        const auto full = layer.backward(cpu, input, gradient);
        const auto params = layer.backward_parameters(cpu, input, gradient);
        check(!full && !params && full.error().code == params.error().code && full.error().layout == params.error().layout,
              "backward paths reject invalid operands identically");
        return full.error();
    };
    auto y = layer.forward(cpu, wrong_features);
    check(!y && y.error().code == EngineErrorCode::shape_mismatch
          && check_backward_error(wrong_features, dy).code == EngineErrorCode::shape_mismatch,
          "square weights still require the correct input feature count");
    check(check_backward_error(dy, take(cpu.zeros<float>(shape(2, 3)))).code == EngineErrorCode::shape_mismatch,
          "upstream gradient must match the input batch");
    check(check_backward_error(dy, wrong_features).code == EngineErrorCode::shape_mismatch,
          "upstream gradient must match the output features");
    auto scalar = take(cpu.zeros<float>(Shape{}));
    check(check_backward_error(scalar, dy).layout == LayoutError::rank_mismatch &&
          check_backward_error(dy, scalar).layout == LayoutError::rank_mismatch, "check both ranks before indexing");

    // This view stores only one scalar. Computing dX first would overflow its element count.
    const auto huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
    const auto oversized_dy = take(cpu.broadcast_view(scalar, shape(1, huge)));
    const auto single = take(Linear<float>::create(cpu, take(cpu.zeros<float>(shape(1, 2))),
                                                  take(cpu.zeros<float>(shape(1, 1)))));
    auto oversized_batch = single.backward(cpu, dy, oversized_dy);
    check(!oversized_batch && oversized_batch.error().code == EngineErrorCode::shape_mismatch,
          "reject an oversized mismatched batch before computing dX");
    auto other = take(CpuEngine::create());
    const auto foreign = take(other.zeros<float>(shape(2, 4)));
    check(check_backward_error(foreign, dy).code == EngineErrorCode::device_mismatch,
          "propagate input context mismatch");
    check(check_backward_error(dy, foreign).code == EngineErrorCode::device_mismatch,
          "propagate gradient context mismatch");
    const auto wrong_engine = layer.backward_parameters(other, foreign, foreign);
    check(!wrong_engine && wrong_engine.error().code == EngineErrorCode::device_mismatch,
          "check the weight context even without computing dx");
}

void test_finite_differences(const CpuEngine& cpu) {
    auto w = take(cpu.from_host<double>(shape(2, 3), std::array{0.3, -1., 0.5, 0.7, -0.3, 4.}));
    auto b = take(cpu.from_host<double>(shape(2, 1), std::array{3., -0.25}));
    auto x = take(cpu.from_host<double>(shape(3, 4),
        std::array{1., 2., -3., 4., 5., -6., -7., 2., 1., -4., -6., 3.}));
    const std::array g{-0.5, 1., -2., 0.75, 0.125, 1., 2., -1.};
    auto dy = take(cpu.from_host<double>(shape(2, 4), g));
    const auto layer = take(Linear<double>::create(cpu, w, b));
    auto objective = [&] {
        std::array<double, 8> y{};
        check(cpu.read(take(layer.forward(cpu, x)), y).has_value(), "read forward output");
        double loss = 0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            loss += y[i] * g[i];
        }
        return loss;
    };

    // The layer shares w and b, so writes through these handles perturb the same parameters.
    auto grad = take(layer.backward(cpu, x, dy));
    auto verify = [&](Tensor<double>& tensor, const Tensor<double>& derivative) {
        std::vector<double> values(tensor.layout().shape().numel());
        std::vector<double> analytic(values.size());
        check(cpu.read(tensor, values) && cpu.read(derivative, analytic), "read gradient pair");
        constexpr double step = 1e-5;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double original = values[i];
            values[i] = original + step;
            check(cpu.write(tensor, values).has_value(), "positive perturbation");
            const double plus = objective();
            values[i] = original - step;
            check(cpu.write(tensor, values).has_value(), "negative perturbation");
            const double minus = objective();
            values[i] = original;
            const double numeric = (plus - minus) / (2 * step);
            check(std::abs(numeric - analytic[i]) <= 1e-8 * (1 + std::abs(analytic[i])),
                  "linear gradient matches central difference");
        }
        check(cpu.write(tensor, values).has_value(), "restore original data");
    };
    verify(x, grad.dx);
    verify(w, grad.dw);
    verify(b, grad.db);
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_rectangular_layer<float>(cpu);
    test_rectangular_layer<double>(cpu);
    test_rectangular_layer<f16>(cpu);
    test_fused_bias(cpu);
    test_creation(cpu);
    test_assignment(cpu);
    test_errors(cpu);
    test_finite_differences(cpu);
}
