#include <neuralforge/model/sequential.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/relu.h>

namespace {
using namespace neuralforge;

static_assert(std::is_same_v<Sequential<float>::Gradients, SequentialGradients<float>>);
static_assert(std::is_same_v<Sequential<float>::TrainingPass, SequentialTrainingPass<float>>);
static_assert(std::is_nothrow_move_constructible_v<SequentialTrainingPass<float>>);
static_assert(std::is_nothrow_move_assignable_v<SequentialTrainingPass<float>>);
static_assert(!std::is_copy_constructible_v<SequentialTrainingPass<float>>);
static_assert(!std::is_copy_assignable_v<SequentialTrainingPass<float>>);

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

Shape shape(std::size_t rows, std::size_t cols) {
    return take(Shape::create({rows, cols}));
}

template<typename T, std::size_t N>
void expect(const CpuEngine& cpu, const Tensor<T>& tensor, const Shape& s,
            const std::array<T, N>& values, const char* name) {
    std::array<T, N> actual{};
    check(tensor.layout().shape() == s && cpu.read(tensor, actual) && actual == values, name);
}

template<TrainingValue T>
Sequential<T> make_model(const CpuEngine& cpu, const Tensor<T>& w1, const Tensor<T>& b1,
                         const Tensor<T>& w2, const Tensor<T>& b2) {
    return take(Sequential<T>::create(cpu, take(Linear<T>::create(cpu, w1, b1)), ReLU<T>{},
                                      take(Linear<T>::create(cpu, w2, b2))));
}

template<TrainingValue T>
void test_training(const CpuEngine& cpu) {
    const auto w1 = take(cpu.from_host<T>(shape(3, 2), std::array<T, 6>{1, -1, 2, 1, -1, 1}));
    const auto b1 = take(cpu.from_host<T>(shape(3, 1), std::array<T, 3>{3, -1, -2}));
    auto w2 = take(cpu.from_host<T>(shape(2, 3), std::array<T, 6>{1, -2, 3, 1, 2, -2}));
    const auto b2 = take(cpu.from_host<T>(shape(2, 1), std::array<T, 2>{1, -3}));
    const auto model = make_model(cpu, w1, b1, w2, b2);
    const auto batch = shape(2, 2);
    const auto samples = take(cpu.from_host<T>(batch, std::array<T, 4>{1, 2, -2, 1}));
    const auto x = take(cpu.transpose_view(samples));
    const auto dy = take(cpu.from_host<T>(batch, std::array<T, 4>{2, -1, 1, 2}));

    // Hidden preactivations [[2, 0], [3, -4], [-1, 1]] exercise all three signs.
    const std::array<T, 4> expected{-3, 4, 5, -5};
    expect(cpu, take(model.forward(cpu, x)), batch, expected, "linear output preserves negative values");
    const auto first = take(model.forward_train(cpu, x));
    const auto second = take(model.forward_train(cpu, take(cpu.zeros<T>(batch))));
    expect(cpu, first.output, batch, expected, "first training output");
    expect(cpu, second.output, batch, std::array<T, 4>{4, 4, 0, 0}, "second training output");

    // The first pass must retain its own input, activations and derivative mask.
    const auto g = take(model.backward(cpu, first, dy));
    check(g.dparams.size() == 4, "two gradients per linear layer");
    expect(cpu, g.dx, batch, std::array<T, 4>{-1, 7, -5, -7}, "dx");
    expect(cpu, g.dparams[0], shape(3, 2), std::array<T, 6>{3, 6, -2, -4, 14, -7}, "dw1");
    expect(cpu, g.dparams[1], shape(3, 1), std::array<T, 3>{3, -2, -7}, "db1");
    expect(cpu, g.dparams[2], shape(2, 3), std::array<T, 6>{4, 6, -1, 2, 3, 2}, "dw2");
    expect(cpu, g.dparams[3], shape(2, 1), std::array<T, 2>{1, 3}, "db2");
    const auto next = take(model.backward(cpu, second, dy));
    check(next.dparams.size() == 4, "second pass gradient count");
    expect(cpu, next.dx, batch, std::array<T, 4>{3, 1, -3, -1}, "second mask");
    expect(cpu, next.dparams[0], shape(3, 2), std::array<T, 6>{}, "second input");
    expect(cpu, next.dparams[2], shape(2, 3), std::array<T, 6>{3, 0, 0, 9, 0, 0}, "second activations");

    check(cpu.zero_inplace(w2).has_value(), "update shared weights");
    expect(cpu, take(model.forward(cpu, x)), batch, std::array<T, 4>{1, 1, -3, -3}, "observe updated weights");
}

void test_gradient(const CpuEngine& cpu) {
    // 三个样本，所有 Z 距零点至少 0.5，中心差分不会跨过 ReLU 的折点。
    auto x = take(cpu.from_host<double>(shape(2, 3), std::array{1., -1., 2., 0., 2., -2.}));
    auto w1 = take(cpu.from_host<double>(shape(4, 2), std::array{1., 0., 0., 1., 1., -1., -1., -1.}));
    auto b1 = take(cpu.from_host<double>(shape(4, 1), std::array{-0.5, 0.5, 0.5, 0.5}));
    auto w2 = take(cpu.from_host<double>(shape(1, 4), std::array{0.2, -0.3, 0.1, 0.4}));
    auto b2 = take(cpu.from_host<double>(shape(1, 1), std::array{0.25}));
    const auto model = make_model(cpu, w1, b1, w2, b2);
    constexpr std::array upstream{-1., 2., 0.5};
    const auto dy = take(cpu.from_host<double>(shape(1, 3), upstream));
    const auto g = take(model.backward(cpu, take(model.forward_train(cpu, x)), dy));

    // L = <Y, dY> 使输出梯度恰好为给定的 dY，独立于具体损失函数。
    const auto objective = [&] {
        std::array<double, 3> y{};
        check(cpu.read(take(model.forward(cpu, x)), y).has_value(), "read perturbed output");
        return y[0] * upstream[0] + y[1] * upstream[1] + y[2] * upstream[2];
    };
    constexpr double h = 1e-5;
    double max_error = 0.;
    const auto verify = [&](Tensor<double>& value, const Tensor<double>& gradient, const char* name) {
        const auto n = value.layout().shape().numel();
        std::vector<double> data(n), analytic(n);
        check(cpu.read(value, data) && cpu.read(gradient, analytic), "read analytic gradient");
        for (std::size_t i = 0; i < n; ++i) {
            const auto original = data[i];
            data[i] = original + h;
            check(cpu.write(value, data).has_value(), "positive perturbation");
            const auto plus = objective();
            data[i] = original - h;
            check(cpu.write(value, data).has_value(), "negative perturbation");
            const auto minus = objective();
            data[i] = original;
            check(cpu.write(value, data).has_value(), "restore unperturbed value");
            const auto error = std::abs((plus - minus) / (2 * h) - analytic[i]);
            check(error < 1e-8, name);
            max_error = std::max(max_error, error);
        }
    };
    check(g.dparams.size() == 4, "numerical gradient count");
    verify(x, g.dx, "numerical dx");
    verify(w1, g.dparams[0], "numerical dw1");
    verify(b1, g.dparams[1], "numerical db1");
    verify(w2, g.dparams[2], "numerical dw2");
    verify(b2, g.dparams[3], "numerical db2");
    std::printf("Sequential gradient max absolute error %.12g\n", max_error);
}

void test_parameter_order(const CpuEngine& cpu) {
    // All parameters have the same shape. Only the values distinguish their positions.
    const auto s = shape(1, 1);
    const auto scalar = [&](float value) { return take(cpu.from_host<float>(s, std::array{value})); };
    const auto layer = [&](float w, float b) { return take(Linear<float>::create(cpu, scalar(w), scalar(b))); };
    const auto model = take(Sequential<float>::create(cpu, layer(2, 1), layer(-3, 4), layer(5, -6)));
    const auto params = take(model.make_parameters(cpu));
    const auto pass = take(model.forward_train(cpu, scalar(3)));
    const auto g = take(model.backward(cpu, pass, scalar(2)));
    // 3 -> 7 -> -17 -> -91, with upstream gradients 2 -> 10 -> -30 -> -60.
    expect(cpu, pass.output, s, std::array{-91.f}, "consecutive linear layers");
    expect(cpu, g.dx, s, std::array{-60.f}, "gradient through three linear layers");
    constexpr std::array values{2.f, 1.f, -3.f, 4.f, 5.f, -6.f};
    constexpr std::array gradients{-90.f, -30.f, 70.f, 10.f, -34.f, 2.f};
    check(params.size() == values.size() && g.dparams.size() == gradients.size(), "parameter and gradient counts");
    for (std::size_t i = 0; i < values.size(); ++i) {
        expect(cpu, params[i].value(), s, std::array{values[i]}, "parameter order");
        expect(cpu, g.dparams[i], s, std::array{gradients[i]}, "gradient order");
    }
}

void test_pass_ownership(const CpuEngine& cpu) {
    std::mt19937_64 rng(42);
    const auto create = [&] {
        return take(Sequential<float>::create(cpu, rng, LinearSpec{2, 4}, ReLU<float>{}, LinearSpec{4, 1}));
    };
    const auto model = create();
    const auto other = create();
    const auto x = take(cpu.zeros<float>(shape(2, 1)));
    const auto dy = take(cpu.from_host<float>(shape(1, 1), std::array{1.f}));
    auto pass = take(model.forward_train(cpu, x));
    const auto foreign = other.backward(cpu, pass, dy);
    check(!foreign && foreign.error().code == EngineErrorCode::invalid_argument, "reject another model's pass");
    const auto shared = model;
    check(shared.backward(cpu, pass, dy).has_value(), "a model copy shares the original network");
    const auto moved = std::move(pass);
    const auto stale = model.backward(cpu, pass, dy);
    check(!stale && stale.error().code == EngineErrorCode::invalid_argument, "reject moved-from pass");
    check(model.backward(cpu, moved, dy).has_value(), "move transfers a valid pass");
}

void test_activation_only(const CpuEngine& cpu) {
    const auto model = take(Sequential<float>::create(cpu, ReLU<float>{}));
    const auto s = shape(1, 3);
    const auto x = take(cpu.from_host<float>(s, std::array{-1.f, 0.f, 2.f}));
    const auto dy = take(cpu.from_host<float>(s, std::array{1.f, 2.f, -3.f}));
    const auto pass = take(model.forward_train(cpu, x));
    const auto g = take(model.backward(cpu, pass, dy));
    check(take(model.make_parameters(cpu)).empty() && g.dparams.empty(), "activation has no parameters");
    expect(cpu, pass.output, s, std::array{0.f, 0.f, 2.f}, "activation-only output");
    expect(cpu, g.dx, s, std::array{0.f, 0.f, -3.f}, "activation-only gradient");
}

void test_inputs(const CpuEngine& cpu) {
    using Model = Sequential<float>;
    const auto empty = Model::create(cpu);
    check(!empty && empty.error().code == EngineErrorCode::invalid_argument, "reject empty network");
    const auto model = take(Model::create(cpu, LinearSpec{1, 3}, ReLU<float>{}, LinearSpec{3, 2}));
    const auto x = take(cpu.zeros<float>(shape(1, 0)));
    const auto pass = take(model.forward_train(cpu, x));
    check(pass.output.layout().shape() == shape(2, 0), "empty output preserves output features");
    const auto g = take(model.backward(cpu, pass, pass.output));
    check(g.dx.layout().shape() == shape(1, 0), "empty dx preserves input features");
    check(g.dparams.size() == 4, "empty batch gradient count");
    expect(cpu, g.dparams[0], shape(3, 1), std::array<float, 3>{}, "empty dw1");
    expect(cpu, g.dparams[1], shape(3, 1), std::array<float, 3>{}, "empty db1");
    expect(cpu, g.dparams[2], shape(2, 3), std::array<float, 6>{}, "empty dw2");
    expect(cpu, g.dparams[3], shape(2, 1), std::array<float, 2>{}, "empty db2");

    const auto other = take(CpuEngine::create());
    const auto disconnected = Model::create(cpu, LinearSpec{1, 3}, ReLU<float>{}, LinearSpec{2, 2});
    check(!disconnected && disconnected.error().code == EngineErrorCode::shape_mismatch, "hidden width mismatch");
    const auto foreign = Model::create(cpu, LinearSpec{1, 3}, ReLU<float>{}, take(Linear<float>::create(other, 3, 2)));
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch, "foreign output layer");
    auto bound = take(Linear<float>::create(cpu, 3, 2));
    const auto mismatch = Model::create(cpu, bound, ReLU<float>{}, LinearSpec{3, 1});
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "bound layer width mismatch");
    const auto usable = std::move(bound);
    const auto invalid = Model::create(cpu, bound);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_tensor, "reject moved-from layer");
    check(Model::create(cpu, usable).has_value(), "accept single linear layer");
    const auto wrong = take(cpu.zeros<float>(shape(2, 1)));
    const auto bad_input = model.forward(cpu, wrong);
    check(!bad_input && bad_input.error().code == EngineErrorCode::shape_mismatch, "wrong input width");
    const auto bad_batch = model.backward(cpu, pass, wrong);
    check(!bad_batch && bad_batch.error().code == EngineErrorCode::shape_mismatch, "wrong gradient batch");
    const auto bad_dy = model.backward(cpu, pass, take(other.zeros<float>(shape(2, 0))));
    check(!bad_dy && bad_dy.error().code == EngineErrorCode::device_mismatch, "foreign gradient");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_training<float>(cpu);
    test_training<double>(cpu);
    test_training<f16>(cpu);
    test_gradient(cpu);
    test_parameter_order(cpu);
    test_pass_ownership(cpu);
    test_activation_only(cpu);
    test_inputs(cpu);
}
