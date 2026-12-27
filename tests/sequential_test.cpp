#include <neuralforge/model/sequential.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/nn/softmax.h>

namespace {
using namespace neuralforge;

template<typename Model>
concept HasRvalueLayers = requires(Model&& model) { std::move(model).layers(); };

static_assert(std::is_same_v<Sequential<float>::Layer, std::variant<Linear<float>, ReLU<float>, Softmax<float>>>);
static_assert(std::is_same_v<decltype(std::declval<Sequential<float>&>().layers()), std::span<const Sequential<float>::Layer>>);
static_assert(noexcept(std::declval<const Sequential<float>&>().layers()));
static_assert(!HasRvalueLayers<Sequential<float>> && !HasRvalueLayers<const Sequential<float>>);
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

// 通过 CPU 模拟融合原语，统计模型在引擎边界实际发起的调用。
struct EngineProbe {
    const CpuEngine& cpu;
    mutable std::size_t products = 0;
    mutable std::size_t affine = 0;
    mutable std::size_t affine_relu = 0;
    mutable std::size_t selections = 0;

    auto check_matrix(const Tensor<float>& x) const;
    auto transpose_view(const Tensor<float>& x) const;
    auto matmul(const Tensor<float>& a, const Tensor<float>& b) const;
    auto add_column_bias(const Tensor<float>& x, const Tensor<float>& b) const;
    auto matmul_bias(const Tensor<float>& w, const Tensor<float>& x, const Tensor<float>& b) const;
    auto matmul_bias_positive(const Tensor<float>& w, const Tensor<float>& x, const Tensor<float>& b) const;
    auto sum_columns(const Tensor<float>& x) const;
    auto where_positive(const Tensor<float>& x, const Tensor<float>& dy) const;
    auto normalized_exp_columns(const Tensor<float>& x) const;
    auto normalized_exp_columns_backward(const Tensor<float>& x, const Tensor<float>& dy) const;
};

auto EngineProbe::check_matrix(const Tensor<float>& x) const {
    return cpu.check_matrix(x);
}

auto EngineProbe::transpose_view(const Tensor<float>& x) const {
    return cpu.transpose_view(x);
}

auto EngineProbe::matmul(const Tensor<float>& a, const Tensor<float>& b) const {
    ++products;
    return cpu.matmul(a, b);
}

auto EngineProbe::add_column_bias(const Tensor<float>& x, const Tensor<float>& b) const {
    return cpu.add_column_bias(x, b);
}

auto EngineProbe::matmul_bias(const Tensor<float>& w, const Tensor<float>& x, const Tensor<float>& b) const {
    ++affine;
    auto product = cpu.matmul(w, x);
    return product ? cpu.add_column_bias(*product, b) : std::move(product);
}

auto EngineProbe::matmul_bias_positive(const Tensor<float>& w, const Tensor<float>& x, const Tensor<float>& b) const {
    ++affine_relu;
    auto product = cpu.matmul(w, x);
    if (!product) {
        return product;
    }
    auto z = cpu.add_column_bias(*product, b);
    return z ? cpu.where_positive(*z, *z) : std::move(z);
}

auto EngineProbe::sum_columns(const Tensor<float>& x) const {
    return cpu.sum_columns(x);
}

auto EngineProbe::where_positive(const Tensor<float>& x, const Tensor<float>& dy) const {
    ++selections;
    return cpu.where_positive(x, dy);
}

auto EngineProbe::normalized_exp_columns(const Tensor<float>& x) const {
    return cpu.normalized_exp_columns(x);
}

auto EngineProbe::normalized_exp_columns_backward(const Tensor<float>& x, const Tensor<float>& dy) const {
    return cpu.normalized_exp_columns_backward(x, dy);
}

template<typename T>
void compare_parameters(const CpuEngine& cpu, const std::vector<Tensor<T>>& actual, const std::vector<Tensor<T>>& expected) {
    check(actual.size() == expected.size(), "parameter gradient count");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& dims = expected[i].layout().shape();
        std::vector<T> a(dims.numel()), b(dims.numel());
        check(actual[i].layout().shape() == dims && cpu.read(actual[i], a) && cpu.read(expected[i], b) && a == b,
              "parameter gradients match full backward in shape, order and value");
    }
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
    compare_parameters(cpu, take(model.backward_parameters(cpu, first, dy)), g.dparams);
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

void test_parameter_backward(const CpuEngine& cpu) {
    std::mt19937_64 rng{42};
    const auto model = take(Sequential<float>::create(cpu, rng, LinearSpec{3, 4}, ReLU<float>{}, LinearSpec{4, 2}));
    const auto x = take(cpu.from_host<float>(shape(3, 2), std::array{1.f, -1.f, 2.f, 3.f, -2.f, 1.f}));
    const auto dy = take(cpu.from_host<float>(shape(2, 2), std::array{1.f, 3.f, 0.f, -2.f}));
    const auto pass = take(model.forward_train(cpu, x));
    EngineProbe probe{cpu};
    const auto full = take(model.backward(probe, pass, dy));
    check(probe.products == 4, "full backward computes two dx and two dw products");
    probe.products = 0;
    compare_parameters(cpu, take(model.backward_parameters(probe, pass, dy)), full.dparams);
    check(probe.products == 3, "training omits only the first dx product");

    const auto prefix = take(Sequential<float>::create(cpu, rng, ReLU<float>{}, LinearSpec{3, 2}));
    const auto cached = take(prefix.forward_train(cpu, x));
    probe.products = 0;
    compare_parameters(cpu, take(prefix.backward_parameters(probe, cached, dy)), take(prefix.backward(cpu, cached, dy)).dparams);
    check(probe.products == 1, "the first linear layer can follow an activation");
}

void test_fused_forward(const CpuEngine& cpu) {
    using Model = Sequential<float>;
    const auto scalar = [&](float v) { return take(cpu.from_host<float>(shape(1, 1), std::array{v})); };
    const auto layer = [&](float w, float b) { return take(Linear<float>::create(cpu, scalar(w), scalar(b))); };
    const auto model = take(Model::create(cpu, layer(2, 0), ReLU<float>{}, layer(-1, 1), ReLU<float>{}, layer(-3, 1)));
    const auto batch = shape(1, 5);
    const auto x = take(cpu.from_host<float>(batch, std::array{-1.f, 0.f, 0.25f, 0.5f, 1.f}));
    const auto dy = take(cpu.from_host<float>(batch, std::array{1.f, -1.f, 2.f, 3.f, -2.f}));
    EngineProbe train{cpu};
    const auto pass = take(model.forward_train(train, x));
    check(train.products == 0 && train.affine == 1 && train.affine_relu == 2 && train.selections == 0,
          "two hidden activations and one final bias are fused");
    expect(cpu, pass.output, batch, std::array{-2.f, -2.f, -0.5f, 1.f, 1.f}, "fused hidden layers preserve signed output");
    const auto reference = take(model.backward(cpu, take(model.forward_train(cpu, x)), dy));
    const auto actual = take(model.backward(train, pass, dy));
    expect(cpu, actual.dx, batch, std::array{0.f, 0.f, 12.f, 0.f, 0.f}, "positive, negative and zero activation masks");
    compare_parameters(cpu, actual.dparams, reference.dparams);
    compare_parameters(cpu, take(model.backward_parameters(train, pass, dy)), reference.dparams);
    check(model.layers().size() == 5 && std::holds_alternative<ReLU<float>>(model.layers()[1]) &&
          std::holds_alternative<ReLU<float>>(model.layers()[3]), "fusion preserves the original layer sequence");

    // 最后一层是 ReLU 时，推理仍可融合，训练须防止可写输出与缓存共享存储。
    const auto terminal = take(Model::from_layers(cpu, model.layers().first(4)));
    EngineProbe inference{cpu};
    expect(cpu, take(terminal.forward(inference, x)), batch, std::array{1.f, 1.f, 0.5f, 0.f, 0.f}, "fused inference");
    check(inference.affine_relu == 2 && inference.affine == 0 && inference.selections == 0, "inference fuses the last ReLU");
    EngineProbe training{cpu};
    auto cached = take(terminal.forward_train(training, x));
    check(training.affine_relu == 1 && training.affine == 1 && training.selections == 1, "training keeps the last ReLU separate");
    const auto expected = take(terminal.backward(cpu, take(terminal.forward_train(cpu, x)), dy));
    check(cpu.write(cached.output, std::array{0.f, 0.f, 0.f, 1.f, 1.f}).has_value(), "overwrite training output");
    const auto backward = take(terminal.backward(training, cached, dy));
    expect(cpu, backward.dx, batch, std::array{0.f, 0.f, -4.f, 0.f, 0.f}, "output writes cannot change cached ReLU signs");
    compare_parameters(cpu, backward.dparams, expected.dparams);

    EngineProbe invalid{cpu};
    const auto bad = model.forward_train(invalid, take(cpu.zeros<float>(shape(2, 1))));
    check(!bad && bad.error().code == EngineErrorCode::shape_mismatch && invalid.affine_relu == 1 && invalid.products == 0 &&
          invalid.affine == 0, "propagate fusion errors without retrying");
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

void test_softmax_training(const CpuEngine& cpu) {
    using Model = Sequential<double>;
    const auto w1 = take(cpu.from_host<double>(shape(2, 1), std::array{1., -1.}));
    const auto w2 = take(cpu.from_host<double>(shape(1, 2), std::array{1., -1.}));
    const auto first = take(Linear<double>::create(cpu, w1, take(cpu.zeros<double>(shape(2, 1)))));
    const auto last = take(Linear<double>::create(cpu, w2, take(cpu.zeros<double>(shape(1, 1)))));
    const auto model = take(Model::create(cpu, first, Softmax<double>{}, last));
    const auto rebuilt = take(Model::from_layers(cpu, model.layers()));
    check(std::holds_alternative<Softmax<double>>(rebuilt.layers()[1]), "preserve runtime Softmax");

    // 两列 logits 分别为 (0, 0) 和 (a, -a)，Softmax 给出 (1/2, 1/2) 和 (3/4, 1/4)。
    const double a = std::log(3.) / 2;
    const auto batch = shape(1, 2);
    const auto x = take(cpu.from_host<double>(batch, std::array{0., a}));
    const auto dy = take(cpu.from_host<double>(batch, std::array{2., -4.}));
    const auto pass = take(rebuilt.forward_train(cpu, x));
    const auto g = take(rebuilt.backward(cpu, pass, dy));
    compare_parameters(cpu, take(rebuilt.backward_parameters(cpu, pass, dy)), g.dparams);
    check(take(rebuilt.make_parameters(cpu)).size() == 4 && g.dparams.size() == 4, "Softmax has no parameters");
    const auto near = [&]<std::size_t N>(const Tensor<double>& tensor, const Shape& dims, const std::array<double, N>& expected, const char* name) {
        std::array<double, N> values{};
        check(tensor.layout().shape() == dims && cpu.read(tensor, values), name);
        for (std::size_t i = 0; i < N; ++i) {
            check(std::abs(values[i] - expected[i]) < 1e-12, name);
        }
    };
    near(pass.output, batch, std::array{0., 0.5}, "Linear Softmax Linear output");
    near(g.dx, batch, std::array{2., -3.}, "Softmax chain dx");
    near(g.dparams[0], shape(2, 1), std::array{-1.5 * a, 1.5 * a}, "Softmax chain dw1");
    near(g.dparams[1], shape(2, 1), std::array{-0.5, 0.5}, "Softmax chain db1");
    near(g.dparams[2], shape(1, 2), std::array{-2., 0.}, "Softmax chain dw2");
    near(g.dparams[3], shape(1, 1), std::array{-2.}, "Softmax chain db2");
}

void test_softmax_assembly(const CpuEngine& cpu) {
    std::mt19937_64 rng(42);
    auto reference_rng = rng;
    const auto model = take(Sequential<float>::create(cpu, rng, LinearSpec{2, 3}, Softmax<float>{}));
    const auto reference = take(Linear<float>::create(cpu, 2, 3, XavierUniform{}, Zeros{}, reference_rng));
    std::array<float, 6> expected{};
    check(cpu.read(reference.weight(), expected) && rng == reference_rng, "Softmax initializer random stream");
    expect(cpu, std::get<Linear<float>>(model.layers()[0]).weight(), shape(3, 2), expected, "Xavier before Softmax");
    const auto invalid = Sequential<float>::create(cpu, LinearSpec{1, 3}, Softmax<float>{}, ReLU<float>{}, LinearSpec{2, 1});
    check(!invalid && invalid.error().code == EngineErrorCode::shape_mismatch, "validate widths through both activations");
}

void test_runtime_layers(const CpuEngine& cpu) {
    using Model = Sequential<float>;
    const auto s = shape(1, 1);
    const auto scalar = [&](float v) { return take(cpu.from_host<float>(s, std::array{v})); };
    auto w = scalar(2);
    std::vector<Model::Layer> layers;
    layers.emplace_back(take(Linear<float>::create(cpu, w, scalar(-1))));
    layers.emplace_back(ReLU<float>{});
    layers.emplace_back(take(Linear<float>::create(cpu, scalar(3), scalar(4))));
    const auto before = default_initializer_rng();
    auto model = take(Model::from_layers(cpu, layers));
    check(before == default_initializer_rng(), "runtime assembly does not advance the initializer");
    layers.clear();
    const auto view = model.layers();
    check(view.size() == 3 && std::holds_alternative<Linear<float>>(view[0])
          && std::holds_alternative<ReLU<float>>(view[1]) && std::holds_alternative<Linear<float>>(view[2]),
          "runtime model owns its layers in order");
    expect(cpu, std::get<Linear<float>>(view[2]).bias(), s, std::array{4.f}, "read layer parameters");
    const auto x = scalar(3);
    expect(cpu, take(model.forward(cpu, x)), s, std::array{19.f}, "runtime model uses existing weights");
    const auto rebuilt = take(Model::from_layers(cpu, view));
    check(take(rebuilt.make_parameters(cpu)).size() == 4, "runtime model registers each parameter");
    check(cpu.zero_inplace(w).has_value(), "change original weight");
    expect(cpu, take(rebuilt.forward(cpu, x)), s, std::array{4.f}, "rebuilt model shares parameter storage");
    const auto moved = std::move(model);
    check(model.layers().empty() && moved.layers().data() == view.data(), "moving transfers the layer view");
    expect(cpu, take(moved.forward(cpu, x)), s, std::array{4.f}, "moved model shares parameter storage");
}

void test_runtime_layer_errors(const CpuEngine& cpu) {
    using Model = Sequential<float>;
    const auto empty = Model::from_layers(cpu, {});
    check(!empty && empty.error().code == EngineErrorCode::invalid_argument, "reject empty runtime sequence");
    const auto other = take(CpuEngine::create());
    const auto valid = take(Model::create(cpu, LinearSpec{2, 3}, ReLU<float>{}, LinearSpec{3, 1}));
    const auto foreign = Model::from_layers(other, valid.layers());
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch, "reject foreign runtime layers");
    const std::array disconnected{valid.layers()[2], valid.layers()[1], valid.layers()[0]};
    const auto mismatch = Model::from_layers(cpu, disconnected);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "validate runtime widths through ReLU");
    std::array<Model::Layer, 1> single{valid.layers()[0]};
    const auto owner = std::move(single.front());
    const auto invalid = Model::from_layers(cpu, single);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_tensor, "reject moved-from runtime layer");
    check(Model::from_layers(cpu, std::span{&owner, 1}).has_value(), "accept single runtime layer");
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
    const auto foreign_parameters = other.backward_parameters(cpu, pass, dy);
    check(!foreign_parameters && foreign_parameters.error().code == foreign.error().code, "parameter backward checks ownership");
    const auto shared = model;
    check(shared.backward(cpu, pass, dy).has_value(), "a model copy shares the original network");
    auto& alias = pass;
    pass = std::move(alias);
    check(pass.output.valid() && model.backward(cpu, pass, dy), "self-move preserves the output and all cached inputs");
    auto moved = std::move(pass);
    const auto stale = model.backward(cpu, pass, dy);
    check(!stale && stale.error().code == EngineErrorCode::invalid_argument, "reject moved-from pass");
    const auto stale_parameters = model.backward_parameters(cpu, pass, dy);
    check(!stale_parameters && stale_parameters.error().code == stale.error().code, "parameter backward rejects moved-from pass");
    check(model.backward(cpu, moved, dy).has_value(), "move transfers a valid pass");
    auto assigned = take(other.forward_train(cpu, x));
    assigned = std::move(moved);
    check(model.backward(cpu, assigned, dy) && !other.backward(cpu, assigned, dy), "move assignment transfers pass ownership");
    const auto consumed = model.backward(cpu, moved, dy);
    check(!consumed && consumed.error().code == EngineErrorCode::invalid_argument, "reject move-assigned source");
}

void test_activation_only(const CpuEngine& cpu) {
    const auto model = take(Sequential<float>::create(cpu, ReLU<float>{}));
    const auto s = shape(1, 3);
    const auto x = take(cpu.from_host<float>(s, std::array{-1.f, 0.f, 2.f}));
    const auto dy = take(cpu.from_host<float>(s, std::array{1.f, 2.f, -3.f}));
    const auto pass = take(model.forward_train(cpu, x));
    const auto g = take(model.backward(cpu, pass, dy));
    auto engine = cpu;
    const auto retained = std::move(engine);
    check(take(model.make_parameters(retained)).empty() && g.dparams.empty(), "activation has no parameters");
    check(take(model.backward_parameters(cpu, pass, dy)).empty(), "activation-only parameter gradients");
    const auto wrong = model.backward_parameters(engine, pass, dy);
    check(!wrong && wrong.error().code == EngineErrorCode::invalid_engine, "parameter-free models still validate backward inputs");
    const auto invalid = model.make_parameters(engine);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_engine, "validate engine even without parameters");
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
    compare_parameters(cpu, take(model.backward_parameters(cpu, pass, pass.output)), g.dparams);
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
    const auto wrong_batch = model.backward_parameters(cpu, pass, wrong);
    check(!wrong_batch && wrong_batch.error().code == bad_batch.error().code, "parameter backward checks gradient shape");
    const auto dy = take(other.zeros<float>(shape(2, 0)));
    const auto bad_dy = model.backward(cpu, pass, dy);
    check(!bad_dy && bad_dy.error().code == EngineErrorCode::device_mismatch, "foreign gradient");
    const auto foreign_dy = model.backward_parameters(cpu, pass, dy);
    check(!foreign_dy && foreign_dy.error().code == bad_dy.error().code, "parameter backward checks gradient context");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_training<float>(cpu);
    test_training<double>(cpu);
    test_training<f16>(cpu);
    test_parameter_backward(cpu);
    test_fused_forward(cpu);
    test_gradient(cpu);
    test_parameter_order(cpu);
    test_softmax_training(cpu);
    test_softmax_assembly(cpu);
    test_runtime_layers(cpu);
    test_runtime_layer_errors(cpu);
    test_pass_ownership(cpu);
    test_activation_only(cpu);
    test_inputs(cpu);
}
