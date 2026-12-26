#include <neuralforge/model/sequential.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <random>
#include <utility>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/parameter.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/optim/sgd.h>

namespace {
using namespace neuralforge;
using Layer = Linear<float>;
using Model = Sequential<float>;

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

template<std::size_t N>
std::array<float, N> read(const CpuEngine& cpu, const Tensor<float>& tensor) {
    std::array<float, N> values{};
    check(cpu.read(tensor, values).has_value(), "read tensor");
    return values;
}

void test_linear(const CpuEngine& cpu) {
    const auto defaults = take(Layer::create(cpu, 2, 4));
    const auto [weight, bias] = take(defaults.make_parameters(cpu));
    check(weight.value().layout().shape() == shape(4, 2) && bias.value().layout().shape() == shape(4, 1)
          && read<4>(cpu, bias.value()) == std::array<float, 4>{}, "default linear shapes and zero bias");

    std::mt19937_64 rng(42);
    std::mt19937_64 replay(42);
    const auto seeded = take(Layer::create(cpu, 2, 4, rng));
    const auto seeded_params = take(seeded.make_parameters(cpu));
    const auto expected = take(initialize<float>(cpu, shape(4, 2), HeNormal{}, replay));
    check(read<8>(cpu, seeded_params[0].value()) == read<8>(cpu, expected) && rng == replay,
          "default policies allow an explicit generator");

    const auto layer = take(Layer::create(cpu, 2, 1, Ones{}, Zeros{}, rng));
    auto [w, b] = take(layer.make_parameters(cpu));
    const auto [other_w, other_b] = take(layer.make_parameters(cpu));
    const auto x = take(cpu.from_host<float>(shape(2, 2), std::array{1.f, 2.f, 2.f, -1.f}));
    const auto dy = take(cpu.from_host<float>(shape(1, 2), std::array{1.f, -2.f}));
    check(read<2>(cpu, take(layer.forward(cpu, x))) == std::array{3.f, 1.f}, "unit weights and zero bias");
    const auto g = take(layer.backward(cpu, x, dy));
    check(w.accumulate_grad(cpu, g.dw) && b.accumulate_grad(cpu, g.db), "accumulate linear gradients");
    check(read<2>(cpu, w.grad()) == std::array{-3.f, 4.f} && read<1>(cpu, b.grad())[0] == -1.f,
          "dw = dy times transposed input, db = sum of dy");
    check(read<2>(cpu, other_w.grad()) == std::array{0.f, 0.f} && read<1>(cpu, other_b.grad())[0] == 0.f,
          "separate parameter sets own independent zero gradients");

    const auto sgd = take(SGD<float>::create(0.25f));
    check(sgd.step(cpu, w) && sgd.step(cpu, b), "update linear parameters");
    check(read<2>(cpu, other_w.value()) == std::array{1.75f, 0.f} && read<1>(cpu, other_b.value())[0] == 0.25f,
          "parameter sets share values");
    check(read<2>(cpu, take(layer.forward(cpu, x))) == std::array{2.f, 3.75f}, "layer observes SGD");
}

void test_parameters(const CpuEngine& cpu) {
    const auto s = shape(2, 3);
    std::mt19937_64 rng(17), replay(17);
    auto p = take(Parameter<float>::initialize(cpu, s, HeNormal{}, rng));
    const auto expected = take(initialize<float>(cpu, s, HeNormal{}, replay));
    check(read<6>(cpu, p.value()) == read<6>(cpu, expected) && read<6>(cpu, p.grad()) == std::array<float, 6>{},
          "standalone parameter has initialized values and zero gradients");
    const auto invalid = Parameter<float>::initialize(cpu, s, Normal{0., -1.}, rng);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_argument, "propagate initialization failure");
    const auto transposed = take(cpu.transpose_view(p.value()));
    const auto bound = Parameter<float>::from_matrix(cpu, transposed);
    check(!bound && bound.error().code == EngineErrorCode::unsupported_layout,
          "do not bind non-contiguous values for in-place updates");
}

void test_parameter_aliases(const CpuEngine& cpu) {
    const auto reject_overlap = [](const auto& result, const char* name) {
        check(!result && result.error().code == EngineErrorCode::overlapping_write, name);
    };
    const auto w = take(cpu.from_host<f16>(shape(1, 1), std::array{f16{0.0001f}}));
    const auto tied = take(Linear<f16>::create(cpu, w, w));
    const auto model = take(Sequential<f16>::create(cpu, tied));
    reject_overlap(tied.make_parameters(cpu), "reject duplicate weight and bias in a single layer");
    reject_overlap(model.make_parameters(cpu), "reject duplicate parameters in a model");
    const auto x = take(cpu.from_host<f16>(shape(1, 1), std::array{f16{-1.f}}));
    std::array<f16, 1> y{};
    check(take(model.parameter_values(cpu)).size() == 2 && cpu.read(take(model.forward(cpu, x)), y) && y[0] == f16{},
          "shared values remain available for serialization and inference");

    const auto base = take(cpu.zeros<float>(shape(7, 1)));
    const auto slice = [&](std::size_t start, std::size_t count) {
        return take(cpu.slice_view(base, 0, start, count));
    };
    const auto partial = take(Layer::create(cpu, slice(2, 2), slice(3, 2)));
    reject_overlap(partial.make_parameters(cpu), "reject one shared endpoint within a layer");

    const auto first = take(Layer::create(cpu, slice(2, 2), slice(4, 2)));
    const auto last = [&](std::size_t start) {
        return take(Layer::create(cpu, take(cpu.reshape_view(slice(start, 2), shape(1, 2))), slice(6, 1)));
    };
    const auto overlap = take(Model::create(cpu, first, ReLU<float>{}, last(1)));
    reject_overlap(overlap.make_parameters(cpu), "reject overlap with a non-adjacent parameter in a previous layer");
    const auto adjacent = take(Model::create(cpu, first, ReLU<float>{}, last(0)));
    check(first.make_parameters(cpu) && take(adjacent.make_parameters(cpu)).size() == 4,
          "adjacent slices in one allocation can be trained independently");
    check(cpu.check_disjoint(base, slice(0, 0)).has_value(), "empty views have no writable elements");
}

void test_model(const CpuEngine& cpu) {
    std::mt19937_64 rng(123), replay(123);
    const auto model = take(Model::create(cpu, rng, LinearSpec{2, 4}, ReLU<float>{}, LinearSpec{4, 1}));
    auto params = take(model.make_parameters(cpu));
    const auto shapes = std::array{shape(4, 2), shape(4, 1), shape(1, 4), shape(1, 1)};
    check(params.size() == shapes.size(), "only linear layers contribute parameters");
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(params[i].value().layout().shape() == shapes[i] && params[i].grad().layout().shape() == shapes[i],
              "model parameter and gradient order is w1, b1, w2, b2");
    }
    const auto w1 = take(initialize<float>(cpu, shapes[0], HeNormal{}, replay));
    const auto w2 = take(initialize<float>(cpu, shapes[2], XavierUniform{}, replay));
    check(rng == replay && read<8>(cpu, params[0].value()) == read<8>(cpu, w1)
          && read<4>(cpu, params[2].value()) == read<4>(cpu, w2), "replay both weights from one random stream");
    check(read<4>(cpu, params[1].value()) == std::array<float, 4>{} && read<1>(cpu, params[3].value())[0] == 0.f,
          "model biases start at zero");

    // Zero input and biases put ReLU at zero, so only the output bias receives a gradient.
    const auto x = take(cpu.zeros<float>(shape(2, 2)));
    const auto dy = take(cpu.from_host<float>(shape(1, 2), std::array{1.f, 2.f}));
    const auto pass = take(model.forward_train(cpu, x));
    const auto g = take(model.backward(cpu, pass, dy));
    check(g.dparams.size() == params.size(), "one gradient per parameter");
    const auto sgd = take(SGD<float>::create(0.25f));
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(params[i].accumulate_grad(cpu, g.dparams[i]) && sgd.step(cpu, params[i]), "update model parameters");
    }
    check(read<8>(cpu, params[0].grad()) == std::array<float, 8>{}
          && read<4>(cpu, params[1].grad()) == std::array<float, 4>{}
          && read<4>(cpu, params[2].grad()) == std::array<float, 4>{}
          && read<1>(cpu, params[3].grad())[0] == 3.f, "only the output bias has a nonzero gradient");
    check(read<2>(cpu, take(model.forward(cpu, x))) == std::array{-0.75f, -0.75f},
          "model observes the updated output bias");
}

void test_mixed_layers(const CpuEngine& cpu) {
    std::mt19937_64 rng(77), replay(77);
    const auto middle = take(Layer::create(cpu, 3, 2, Ones{}, Ones{}, rng));
    const auto model = take(Model::create(cpu, rng, LinearSpec{2, 3}, ReLU<float>{},
                                          middle, ReLU<float>{}, LinearSpec{2, 1}));
    const auto params = take(model.make_parameters(cpu));
    const auto first = take(initialize<float>(cpu, shape(3, 2), HeNormal{}, replay));
    const auto last = take(initialize<float>(cpu, shape(1, 2), XavierUniform{}, replay));
    check(params.size() == 6 && rng == replay, "only new layers consume random numbers");
    check(read<6>(cpu, params[0].value()) == read<6>(cpu, first) &&
          read<2>(cpu, params[4].value()) == read<2>(cpu, last), "initialize around the existing layer");
    check(read<6>(cpu, params[2].value()) == std::array{1.f, 1.f, 1.f, 1.f, 1.f, 1.f} &&
          read<2>(cpu, params[3].value()) == std::array{1.f, 1.f}, "preserve existing weights and bias");

    const auto x = take(cpu.zeros<float>(shape(2, 1)));
    const auto pass = take(model.forward_train(cpu, x));
    const auto dy = take(cpu.from_host<float>(shape(1, 1), std::array{1.f}));
    const auto g = take(model.backward(cpu, pass, dy));
    check(g.dparams.size() == 6 && read<2>(cpu, g.dparams[3]) == read<2>(cpu, last) &&
          read<2>(cpu, g.dparams[4]) == std::array{1.f, 1.f}, "backpropagate through the second activation");
}

void test_errors(const CpuEngine& cpu) {
    const auto reject = [](const auto& result, EngineErrorCode code, const char* name) {
        check(!result && result.error().code == code, name);
    };
    std::mt19937_64 rng(42);
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    reject(Layer::create(cpu, 0, 4, Ones{}, Zeros{}, rng), EngineErrorCode::shape_mismatch, "zero input width");
    reject(Layer::create(cpu, 2, 0), EngineErrorCode::shape_mismatch, "zero output width");
    reject(Layer::create(cpu, take(cpu.zeros<float>(shape(2, 0))), take(cpu.zeros<float>(shape(2, 1)))),
           EngineErrorCode::shape_mismatch, "bound weights require positive input width");
    reject(Layer::create(cpu, take(cpu.zeros<float>(shape(0, 2))), take(cpu.zeros<float>(shape(0, 1)))),
           EngineErrorCode::shape_mismatch, "bound weights require positive output width");
    reject(Model::create(cpu, rng, LinearSpec{2, 0}, ReLU<float>{}, LinearSpec{0, 1}),
           EngineErrorCode::shape_mismatch, "zero hidden width");
    reject(Model::create(cpu, rng, LinearSpec{2, 4}, ReLU<float>{}, LinearSpec{4, 0}),
           EngineErrorCode::shape_mismatch, "zero model output width");
    check(rng == std::mt19937_64{42}, "reject invalid widths before initializing earlier layers");
    reject(Layer::create(cpu, huge, 2), EngineErrorCode::size_overflow, "linear weight overflow");
    reject(Model::create(cpu, rng, LinearSpec{2, 4}, ReLU<float>{}, LinearSpec{4, huge}),
           EngineErrorCode::size_overflow, "second layer weight overflow");

    const auto other = take(CpuEngine::create());
    const auto layer = take(Layer::create(cpu, 2, 4));
    const auto model = take(Model::create(cpu, rng, LinearSpec{2, 4}, ReLU<float>{}, LinearSpec{4, 1}));
    reject(layer.make_parameters(other), EngineErrorCode::device_mismatch, "foreign layer parameter context");
    reject(model.make_parameters(other), EngineErrorCode::device_mismatch, "foreign model parameter context");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_parameters(cpu);
    test_parameter_aliases(cpu);
    test_linear(cpu);
    test_model(cpu);
    test_mixed_layers(cpu);
    test_errors(cpu);
}
