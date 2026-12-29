#include <neuralforge/nn/layer_norm.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <random>
#include <source_location>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/multi_head_attention.h>
#include <neuralforge/optim/sgd.h>

#include "layer_norm_checks.h"

namespace {

using namespace layer_norm_test;
using neuralforge::CpuEngine;
using Norm = LayerNorm<double>;

void test_training(const CpuEngine& cpu) {
    const auto layer = take(Norm::create(cpu, 3));
    check(layer.features() == 3 && layer.epsilon() == 1e-5, "feature count and default epsilon");
    check(read(cpu, layer.gamma()) == std::vector<double>(3, 1.) && read(cpu, layer.beta()) == std::vector<double>(3),
          "initial scale is one and bias is zero");
    auto params = take(layer.make_parameters(cpu));
    const auto x = take(cpu.from_host<double>(shape({2, 3}), std::array{-1., 0., 1., 1., 2., -2.}));
    const auto dy = take(cpu.from_host<double>(shape({2, 3}), std::array{1., 0., 0., 0., 0., 0.}));
    const auto pass = take(layer.forward_train(cpu, x));
    const auto before = read(cpu, pass.output);
    const auto second = take(layer.forward_train(cpu, dy));
    const auto copy = layer;
    const auto gradients = take(copy.backward(cpu, pass, dy));
    const auto repeated = take(layer.backward(cpu, pass, dy));
    check(read(cpu, repeated.dx) == read(cpu, gradients.dx) && cpu.check_disjoint(gradients.dx, repeated.dx),
          "an earlier pass can be reused by the layer and its copy");
    check(read(cpu, gradients.dparams[0]) != read(cpu, take(layer.backward(cpu, second, dy)).dparams[0]),
          "each training pass keeps its own normalized inputs");
    const auto optimizer = take(neuralforge::SGD<double>::create(0.125));
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(params[i].value().layout().shape() == shape({1, 3}), "one parameter per feature");
        check(optimizer.step(cpu, params[i], gradients.dparams[i]).has_value(), "apply LayerNorm gradients");
    }
    check(std::abs(read(cpu, layer.gamma())[0] - (1. - 0.125 * before[0])) < 1e-12 &&
          read(cpu, layer.beta()) == std::vector{-0.125, 0., 0.}, "SGD updates shared scale then bias");
    check(read(cpu, take(copy.forward(cpu, x)))[0] < before[0], "SGD reduces the selected output");
}

void test_pre_norm_attention(const CpuEngine& cpu) {
    std::mt19937_64 rng(17);
    const auto norm = take(Norm::create(cpu, 4));
    const auto attention = take(neuralforge::MultiHeadAttention<double>::create(cpu, 4, 2, rng));
    const auto dims = shape({1, 2, 4});
    std::array values{0.5, -1., 0.25, 2., 1., -1., 0., 3.};
    const auto x = take(cpu.from_host<double>(dims, values));
    const auto normalized = take(norm.forward_train(cpu, x));
    const auto pass = take(attention.forward_train(cpu, normalized.output));
    const auto dy = take(cpu.from_host<double>(dims, std::array{1., 0., 0., 0., 0., 0., 0., 0.}));
    const auto upstream = take(attention.backward(cpu, pass, dy));
    const auto dx = read(cpu, take(norm.backward(cpu, normalized, upstream.dx)).dx);
    const auto first_output = [&](double delta) {
        auto perturbed = values;
        perturbed[0] += delta;
        const auto input = take(cpu.from_host<double>(dims, perturbed));
        return read(cpu, take(attention.forward(cpu, take(norm.forward(cpu, input))))).front();
    };
    const double numeric = (first_output(1e-5) - first_output(-1e-5)) / 2e-5;
    check(std::abs(dx[0] - numeric) < 1e-8, "differentiate through LayerNorm and multi-head attention");
    for (std::size_t i = 4; i < dx.size(); ++i) {
        check(dx[i] == 0., "pre-normalization preserves causal isolation");
    }
}

void test_large_offset(const CpuEngine& cpu) {
    const auto layer = take(Norm::create(cpu, 4));
    const double a = 1e200;
    const double h = std::nextafter(a, std::numeric_limits<double>::infinity()) - a;
    const auto x = take(cpu.from_host<double>(shape({4}), std::array{a, a + h, a + 2 * h, a + 3 * h}));
    const auto y = read(cpu, take(layer.forward(cpu, x)));
    for (std::size_t i = 0; i < 4; ++i) {
        const auto expected = (2. * static_cast<double>(i) - 3.) / std::sqrt(5.);
        check(std::abs(y[i] - expected) < 1e-12, "preserve one-ULP differences when the variance overflows");
    }
}

void test_half_cache(const CpuEngine& cpu) {
    using neuralforge::f16;
    const auto layer = take(LayerNorm<f16>::create(cpu, 2, 0x1p-34f));
    const auto x = take(cpu.from_host<f16>(shape({1, 2}), std::array{f16{1}, f16{1}}));
    const auto dy = take(cpu.from_host<f16>(shape({1, 2}), std::array{f16{0.125f}, f16{-0.125f}}));
    const auto pass = take(cpu.layer_norm_train(x, layer.gamma(), layer.beta(), layer.epsilon()));
    // 逆标准差 2^17 超出 f16 的范围，但乘以上游梯度后的 dX 仍可表示。
    const auto saved = read(cpu, pass.cache);
    check(pass.cache.layout().shape() == shape({1, 3}) && saved[0] == 0.f && saved[1] == 0.f &&
          saved[2] == 131072.f, "half input retains a float inverse standard deviation");
    const auto g = take(cpu.layer_norm_backward(pass.cache, layer.gamma(), dy));
    check(read(cpu, g.dx) == std::vector{f16{16384}, f16{-16384}}, "only narrow the final half input gradient");
    const auto params = take(cpu.layer_norm_parameter_gradients(pass.cache, dy));
    check(read(cpu, params[0]) == std::vector<f16>(2) && read(cpu, params[1]) == read(cpu, dy),
          "half parameter gradients use the float cache");
    const auto invalid = cpu.layer_norm_backward(take(cpu.zeros<float>(shape({1, 2}))), layer.gamma(), dy);
    check(!invalid && invalid.error().code == EngineErrorCode::shape_mismatch, "reject a cache missing its last column");
}

void test_validation(const CpuEngine& cpu) {
    const auto reject = [](const auto& result, EngineErrorCode code, std::source_location where = std::source_location::current()) {
        check(!result && result.error().code == code, "LayerNorm validation error", where);
    };
    const auto layer = take(Norm::create(cpu, 3));
    const auto& gamma = layer.gamma();
    const auto& beta = layer.beta();
    reject(Norm::create(cpu, 0), EngineErrorCode::invalid_argument);
    for (double epsilon : {0., -0.5, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        reject(Norm::create(cpu, 3, epsilon), EngineErrorCode::invalid_argument);
        reject(Norm::create(cpu, gamma, beta, epsilon), EngineErrorCode::invalid_argument);
    }
    const auto column = take(cpu.zeros<double>(shape({3, 1})));
    const auto zero_width = take(cpu.zeros<double>(shape({1, 0})));
    reject(Norm::create(cpu, zero_width, zero_width), EngineErrorCode::shape_mismatch);
    reject(Norm::create(cpu, gamma, column), EngineErrorCode::shape_mismatch);
    reject(Norm::create(cpu, column, beta), EngineErrorCode::shape_mismatch);
    reject(Norm::create(cpu, gamma, gamma), EngineErrorCode::overlapping_write);
    const auto packed = take(cpu.zeros<double>(shape({2, 3})));
    const auto scale = take(cpu.slice_view(packed, 0, 0, 1));
    const auto shift = take(cpu.slice_view(packed, 0, 1, 1));
    check(Norm::create(cpu, scale, shift).has_value(), "CPU accepts disjoint parameter slices");
    const auto reverse = take(cpu.slice_view(beta, 1, 2, 3, -1));
    reject(Norm::create(cpu, gamma, reverse), EngineErrorCode::unsupported_layout);
    const auto scalar = take(cpu.zeros<double>(Shape{}));
    const auto invalid = layer.forward(cpu, scalar);
    check(!invalid && invalid.error().code == EngineErrorCode::layout_error &&
          invalid.error().layout == neuralforge::LayoutError::rank_mismatch, "scalar has no feature axis");
    reject(layer.forward_train(cpu, column), EngineErrorCode::shape_mismatch);
    const auto x = take(cpu.zeros<double>(shape({2, 4, 3})));
    reject(cpu.layer_norm(x, gamma, beta, 0.), EngineErrorCode::invalid_argument);
    reject(cpu.layer_norm_train(x, gamma, beta, -1.), EngineErrorCode::invalid_argument);
    auto original = take(layer.forward_train(cpu, x));
    const auto pass = std::move(original);
    reject(layer.backward(cpu, original, x), EngineErrorCode::invalid_argument);
    const auto other = take(Norm::create(cpu, 3));
    reject(other.backward(cpu, pass, x), EngineErrorCode::invalid_argument);
    const auto swapped = take(cpu.reshape_view(x, shape({4, 2, 3})));
    reject(layer.backward(cpu, pass, swapped), EngineErrorCode::shape_mismatch);
    const auto strided = take(cpu.slice_view(x, 1, 3, 4, -1));
    reject(layer.forward(cpu, strided), EngineErrorCode::unsupported_layout);
    reject(layer.backward(cpu, pass, strided), EngineErrorCode::unsupported_layout);
    const auto cache = take(cpu.zeros<double>(shape({2, 4, 4})));
    reject(cpu.layer_norm_parameter_gradients(cache, scalar), EngineErrorCode::layout_error);
    reject(cpu.layer_norm_parameter_gradients(packed, x), EngineErrorCode::layout_error);
    reject(cpu.layer_norm_parameter_gradients(take(cpu.zeros<double>(shape({1, 1}))), zero_width), EngineErrorCode::shape_mismatch);
    reject(cpu.layer_norm_parameter_gradients(x, x), EngineErrorCode::shape_mismatch);
    reject(cpu.layer_norm_parameter_gradients(cache, swapped), EngineErrorCode::shape_mismatch);
    reject(cpu.layer_norm_parameter_gradients(cache, strided), EngineErrorCode::unsupported_layout);
    reject(cpu.layer_norm_parameter_gradients(take(cpu.slice_view(cache, 2, 3, 4, -1)), x), EngineErrorCode::unsupported_layout);
    constexpr auto width = std::numeric_limits<std::size_t>::max() / sizeof(double) + 1;
    const auto empty = take(cpu.zeros<double>(shape({0, width})));
    const auto empty_cache = take(cpu.zeros<double>(shape({0, width + 1})));
    reject(cpu.layer_norm_parameter_gradients(empty_cache, empty), EngineErrorCode::size_overflow);
    const auto foreign = take(CpuEngine::create());
    const auto y = take(foreign.zeros<double>(x.layout().shape()));
    reject(cpu.layer_norm_parameter_gradients(cache, y), EngineErrorCode::device_mismatch);
    reject(layer.forward(cpu, y), EngineErrorCode::device_mismatch);
    reject(layer.backward(cpu, pass, y), EngineErrorCode::device_mismatch);
    reject(Norm::create(foreign, gamma, beta), EngineErrorCode::device_mismatch);
    reject(layer.make_parameters(foreign), EngineErrorCode::device_mismatch);
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create(4));
    test_gradients<double>(cpu, 3e-9);
    test_gradients<float>(cpu, 1e-5);
    test_gradients<neuralforge::f16>(cpu, 0.004);
    test_wide_rows(cpu);
    test_parameter_gradients(cpu);
    test_boundaries(cpu);
    test_training(cpu);
    test_pre_norm_attention(cpu);
    test_large_offset(cpu);
    test_half_cache(cpu);
    test_extremes<float>(cpu);
    test_extremes<double>(cpu);
    test_validation(cpu);
}
