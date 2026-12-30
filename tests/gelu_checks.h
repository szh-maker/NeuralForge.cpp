#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/nn/gelu.h>

#include "attention_test_support.h"

namespace gelu_test {

using namespace attention_test_support;
using neuralforge::GELU;

template<typename T, typename Engine>
void test_gradients(const Engine& engine, double tolerance) {
    using Acc = neuralforge::accumulator_t<T>;
    const GELU<T> gelu;
    // 转置后逆序取第 5 到第 1 行，dY 从同一缓冲区的第 1 行广播。
    constexpr std::array<T, 12> data{17, 2, 0.75f, 0.25f, -0.75f, -2, 19, -3, 1.5f, 0, -0.25f, -1};
    const auto packed = take(engine.template from_host<T>(shape({2, 6}), data));
    const auto transposed = take(engine.transpose_view(packed));
    const auto x = take(engine.slice_view(transposed, 0, 5, 5, -1));
    const auto row = take(engine.slice_view(transposed, 0, 1, 1));
    const auto dy = take(engine.broadcast_view(row, shape({5, 2})));
    const auto y = take(gelu.forward(engine, x));
    const auto dx = take(gelu.backward(engine, x, dy));
    for (const auto* result : {&y, &dx}) {
        check(result->layout().shape() == x.layout().shape() && result->layout().is_contiguous()
              && engine.check_disjoint(*result, packed), "independent contiguous GELU result");
    }

    // 用双精度 tanh 前向公式做中心差分，不复用内核的导数。
    const auto reference = [](double v) {
        return 0.5 * v * (1. + std::tanh(std::sqrt(2. / std::numbers::pi) * (v + 0.044715 * v * v * v)));
    };
    const auto values = read(engine, y);
    const auto gradients = read(engine, dx);
    constexpr double step = 1e-5;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto offset = i % 2 * 6;
        const double v = static_cast<Acc>(data[offset + 5 - i / 2]);
        const double upstream = static_cast<Acc>(data[offset + 1]);
        const double expected = reference(v);
        const double grad = upstream * (reference(v + step) - reference(v - step)) / (2 * step);
        check(std::abs(static_cast<Acc>(values[i]) - expected) < tolerance * (1. + std::abs(expected)),
              "tanh GELU on a reversed matrix");
        check(std::abs(static_cast<Acc>(gradients[i]) - grad) < tolerance * (1. + std::abs(grad)),
              "GELU central difference with shared broadcast gradient");
    }
}

template<typename T, typename Engine>
void test_extremes(const Engine& engine) {
    constexpr T limit = std::numeric_limits<T>::max(), inf = std::numeric_limits<T>::infinity();
    constexpr T nan = std::numeric_limits<T>::quiet_NaN();
    // 两处的 exp(2u) 都下溢为零。前者的输出和导数仍是次正规数，后者须先乘上游梯度。
    constexpr T near_tail = std::same_as<T, float> ? -10.7f : static_cast<T>(-21.53);
    constexpr T far_tail = std::same_as<T, float> ? -13 : -26;
    const auto dims = shape({2, 8});
    const auto x = take(engine.template from_host<T>(dims, std::array<T, 16>{
        -inf, -limit, -32, 32, limit, inf, nan, -0.f, 0, 1, -1, -8, near_tail, far_tail, near_tail, far_tail}));
    const auto dy = take(engine.template from_host<T>(dims, std::array<T, 16>{
        nan, inf, -3, -7, 2, 4, 0, -5, 3, nan, inf, 1, limit, -limit, 1, inf}));
    const auto y = read(engine, take(engine.gelu(x)));
    const auto dx = read(engine, take(engine.gelu_backward(x, dy)));
    for (std::size_t i = 0; i < 3; ++i) {
        check(y[i] == 0 && std::signbit(y[i]) && dx[i] == 0, "negative saturation masks nonfinite gradients");
    }
    check(y[3] == 32 && y[4] == limit && y[5] == inf && dx[3] == -7 && dx[4] == 2 && dx[5] == 4,
          "positive saturation preserves the input and upstream gradient");
    check(std::isnan(y[6]) && std::isnan(dx[6]), "NaN input propagates even with zero upstream gradient");
    check(y[7] == 0 && std::signbit(y[7]) && y[8] == 0 && !std::signbit(y[8]) && dx[7] == -2.5 && dx[8] == 1.5,
          "GELU preserves signed zero and has derivative one half at zero");
    check(std::isnan(dx[9]) && dx[10] == -inf, "nonzero derivatives propagate nonfinite gradients with sign");

    // x = -8 时双精度 tanh 也会舍入为 -1。用 1+tanh(z) = exp(z)/cosh(z) 计算参考值。
    const auto reference = [](double v, double upstream) {
        const double scale = std::sqrt(2. / std::numbers::pi);
        const double q = 0.044715 * v * v;
        const double u = v * scale * (1. + q);
        const double c = std::cosh(u);
        const double e = std::exp(u);
        return std::pair{0.5 * v * e / c, (0.5 * upstream / c) * (e + v * scale * (1. + 3 * q) / c)};
    };
    const auto [expected, grad] = reference(-8, 1);
    check(std::abs(y[11] / expected - 1.) < 1e-5 && std::abs(dx[11] / grad - 1.) < 1e-5,
          "retain representable GELU values and gradients in the negative tail");
    constexpr double tolerance = std::same_as<T, float> ? 4e-5 : 1e-11;
    check(std::abs(dx[12] / reference(near_tail, limit).second - 1.) < tolerance &&
          std::abs(dx[13] / reference(far_tail, -limit).second - 1.) < tolerance,
          "retain normal gradients when the unscaled probability underflows");
    check(dx[15] == 0, "a zero tail derivative masks an infinite upstream gradient");
    if constexpr (std::same_as<Engine, neuralforge::CpuEngine>) {
        const auto [value, derivative] = reference(near_tail, 1);
        check(y[14] == static_cast<T>(value) && dx[14] == static_cast<T>(derivative),
              "retain subnormal CPU GELU values and derivatives");
    }
}

template<typename Engine>
void test_inputs(const Engine& engine) {
    const GELU<float> gelu;
    for (const auto& dims : {shape({0, 3}), shape({2, 0})}) {
        const auto x = take(engine.template zeros<float>(dims));
        const auto y = take(gelu.forward(engine, x));
        const auto dx = take(gelu.backward(engine, x, x));
        check(y.layout().shape() == dims && dx.layout().shape() == dims, "preserve empty matrix shapes");
    }
    auto source = take(engine.template zeros<float>(shape({2, 3})));
    const auto x = std::move(source);
    const auto wrong = take(engine.template zeros<float>(shape({3, 2})));
    const auto mismatch = gelu.backward(engine, x, wrong);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "require identical matrix shapes");
    const auto reject = [&](const auto& bad, EngineErrorCode code) {
        const auto y = gelu.forward(engine, bad);
        const auto dx = gelu.backward(engine, bad, x);
        const auto grad = gelu.backward(engine, x, bad);
        check(!y && !dx && !grad && y.error().code == code && dx.error().code == code && grad.error().code == code,
              "validate the input and upstream gradient");
        if (code == EngineErrorCode::layout_error) {
            check(y.error().layout == neuralforge::LayoutError::rank_mismatch && dx.error().layout == y.error().layout
                  && grad.error().layout == y.error().layout, "preserve rank mismatch");
        }
    };
    reject(source, EngineErrorCode::invalid_tensor);
    reject(take(engine.template zeros<float>(shape({6}))), EngineErrorCode::layout_error);
    const auto other = take(neuralforge::CpuEngine::create());
    reject(take(other.zeros<float>(x.layout().shape())), EngineErrorCode::device_mismatch);
}

} // namespace gelu_test
