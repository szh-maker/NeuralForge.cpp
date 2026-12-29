#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/layer_norm.h>

#include "attention_test_support.h"

namespace layer_norm_test {

using namespace attention_test_support;
using neuralforge::EngineResult;
using neuralforge::LayerNorm;

template<typename T, typename Engine>
void test_gradients(const Engine& engine, double tolerance) {
    using Acc = neuralforge::accumulator_t<T>;
    constexpr std::size_t width = 5;
    constexpr Acc epsilon = Acc{0.0625};
    const auto dims = shape({2, 2, width});
    const auto parameters = shape({1, width});
    // 第一行方差为零，第二个特征的缩放系数为零，所有输入均可用 f16 精确表示。
    std::array x{2., 2., 2., 2., 2., 0.25, -0.5, 1., 3., -2.,
                 -1., 3., -2., 0., 1., 0.5, -0.5, 0., 0., -0.25};
    std::array gamma{-1.5, 0., 0.25, 1., 1.25};
    std::array beta{0.5, 0.125, -0.75, 2., -1.};
    constexpr std::array dy{1., -0.5, 0.75, 0., -0.25, -1., 0., 0.25, 0.5, -0.75,
                            0., -1., 1., 0.25, 0.5, -0.5, 0.25, 0.5, 0.5, 1.};
    const auto upload = [&](const auto& values, const Shape& target, std::size_t offset) {
        std::vector<T> padded(offset, T{17});
        for (double value : values) {
            padded.emplace_back(static_cast<float>(value));
        }
        const auto all = take(engine.template from_host<T>(shape({padded.size()}), padded));
        const auto slice = take(engine.slice_view(all, 0, offset, values.size()));
        return take(engine.reshape_view(slice, target));
    };
    const auto layer = take(LayerNorm<T>::create(engine, upload(gamma, parameters, 1), upload(beta, parameters, 2), epsilon));
    const auto input = upload(x, dims, 3);
    const auto upstream = upload(dy, dims, 4);
    std::optional<Tensor<T>> output;
    std::optional<typename LayerNorm<T>::Gradients> gradients;
    const auto train = [&]() -> EngineResult<void> {
        auto pass = take(layer.forward_train(engine, input));
        output.emplace(std::move(pass.output));
        gradients.emplace(take(layer.backward(engine, pass, upstream)));
        return {};
    };
    if constexpr (requires { engine.with_command_batch(train); }) {
        check(engine.with_command_batch(train) && output && gradients, "encode LayerNorm forward and backward in one batch");
    } else {
        check(train().has_value(), "run LayerNorm training");
    }

    // 直接用双精度计算每行的总体方差。中心差分只调用这份独立的前向参考。
    const auto reference = [&] {
        std::array<double, x.size()> y{};
        for (std::size_t row = 0; row < x.size(); row += width) {
            double sum = 0., squares = 0.;
            for (std::size_t i = row; i < row + width; ++i) {
                sum += x[i];
            }
            const double mean = sum / width;
            for (std::size_t i = row; i < row + width; ++i) {
                squares += (x[i] - mean) * (x[i] - mean);
            }
            const double stddev = std::sqrt(squares / width + epsilon);
            for (std::size_t j = 0; j < width; ++j) {
                y[row + j] = (x[row + j] - mean) / stddev * gamma[j] + beta[j];
            }
        }
        return y;
    };
    const auto expected = reference();
    const auto inference = take(layer.forward(engine, input));
    const auto& trained = *output;
    for (const auto* y : {&inference, &trained}) {
        check(y->layout().shape() == dims && y->layout().is_contiguous() && engine.check_disjoint(input, *y),
              "independent contiguous LayerNorm output");
        const auto values = read(engine, *y);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            check(std::abs(static_cast<Acc>(values[i]) - expected[i]) < tolerance, "per-token affine normalization");
        }
    }
    const auto objective = [&] {
        const auto y = reference();
        return std::inner_product(y.begin(), y.end(), dy.begin(), 0.);
    };
    const auto compare = [&](auto& values, const Tensor<T>& gradient, const Shape& target) {
        check(gradient.layout().shape() == target && gradient.layout().is_contiguous(), "LayerNorm gradient layout");
        const auto actual = read(engine, gradient);
        constexpr double step = 1e-5;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto value = values[i];
            values[i] = value + step;
            const double plus = objective();
            values[i] = value - step;
            const double minus = objective();
            values[i] = value;
            const double derivative = (plus - minus) / (2 * step);
            check(std::abs(static_cast<Acc>(actual[i]) - derivative) < tolerance, "LayerNorm central difference");
        }
    };
    compare(x, gradients->dx, dims);
    compare(gamma, gradients->dparams[0], parameters);
    compare(beta, gradients->dparams[1], parameters);
}

template<typename Engine>
void test_wide_rows(const Engine& engine) {
    // 宽度超过一个 Metal 线程组的容量，方差远小于均值的平方。
    constexpr std::size_t width = 513;
    const auto dims = shape({2, 3, 7, width});
    const auto layer = take(LayerNorm<float>::create(engine, width, 0.25f));
    std::vector<float> data(dims.numel()), upstream(dims.numel());
    for (std::size_t i = 0; i < data.size(); ++i) {
        const auto col = i % width;
        data[i] = (i / width % 2 ? -1e6f : 1e6f) + (static_cast<float>(col) - 256.f);
        upstream[i] = col == 0 ? 1.f : 0.f;
    }
    const auto x = take(engine.template from_host<float>(dims, data));
    const auto dy = take(engine.template from_host<float>(dims, upstream));
    const auto pass = take(layer.forward_train(engine, x));
    const auto gradients = take(layer.backward(engine, pass, dy));
    const auto y = read(engine, pass.output);
    const auto dx = read(engine, gradients.dx);
    const auto dg = read(engine, gradients.dparams[0]);
    const auto db = read(engine, gradients.dparams[1]);
    check(y.size() == dims.numel() && dx.size() == y.size() && dg.size() == width && db.size() == width,
          "one result per value and one parameter gradient per feature");
    // 连续整数的总体方差为 (C² - 1) / 12。每行只有第一个位置收到上游梯度。
    const double inv = 1. / std::sqrt((width * width - 1) / 12. + 0.25);
    const double first = -256. * inv;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double expected = (static_cast<double>(i % width) - 256.) * inv;
        const double gradient = (upstream[i] - (1. + expected * first) / width) * inv;
        check(std::abs(y[i] - expected) < 2e-5 && std::abs(dx[i] - gradient) < 1e-7,
              "wide rows preserve low-variance features and input gradients");
    }
    for (std::size_t j = 0; j < width; ++j) {
        const double count = j == 0 ? static_cast<double>(data.size() / width) : 0.;
        check(std::abs(dg[j] - count * first) < 1e-4 && db[j] == count, "sum over every leading dimension");
    }
}

template<typename Engine>
void test_parameter_gradients(const Engine& engine) {
    // 每行都是 -18 到 18 的排列加上偏置。总体方差 114，令标准差分母为 16。
    constexpr std::size_t rows = 65, width = 37;
    const auto dims = shape({rows + 1, width});
    const auto layer = take(LayerNorm<float>::create(engine, width, 142.f));
    std::vector<float> data(dims.numel()), upstream(dims.numel()), dg(width), db(width);
    for (std::size_t i = 0; i < data.size(); ++i) {
        const auto col = i % width;
        const float centered = static_cast<float>((i / width + col) % width) - 18.f;
        data[i] = 100.f + centered;
        upstream[i] = (static_cast<float>(i % 7) - 3.f) / 4.f;
        if (i >= width) {
            dg[col] += upstream[i] * centered / 16.f;
            db[col] += upstream[i];
        }
    }
    // 跳过首行，缓存和 dY 的偏移量分别为 38 和 37，最后一个分块只有 1 行、5 列。
    const auto x = take(engine.template from_host<float>(dims, data));
    const auto pass = take(engine.layer_norm_train(x, layer.gamma(), layer.beta(), layer.epsilon()));
    const auto cache = take(engine.slice_view(pass.cache, 0, 1, rows));
    const auto padded = take(engine.template from_host<float>(dims, upstream));
    const auto dy = take(engine.slice_view(padded, 0, 1, rows));
    const auto params = take(engine.layer_norm_parameter_gradients(cache, dy));
    const auto full = take(engine.layer_norm_backward(cache, layer.gamma(), dy));
    for (std::size_t i = 0; i < params.size(); ++i) {
        const auto values = read(engine, params[i]);
        check(params[i].layout().shape() == shape({1, width}) && values == read(engine, full.dparams[i]),
              "standalone parameter gradients match full backward");
        const auto& expected = i == 0 ? dg : db;
        for (std::size_t j = 0; j < width; ++j) {
            check(std::abs(values[j] - expected[j]) < 1e-5f, "include the last partial row and feature blocks");
        }
    }
}

template<typename Engine>
void test_boundaries(const Engine& engine) {
    const auto single = take(LayerNorm<float>::create(engine, 1));
    const auto x = take(engine.template from_host<float>(shape({1}), std::array{7.f}));
    const auto dy = take(engine.template from_host<float>(shape({1}), std::array{-3.f}));
    const auto pass = take(single.forward_train(engine, x));
    const auto g = take(single.backward(engine, pass, dy));
    check(read(engine, pass.output) == std::vector{0.f} && read(engine, g.dx) == std::vector{0.f} &&
          read(engine, g.dparams[0]) == std::vector{0.f} && read(engine, g.dparams[1]) == std::vector{-3.f},
          "a one-feature token only contributes to beta");

    const auto layer = take(LayerNorm<float>::create(engine, 3));
    const auto empty = take(engine.template zeros<float>(shape({2, 0, 3})));
    const auto saved = take(layer.forward_train(engine, empty));
    const auto gradients = take(layer.backward(engine, saved, empty));
    check(saved.output.layout().shape() == empty.layout().shape() && gradients.dx.layout().shape() == empty.layout().shape(),
          "preserve empty leading dimensions");
    const auto cache = take(engine.template zeros<float>(shape({2, 0, 4})));
    const auto params = take(engine.layer_norm_parameter_gradients(cache, empty));
    for (const auto* group : {&gradients.dparams, &params}) {
        for (const auto& gradient : *group) {
            check(gradient.layout().shape() == shape({1, 3}) && read(engine, gradient) == std::vector<float>(3),
                  "zero rows produce zero parameter gradients");
        }
    }
}

template<typename T, typename Engine>
void test_extremes(const Engine& engine) {
    constexpr auto max = std::numeric_limits<T>::max();
    const auto layer = take(LayerNorm<T>::create(engine, 4));
    const auto x = take(engine.template from_host<T>(shape({2, 4}), std::array{max, -max, max, -max, max, max, max, max}));
    const auto y = read(engine, take(layer.forward(engine, x)));
    check(y.size() == 8, "two normalized rows");
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double expected = i < 4 ? (i % 2 == 0 ? 1. : -1.) : 0.;
        check(std::abs(y[i] - expected) < 1e-6, "finite normalized values when sums and squares would overflow");
    }
    const auto equal = take(engine.template zeros<T>(shape({1, 3})));
    const auto norm = take(LayerNorm<T>::create(engine, 3, T{1}));
    const auto pass = take(norm.forward_train(engine, equal));
    const auto dy = take(engine.template from_host<T>(shape({1, 3}), std::array{max, T{}, T{}}));
    const auto dx = read(engine, take(norm.backward(engine, pass, dy)).dx);
    for (std::size_t i = 0; i < 3; ++i) {
        const double expected = i == 0 ? 2. / 3. : -1. / 3.;
        check(std::abs(dx[i] / max - expected) < 1e-6, "finite input gradients when shifted upstream sums overflow");
    }

    // 梯度总和为 -max，第二个元素减去均值后超出范围，乘以标准差倒数后又可表示。
    const auto flat = take(engine.template zeros<T>(shape({1, 4})));
    const auto constant = take(engine.layer_norm_train(flat, layer.gamma(), layer.beta(), T{4}));
    const auto signed_dy = take(engine.template from_host<T>(shape({1, 4}), std::array{T{}, max, -max, -max}));
    const auto centered = read(engine, take(engine.layer_norm_backward(constant.cache, layer.gamma(), signed_dy)).dx);
    constexpr std::array expected_dx{0.125, 0.625, -0.375, -0.375};
    for (std::size_t i = 0; i < centered.size(); ++i) {
        check(std::abs(centered[i] / max - expected_dx[i]) < 1e-6, "finite input gradients after centering");
    }

    // dy * gamma 中的 a² 溢出，但投影项为零，除以标准差后 dX / a 趋于 [1,-2,1] / sqrt(6)。
    const auto a = std::ldexp(T{1}, std::is_same_v<T, float> ? 100 : 650);
    const auto row = shape({1, 3});
    const auto input = take(engine.template from_host<T>(row, std::array{-a, T{}, a}));
    const auto scale = take(engine.template from_host<T>(row, std::array{a, a, a}));
    const auto upstream = take(engine.template from_host<T>(row, std::array{a, T{}, a}));
    const auto saved = take(engine.layer_norm_train(input, scale, norm.beta(), norm.epsilon()));
    const auto gradient = read(engine, take(engine.layer_norm_backward(saved.cache, scale, upstream)).dx);
    for (std::size_t i = 0; i < 3; ++i) {
        const double expected = (i == 1 ? -2. : 1.) / std::sqrt(6.);
        check(std::abs(gradient[i] / a - expected) < 1e-6, "finite input gradients when dy times gamma overflows");
    }

    // z = ±1/2。每八行换号，串行、按列和分块归约的同号部分和都会溢出，最终应精确抵消。
    const auto peak = std::ldexp(T{1}, std::numeric_limits<T>::max_exponent - 1);
    for (const std::size_t width : {2u, 32u}) {
        const auto dims = shape({64, width});
        const auto affine = take(LayerNorm<T>::create(engine, width, T{3}));
        std::vector<T> values(dims.numel()), derivatives(dims.numel());
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = i % 2 ? T{1} : T{-1};
            derivatives[i] = i / width / 8 % 2 ? -peak : peak;
        }
        const auto tokens = take(engine.template from_host<T>(dims, values));
        const auto incoming = take(engine.template from_host<T>(dims, derivatives));
        const auto training = take(engine.layer_norm_train(tokens, affine.gamma(), affine.beta(), affine.epsilon()));
        const auto params = take(engine.layer_norm_parameter_gradients(training.cache, incoming));
        for (const auto& param : params) {
            check(read(engine, param) == std::vector<T>(width), "cancel overflowing partial parameter gradients");
        }
    }
}

} // namespace layer_norm_test
