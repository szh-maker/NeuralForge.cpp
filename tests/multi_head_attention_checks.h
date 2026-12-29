#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/multi_head_attention.h>

#include "attention_test_support.h"

namespace multi_head_attention_test {

using namespace attention_test_support;
using neuralforge::EngineResult;
using neuralforge::Linear;
using neuralforge::MultiHeadAttention;

// 两个批次各有两个位置，每个位置分两头，每头两个特征。所有输入均能由 f16 精确表示。
template<typename T, typename Engine>
void test_projection(const Engine& engine, double tolerance) {
    std::mt19937 rng(5489);
    const auto data = [&](std::size_t size) {
        std::vector<double> result(size);
        for (auto& value : result) {
            value = (static_cast<int>(rng() % 13) - 6) / 8.;
        }
        return result;
    };
    auto x = data(16), w = data(48), b = data(12), wo = data(16), bo = data(4);
    const auto dy = data(16);

    // 直接按头读取投影行。第一项只看自身，第二项用两项得分之差的 sigmoid 计算权重。
    const auto reference = [&] {
        std::array<double, 16> y{};
        for (std::size_t base : {0u, 8u}) {
            const auto project = [&](std::size_t token, std::size_t row) {
                double value = b[row];
                for (std::size_t i = 0; i < 4; ++i) {
                    value += w[4 * row + i] * x[base + 4 * token + i];
                }
                return value;
            };
            std::array<double, 8> joined{};
            for (std::size_t h = 0; h < 2; ++h) {
                double delta = 0.;
                for (std::size_t d = 0; d < 2; ++d) {
                    const auto q = h * 6 + d, k = q + 2;
                    delta += project(1, q) * (project(1, k) - project(0, k));
                }
                const double p = 1. / (1. + std::exp(-delta / std::sqrt(2.)));
                for (std::size_t d = 0; d < 2; ++d) {
                    const auto v = h * 6 + 4 + d;
                    joined[h * 2 + d] = project(0, v);
                    joined[4 + h * 2 + d] = (1. - p) * project(0, v) + p * project(1, v);
                }
            }
            for (std::size_t i = 0; i < 8; ++i) {
                y[base + i] = bo[i % 4];
                for (std::size_t j = 0; j < 4; ++j) {
                    y[base + i] += wo[(i % 4) * 4 + j] * joined[(i / 4) * 4 + j];
                }
            }
        }
        return y;
    };

    const auto upload = [&](const Shape& dims, const std::vector<double>& values) {
        std::vector<T> converted;
        for (double value : values) {
            converted.emplace_back(static_cast<float>(value));
        }
        return take(engine.template from_host<T>(dims, converted));
    };
    const auto qkv = take(Linear<T>::create(engine, upload(shape({12, 4}), w), upload(shape({12, 1}), b)));
    const auto out = take(Linear<T>::create(engine, upload(shape({4, 4}), wo), upload(shape({4, 1}), bo)));
    const auto layer = take(MultiHeadAttention<T>::create(engine, qkv, out, 2));
    const auto dims = shape({2, 2, 4});
    const auto tokens = [&](const std::vector<double>& values) {
        std::vector<double> padded(8, 17.);
        padded.insert(padded.end(), values.begin(), values.end());
        return take(engine.slice_view(upload(shape({3, 2, 4}), padded), 0, 1, 2));
    };
    const auto input = tokens(x), upstream = tokens(dy);
    std::optional<Tensor<T>> output;
    std::optional<typename MultiHeadAttention<T>::Gradients> gradients;
    const auto train = [&]() -> EngineResult<void> {
        auto pass = take(layer.forward_train(engine, input));
        output.emplace(std::move(pass.output));
        gradients.emplace(take(layer.backward(engine, pass, upstream)));
        return {};
    };
    if constexpr (requires { engine.with_command_batch(train); }) {
        check(engine.with_command_batch(train) && output && gradients, "encode both projections and attention in one command batch");
    } else {
        check(train().has_value(), "train multi-head attention");
    }
    const auto inference = take(layer.forward(engine, input));
    const auto expected = reference();
    const auto actual = read(engine, *output);
    check(output->layout().shape() == dims && output->layout().is_contiguous() && read(engine, inference) == actual,
          "training and inference produce the same token layout and values");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        check(std::abs(static_cast<neuralforge::accumulator_t<T>>(actual[i]) - expected[i]) < tolerance, "two-head reference output");
    }

    // 对独立参考计算中心差分，避免被测前向和反向共享错误的参数布局。
    const auto objective = [&] {
        const auto y = reference();
        return std::inner_product(y.begin(), y.end(), dy.begin(), 0.);
    };
    const auto compare = [&](std::vector<double>& values, const Tensor<T>& gradient, const Shape& target) {
        check(gradient.layout().shape() == target && gradient.layout().is_contiguous(), "contiguous gradient in source shape");
        const auto grad = read(engine, gradient);
        constexpr double step = 1e-5;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double original = values[i];
            values[i] = original + step;
            const double plus = objective();
            values[i] = original - step;
            const double minus = objective();
            values[i] = original;
            const double derivative = (plus - minus) / (2 * step);
            check(std::abs(static_cast<neuralforge::accumulator_t<T>>(grad[i]) - derivative) < tolerance, "multi-head central difference");
        }
    };
    compare(x, gradients->dx, dims);
    compare(w, gradients->dparams[0], qkv.weight().layout().shape());
    compare(b, gradients->dparams[1], qkv.bias().layout().shape());
    compare(wo, gradients->dparams[2], out.weight().layout().shape());
    compare(bo, gradients->dparams[3], out.bias().layout().shape());
}

} // namespace multi_head_attention_test
