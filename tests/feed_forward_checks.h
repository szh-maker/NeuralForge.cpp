#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <numbers>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/feed_forward.h>
#include <neuralforge/nn/linear.h>

#include "attention_test_support.h"

namespace feed_forward_test {

using namespace attention_test_support;
using neuralforge::EngineResult;
using neuralforge::FeedForward;
using neuralforge::Linear;

template<typename T, typename Engine>
void test_gradients(const Engine& engine, double tolerance) {
    using Acc = neuralforge::accumulator_t<T>;
    // 两个批次各有三个 token，C = 2，H = 3。数据均可由 f16 精确表示。
    std::array x{0.5, -0.25, -1., 0.75, 1., 1.5, -0.5, -1., 0.25, -0.75, -1.5, 0.5};
    std::array w1{0.5, -0.75, 0.25, 0.5, -1., 0.125};
    std::array b1{0.25, -0.5, 0.125};
    std::array w2{0.75, -0.5, -0.25, 0.125, 0.5, 0.375};
    std::array b2{-0.25, 0.5};
    constexpr std::array dy{-0.5, 0.75, 1., -0.25, -0.125, 0.625, -0.5, -1., 0.75, -0.25, 0.25, 0.75};
    const auto dims = shape({2, 3, 2});
    const auto upload = [&](const Shape& target, const auto& values, std::size_t offset = 0) {
        std::vector<T> data(offset, T{17});
        for (double value : values) {
            data.emplace_back(static_cast<float>(value));
        }
        const auto packed = take(engine.template from_host<T>(shape({data.size()}), data));
        const auto slice = take(engine.slice_view(packed, 0, offset, values.size()));
        return take(engine.reshape_view(slice, target));
    };
    const auto up = take(Linear<T>::create(engine, upload(shape({3, 2}), w1), upload(shape({3, 1}), b1)));
    const auto down = take(Linear<T>::create(engine, upload(shape({2, 3}), w2), upload(shape({2, 1}), b2)));
    const auto layer = take(FeedForward<T>::create(engine, up, down));
    const auto input = upload(dims, x, 1), upstream = upload(dims, dy, 3);
    std::optional<Tensor<T>> output;
    std::optional<typename FeedForward<T>::Gradients> gradients;
    const auto train = [&]() -> EngineResult<void> {
        auto pass = take(layer.forward_train(engine, input));
        output.emplace(std::move(pass.output));
        gradients.emplace(take(layer.backward(engine, pass, upstream)));
        return {};
    };
    if constexpr (requires { engine.with_command_batch(train); }) {
        check(engine.with_command_batch(train) && output && gradients, "encode FeedForward training in one command batch");
    } else {
        check(train().has_value(), "train FeedForward after moving out the output");
    }

    // 独立计算每个 token 的两个仿射变换和 tanh GELU，中心差分只调用此参考。
    const auto reference = [&] {
        std::array<double, x.size()> y{};
        for (std::size_t base = 0; base < x.size(); base += 2) {
            std::array<double, 3> hidden{};
            for (std::size_t j = 0; j < hidden.size(); ++j) {
                const double z = b1[j] + w1[2 * j] * x[base] + w1[2 * j + 1] * x[base + 1];
                hidden[j] = 0.5 * z * (1. + std::tanh(std::sqrt(2. / std::numbers::pi) * (z + 0.044715 * z * z * z)));
            }
            for (std::size_t i = 0; i < 2; ++i) {
                y[base + i] = std::inner_product(hidden.begin(), hidden.end(), w2.begin() + 3 * i, b2[i]);
            }
        }
        return y;
    };
    const auto expected = reference();
    const auto inference = take(layer.forward(engine, input));
    const auto& trained = *output;
    for (const auto* result : {&inference, &trained}) {
        check(result->layout().shape() == dims && result->layout().is_contiguous() && engine.check_disjoint(*result, input),
              "independent contiguous FeedForward output");
        const auto actual = read(engine, *result);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            check(std::abs(static_cast<Acc>(actual[i]) - expected[i]) < tolerance, "per-token FeedForward output");
        }
    }
    const auto objective = [&] {
        const auto y = reference();
        return std::inner_product(y.begin(), y.end(), dy.begin(), 0.);
    };
    const auto compare = [&](auto& values, const Tensor<T>& gradient, const Shape& target) {
        check(gradient.layout().shape() == target && gradient.layout().is_contiguous(), "FeedForward gradient layout");
        const auto actual = read(engine, gradient);
        constexpr double step = 1e-5;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double original = values[i];
            values[i] = original + step;
            const double plus = objective();
            values[i] = original - step;
            const double minus = objective();
            values[i] = original;
            const double derivative = (plus - minus) / (2 * step);
            check(std::abs(static_cast<Acc>(actual[i]) - derivative) < tolerance, "FeedForward central difference");
        }
    };
    compare(x, gradients->dx, dims);
    compare(w1, gradients->dparams[0], up.weight().layout().shape());
    compare(b1, gradients->dparams[1], up.bias().layout().shape());
    compare(w2, gradients->dparams[2], down.weight().layout().shape());
    compare(b2, gradients->dparams[3], down.bias().layout().shape());
}

} // namespace feed_forward_test
