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
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/model/transformer_block.h>
#include <neuralforge/nn/feed_forward.h>
#include <neuralforge/nn/layer_norm.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/multi_head_attention.h>

#include "attention_test_support.h"

namespace transformer_block_test {

using namespace attention_test_support;
using neuralforge::EngineResult;
using neuralforge::TransformerBlock;

template<typename T, typename Engine>
void test_gradients(const Engine& engine, double tolerance) {
    using Acc = neuralforge::accumulator_t<T>;
    std::mt19937_64 rng(71);
    const auto block = take(TransformerBlock<T>::create(engine, 4, 2, 5, rng));
    const auto params = take(block.make_parameters(engine));
    static_assert(params.size() == 12);
    const auto cpu = take(neuralforge::CpuEngine::create());

    // 打破两组归一化参数和各层零偏置的对称性。双精度参考使用实际写入的 T 值。
    std::vector<Tensor<double>> p;
    for (const auto& param : params) {
        auto value = param.value();
        auto data = read(engine, value);
        std::vector<double> rounded;
        for (auto& v : data) {
            v = static_cast<T>(static_cast<Acc>(v) + (static_cast<Acc>(rng() % 17) - 8) / 32);
            rounded.push_back(static_cast<Acc>(v));
        }
        check(engine.write(value, data).has_value(), "set TransformerBlock parameters");
        p.push_back(take(cpu.from_host<double>(value.layout().shape(), rounded)));
    }

    const auto dims = shape({2, 2, 4});
    constexpr std::array x{0.5, -0.25, -1., 0.75, 1., 1.5, -0.5, -1.,
                           0.25, -0.75, -1.5, 0.5, -1., 0., 0.25, 1.25};
    constexpr std::array dy{-0.5, 0.75, 1., -0.25, -0.125, 0.625, -0.5, -1.,
                            0.75, -0.25, 0.25, 0.75, -0.5, 1., 0.5, -0.75};
    const auto upload = [&](const auto& values, std::size_t offset) {
        std::vector<T> data(offset, T{17});
        data.insert(data.end(), values.begin(), values.end());
        const auto padded = take(engine.template from_host<T>(shape({data.size()}), data));
        const auto slice = take(engine.slice_view(padded, 0, offset, values.size()));
        return take(engine.reshape_view(slice, dims));
    };
    const auto input = upload(x, 1), upstream = upload(dy, 3);
    std::optional<Tensor<T>> output;
    std::optional<typename TransformerBlock<T>::Gradients> gradients;
    const auto train = [&]() -> EngineResult<void> {
        auto pass = take(block.forward_train(engine, input));
        output.emplace(std::move(pass.output));
        gradients.emplace(take(block.backward(engine, pass, upstream)));
        return {};
    };
    if constexpr (requires { engine.with_command_batch(train); }) {
        check(engine.with_command_batch(train) && output && gradients, "encode TransformerBlock training in one command batch");
    } else {
        check(train().has_value(), "train TransformerBlock after moving out the output");
    }

    // 按参数契约单独组合四个子层，中心差分只调用这条双精度前向路径。
    auto tokens = take(cpu.from_host<double>(dims, x));
    const auto projection = [&](std::size_t i) {
        return take(neuralforge::Linear<double>::create(cpu, p[i], p[i + 1]));
    };
    const auto norm1 = take(neuralforge::LayerNorm<double>::create(cpu, p[0], p[1]));
    const auto attention = take(neuralforge::MultiHeadAttention<double>::create(cpu, projection(2), projection(4), 2));
    const auto norm2 = take(neuralforge::LayerNorm<double>::create(cpu, p[6], p[7]));
    const auto ffn = take(neuralforge::FeedForward<double>::create(cpu, projection(8), projection(10)));
    const auto reference = [&] {
        auto h = take(attention.forward(cpu, take(norm1.forward(cpu, tokens))));
        check(cpu.add_inplace(h, tokens).has_value(), "attention residual");
        auto y = take(ffn.forward(cpu, take(norm2.forward(cpu, h))));
        check(cpu.add_inplace(y, h).has_value(), "feed-forward residual");
        return read(cpu, y);
    };
    const auto expected = reference();
    const auto inference = take(block.forward(engine, input));
    check(read(engine, input) == std::vector<T>(x.begin(), x.end()) && read(engine, upstream) == std::vector<T>(dy.begin(), dy.end()),
          "residuals preserve the input and upstream gradient");
    const auto& trained = *output;
    for (const auto* result : {&inference, &trained}) {
        check(result->layout().shape() == dims && result->layout().is_contiguous() && engine.check_disjoint(*result, input),
              "independent contiguous TransformerBlock output");
        const auto actual = read(engine, *result);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            check(std::abs(static_cast<Acc>(actual[i]) - expected[i]) < tolerance, "Pre-LN TransformerBlock output");
        }
    }

    const auto compare = [&](Tensor<double>& source, const Tensor<T>& gradient) {
        check(gradient.layout().shape() == source.layout().shape() && gradient.layout().is_contiguous(), "TransformerBlock gradient layout");
        const auto actual = read(engine, gradient);
        auto values = read(cpu, source);
        const auto objective = [&] {
            check(cpu.write(source, values).has_value(), "perturb reference tensor");
            const auto y = reference();
            return std::inner_product(y.begin(), y.end(), dy.begin(), 0.);
        };
        constexpr double step = 1e-5;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double original = values[i];
            values[i] = original + step;
            const double plus = objective();
            values[i] = original - step;
            const double minus = objective();
            values[i] = original;
            const double derivative = (plus - minus) / (2 * step);
            check(std::abs(static_cast<Acc>(actual[i]) - derivative) < tolerance, "TransformerBlock central difference");
        }
        check(cpu.write(source, values).has_value(), "restore reference tensor");
    };
    compare(tokens, gradients->dx);
    for (std::size_t i = 0; i < p.size(); ++i) {
        compare(p[i], gradients->dparams[i]);
    }
}

} // namespace transformer_block_test
