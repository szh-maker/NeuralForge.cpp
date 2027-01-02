#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <random>
#include <source_location>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/model/gpt_config.h>
#include <neuralforge/model/transformer_block.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/nn/embedding.h>
#include <neuralforge/nn/layer_norm.h>
#include <neuralforge/nn/lm_head.h>
#include <neuralforge/optim/sgd.h>

#include "attention_test_support.h"

namespace gpt_test {

using namespace attention_test_support;
using neuralforge::GPT;
using neuralforge::GPTConfig;

inline void reject(const auto& result, EngineErrorCode code, std::source_location where = std::source_location::current()) {
    check(!result && result.error().code == code, "GPT validation error", where);
}

inline std::vector<double> finite_difference(const neuralforge::CpuEngine& cpu, Tensor<double>& weight, const auto& objective) {
    auto values = read(cpu, weight);
    std::vector<double> result(values.size());
    constexpr double step = 1e-6;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double saved = values[i];
        values[i] = saved + step;
        check(cpu.write(weight, values).has_value(), "increase reference weight");
        const double plus = objective();
        values[i] = saved - step;
        check(cpu.write(weight, values).has_value(), "decrease reference weight");
        const double minus = objective();
        values[i] = saved;
        result[i] = (plus - minus) / (2 * step);
    }
    check(cpu.write(weight, values).has_value(), "restore reference weight");
    return result;
}

template<typename T, typename Engine>
void test_training(const Engine& engine, bool tied, double tolerance) {
    const GPTConfig config{.vocab_size = 5, .block_size = 4, .num_layers = 2, .num_heads = 2,
                           .embed_dim = 4, .hidden_dim = 5, .tie_weights = tied};
    std::mt19937_64 rng{19}, reference_rng{19};
    const auto model = take(GPT<T>::create(engine, config, rng));
    auto params = take(model.make_parameters(engine));
    const auto handles = take(model.parameter_values(engine));
    check(handles.size() == params.size(), "parameter values count each shared weight once");

    // 独立拼接双精度前向。显式给出位置和下一词标签，第二个样本从位置零重新开始。
    const auto cpu = take(neuralforge::CpuEngine::create());
    constexpr std::array<std::size_t, 6> tokens{0, 1, 2, 2, 1, 3};
    constexpr std::array<std::size_t, 6> targets{1, 2, 4, 1, 3, 0};
    const auto words = take(neuralforge::Embedding<double>::create(cpu, 5, 4, reference_rng));
    const auto positions = take(neuralforge::Embedding<double>::create(cpu, 4, 4, reference_rng));
    const auto first = take(neuralforge::TransformerBlock<double>::create(cpu, 4, 2, 5, reference_rng));
    const auto second = take(neuralforge::TransformerBlock<double>::create(cpu, 4, 2, 5, reference_rng));
    const auto norm = take(neuralforge::LayerNorm<double>::create(cpu, 4));
    const auto head = take(tied ? neuralforge::LMHead<double>::tie(cpu, words)
                                : neuralforge::LMHead<double>::create(cpu, 5, 4, reference_rng));
    const auto ids_ref = take(cpu.from_host<std::size_t>(shape({2, 3}), tokens));
    const auto offsets = take(cpu.from_host<std::size_t>(shape({2, 3}), std::array<std::size_t, 6>{0, 1, 2, 0, 1, 2}));
    const auto labels_ref = take(cpu.from_host<std::size_t>(shape({1, 6}), targets));
    const auto reference = [&] {
        auto x = take(words.forward(cpu, ids_ref));
        check(cpu.add_inplace(x, take(positions.forward(cpu, offsets))).has_value(), "add positional vectors");
        const auto h = take(second.forward(cpu, take(first.forward(cpu, x))));
        return take(head.forward(cpu, take(norm.forward(cpu, h))));
    };
    const auto objective = [&] {
        const auto scores = take(head.logits_view(cpu, reference()));
        return take(neuralforge::CrossEntropyLoss<double>{}.forward(cpu, scores, labels_ref));
    };
    std::vector<Tensor<double>> weights;
    const auto collect = [&](const auto& layer) {
        for (const auto& param : take(layer.make_parameters(cpu))) {
            weights.push_back(param.value());
        }
    };
    collect(words);
    collect(positions);
    collect(first);
    collect(second);
    collect(norm);
    if (!tied) {
        collect(head);
    }
    check(rng == reference_rng && params.size() == weights.size() && params.size() == (tied ? 28u : 29u),
          "initialize two independent blocks and register each parameter once");
    std::size_t count = 0;
    for (std::size_t i = 0; i < params.size(); ++i) {
        const auto& value = params[i].value();
        const auto& layout = handles[i].layout();
        check(layout.shape() == value.layout().shape() && layout.offset() == value.layout().offset() && layout.is_contiguous(),
              "value handles preserve parameter layouts");
        reject(engine.check_disjoint(handles[i], value), EngineErrorCode::overlapping_write);
        count += value.layout().shape().numel();
        const auto actual = read(engine, value);
        auto expected = read(cpu, weights[i]);
        check(value.layout().shape() == weights[i].layout().shape(), "parameter shapes match the component sequence");
        for (std::size_t j = 0; j < expected.size(); ++j) {
            expected[j] = static_cast<T>(expected[j]);
            check(actual[j] == expected[j], "parameter order and initialization");
        }
        check(cpu.write(weights[i], expected).has_value(), "use rounded initialization for double reference");
        for (std::size_t j = 0; j < i; ++j) {
            check(engine.check_disjoint(value, params[j].value()).has_value(), "registered weights are independent");
        }
    }
    check(model.parameter_count() == count, "count scalars including the head only when independent");

    const auto padded = take(engine.template from_host<std::size_t>(shape({7}), std::array<std::size_t, 7>{99, 0, 1, 2, 2, 1, 3}));
    auto ids = take(engine.reshape_view(take(engine.slice_view(padded, 0, 1, 6)), shape({2, 3})));
    const auto labels = take(engine.template from_host<std::size_t>(shape({1, 6}), targets));
    const auto inference = take(model.forward(engine, ids));
    auto pass = take(model.forward_train(engine, ids));
    const auto output = std::move(pass.output);
    const auto expected = read(cpu, reference());
    for (const auto* result : {&inference, &output}) {
        check(result->layout().shape() == shape({2, 3, 5}) && result->layout().is_contiguous(), "contiguous [B,T,V] logits");
        const auto values = read(engine, *result);
        for (std::size_t i = 0; i < values.size(); ++i) {
            check(std::abs(values[i] - expected[i]) < tolerance, "two-block GPT logits");
        }
    }
    const neuralforge::CrossEntropyLoss<T> loss;
    const auto scores = take(model.logits_view(engine, output));
    check(scores.layout().shape() == shape({5, 6}), "one column per token");
    reject(engine.check_disjoint(take(engine.transpose_view(scores)), output), EngineErrorCode::overlapping_write);
    const auto batch = take(loss.forward_backward(engine, scores, labels));
    check(std::abs(batch.loss - objective()) < tolerance, "next-token cross entropy");
    check(engine.zero_inplace(ids).has_value(), "reuse ID storage after training forward");
    const auto copy = model;
    const auto gradients = take(copy.backward_columns(engine, pass, batch.gradient));
    const auto rows = read(engine, take(engine.transpose_view(batch.gradient)));
    const auto dy = take(engine.template from_host<T>(output.layout().shape(), rows));
    const auto repeated = take(model.backward(engine, pass, dy));
    check(gradients.size() == weights.size() && repeated.size() == weights.size() && rows == read(engine, dy),
          "both backward paths preserve the upstream gradient and return all parameter gradients");

    // 共享模式只扰动词表一次，差分自然包含查表与输出投影的两份贡献。
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto& dims = weights[i].layout().shape();
        check(gradients[i].layout().shape() == dims && repeated[i].layout().shape() == dims &&
              engine.check_disjoint(gradients[i], repeated[i]), "independent gradients in parameter order");
        const auto columns_grad = read(engine, gradients[i]);
        const auto dense_grad = read(engine, repeated[i]);
        const auto numerical = finite_difference(cpu, weights[i], objective);
        for (std::size_t j = 0; j < numerical.size(); ++j) {
            check(std::abs(columns_grad[j] - numerical[j]) < tolerance && std::abs(dense_grad[j] - numerical[j]) < tolerance,
                  "GPT central difference for both backward paths");
        }
    }

    const auto optimizer = take(neuralforge::SGD<T>::create(static_cast<T>(1e-4)));
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(optimizer.step(engine, params[i], gradients[i]).has_value(), "one SGD update per parameter");
    }
    check(engine.write(ids, tokens).has_value(), "restore token IDs");
    const auto updated = take(model.logits_view(engine, take(model.forward(engine, ids))));
    check(take(loss.forward(engine, updated, labels)) < batch.loss, "SGD decreases next-token loss");
}

template<typename Engine>
void test_validation(const Engine& engine, const Engine& other) {
    using Model = GPT<float>;
    static_assert(!std::is_copy_constructible_v<Model::TrainingPass>);
    std::mt19937_64 rng{37};
    const GPTConfig config{.vocab_size = 5, .block_size = 3, .num_layers = 1, .num_heads = 2, .embed_dim = 4};
    const auto model = take(Model::create(engine, config, rng));
    check(model.config().hidden_dim == 16 && model.config().tie_weights, "resolved GPT defaults");
    const auto ids = take(engine.template zeros<std::size_t>(shape({2, 3})));
    auto original = take(model.forward_train(engine, ids));
    const auto pass = std::move(original);
    const auto& dy = pass.output;
    const auto columns = take(model.logits_view(engine, dy));
    reject(model.backward(engine, original, dy), EngineErrorCode::invalid_argument);
    reject(model.backward_columns(engine, original, columns), EngineErrorCode::invalid_argument);
    const auto second = take(Model::create(engine, config, rng));
    reject(second.backward(engine, pass, dy), EngineErrorCode::invalid_argument);
    reject(second.backward_columns(engine, pass, columns), EngineErrorCode::invalid_argument);
    reject(model.forward(engine, take(engine.reshape_view(ids, shape({6})))), EngineErrorCode::layout_error);
    reject(model.forward_train(engine, take(engine.slice_view(ids, 1, 2, 3, -1))), EngineErrorCode::unsupported_layout);
    reject(model.forward(engine, take(engine.template zeros<std::size_t>(shape({2, 0})))), EngineErrorCode::empty_reduction);
    reject(model.forward_train(engine, take(engine.template zeros<std::size_t>(shape({2, 4})))), EngineErrorCode::shape_mismatch);
    const auto invalid = take(engine.template from_host<std::size_t>(shape({1, 2}), std::array<std::size_t, 2>{0, 5}));
    reject(model.forward(engine, invalid), EngineErrorCode::invalid_argument);
    reject(model.forward_train(engine, invalid), EngineErrorCode::invalid_argument);
    reject(model.backward(engine, pass, take(engine.reshape_view(dy, shape({3, 2, 5})))), EngineErrorCode::shape_mismatch);
    reject(model.backward_columns(engine, pass, take(engine.transpose_view(columns))), EngineErrorCode::shape_mismatch);
    reject(model.logits_view(engine, columns), EngineErrorCode::layout_error);
    reject(model.forward(engine, take(other.template zeros<std::size_t>(shape({2, 3})))), EngineErrorCode::device_mismatch);
    reject(model.forward_train(other, ids), EngineErrorCode::device_mismatch);
    reject(model.make_parameters(other), EngineErrorCode::device_mismatch);
    reject(model.parameter_values(other), EngineErrorCode::device_mismatch);
    reject(model.backward(engine, pass, take(other.template zeros<float>(dy.layout().shape()))), EngineErrorCode::device_mismatch);

    const auto empty = take(model.forward_train(engine, take(engine.template zeros<std::size_t>(shape({0, 3})))));
    check(empty.output.layout().shape() == shape({0, 3, 5}), "preserve empty batch");
    const auto gradients = take(model.backward(engine, empty, empty.output));
    check(gradients.size() == 16, "one gradient per parameter for an empty batch");
    for (const auto& gradient : gradients) {
        check(read(engine, gradient) == std::vector<float>(gradient.layout().shape().numel()), "empty batch contributes zero");
    }
}

} // namespace gpt_test
