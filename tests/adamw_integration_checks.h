#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include <neuralforge/engine/engine.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/nn/cross_entropy_loss.h>

#include "adamw_checks.h"

namespace adamw_test {

inline constexpr neuralforge::AdamWUpdate<float> first_update{.5f, .75f, .5f, .25f, .125f, .25f, .875f};

template<typename Engine>
void test_engine_update(const Engine& engine, const Engine& other) {
    using Moments = neuralforge::AdamWMoments<float>;
    const auto source = take(engine.template from_host<float>(shape({6}), std::array{9.f, 2.f, 2.f, 0.f, 0.f, -9.f}));
    const auto slice = [&](std::size_t offset) { return take(engine.slice_view(source, 0, offset, 1)); };
    auto value = slice(1);
    const auto gradient = slice(2);
    Moments moments{slice(3), slice(4)};
    const auto reject_state = [&](Moments state, EngineErrorCode code) {
        reject(engine.adamw_inplace(value, gradient, state, first_update), code);
    };
    reject_state({moments.first, moments.first}, EngineErrorCode::overlapping_write);
    reject_state({value, moments.second}, EngineErrorCode::overlapping_write);
    reject_state({moments.first, gradient}, EngineErrorCode::overlapping_write);
    reject_state({moments.first, take(engine.template zeros<float>(Shape{}))}, EngineErrorCode::shape_mismatch);
    reject_state({moments.first, take(other.template zeros<float>(shape({1})))}, EngineErrorCode::device_mismatch);
    auto invalid = first_update;
    invalid.correction2 = 0;
    reject(engine.adamw_inplace(value, gradient, moments, invalid), EngineErrorCode::invalid_argument);
    invalid = first_update;
    invalid.beta1 = std::numeric_limits<float>::quiet_NaN();
    reject(engine.adamw_inplace(value, gradient, moments, invalid), EngineErrorCode::invalid_argument);
    check(read(engine, source) == std::vector{9.f, 2.f, 2.f, 0.f, 0.f, -9.f}, "no writes on invalid input");

    check(engine.adamw_inplace(value, gradient, moments, first_update).has_value(), "disjoint slices of one allocation");
    const auto result = read(engine, source);
    check(result[0] == 9.f && result[5] == -9.f && result[2] == 2.f, "preserve padding and gradient");
    check(result[3] == 1.f && result[4] == 1.f && std::abs(result[1] - (1.75f - .25f / 2.25f)) < 1e-6f,
          "update the parameter and both moments at their respective offsets");

    // 覆盖两份矩共享分配、参数与梯度共用或分别使用一块分配的情况。
    for (bool separate : {false, true}) {
        auto pair = take(engine.template from_host<float>(shape({2}), std::array{2.f, 2e19f}));
        auto w = take(engine.slice_view(pair, 0, 0, 1));
        const auto g = separate ? take(engine.template from_host<float>(shape({1}), std::array{2e19f}))
                                : take(engine.slice_view(pair, 0, 1, 1));
        auto state = take(engine.template zeros<float>(shape({2})));
        Moments history{take(engine.slice_view(state, 0, 0, 1)), take(engine.slice_view(state, 0, 1, 1))};
        check(engine.adamw_inplace(w, g, history, first_update).has_value(), "mixed storage update");
        const auto mv = read(engine, state);
        check(mv[0] == 1e19f && std::abs(mv[1] / 1e38f - 1.f) < 1e-6f, "keep the second moment finite");
        check(std::abs(read(engine, w)[0] - 1.625f) < 1e-6f, "avoid overflow in the bias correction");
    }
}

template<typename Engine>
void test_gpt_training(const Engine& engine, bool fuse_parameters = false) {
    std::mt19937_64 rng{19};
    const neuralforge::GPTConfig config{.vocab_size = 5, .block_size = 4, .num_layers = 2, .num_heads = 2, .embed_dim = 16};
    const auto model = take(neuralforge::GPT<float>::create(engine, config, rng));
    const auto ids = take(engine.template from_host<std::size_t>(shape({2, 3}), std::array<std::size_t, 6>{0, 1, 2, 2, 1, 3}));
    const auto labels = take(engine.template from_host<std::size_t>(shape({1, 6}), std::array<std::size_t, 6>{1, 2, 4, 1, 3, 0}));
    const auto values = take(model.parameter_values(engine));
    check(values.size() == 28, "bind the tied token table once");
    auto optimizer = take(AdamW<float>::create_direct(engine, values, {.learning_rate = .003, .fuse_parameters = fuse_parameters}));
    const neuralforge::CrossEntropyLoss<float> loss;
    const auto evaluate = [&] {
        const auto output = take(model.forward(engine, ids));
        return take(loss.forward(engine, take(model.logits_view(engine, output)), labels));
    };
    const auto initial = evaluate();
    const auto train = [&]() -> neuralforge::EngineResult<void> {
        const auto pass = take(model.forward_train(engine, ids));
        const auto scores = take(model.logits_view(engine, pass.output));
        const auto batch = take(loss.forward_backward(engine, scores, labels));
        const auto gradients = take(model.backward_columns(engine, pass, batch.gradient));
        return optimizer.step(engine, gradients);
    };
    for (std::size_t step = 1; step <= 10; ++step) {
        if constexpr (requires { engine.with_command_batch(train); }) {
            check(engine.with_command_batch(train).has_value(), "batched GPT training");
        } else {
            check(train().has_value(), "GPT training");
        }
        check(optimizer.step_count() == step, "one optimizer step per GPT batch");
    }
    const auto final_loss = evaluate();
    check(std::isfinite(initial) && std::isfinite(final_loss) && final_loss < initial, "AdamW lowers next-token loss");
}

} // namespace adamw_test
