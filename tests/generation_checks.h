#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/inference/generation.h>
#include <neuralforge/inference/sampling.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/model/gpt_config.h>

#include "attention_test_support.h"

namespace generation_test {

using namespace attention_test_support;
using neuralforge::GPT;
using neuralforge::GPTConfig;
using neuralforge::SamplingConfig;
using neuralforge::generate;
using Tokens = std::vector<std::size_t>;

template<typename Engine, typename T>
void check_last(const Engine& engine, const GPT<T>& model, std::size_t batch, std::size_t length) {
    const auto vocab = model.config().vocab_size;
    const auto ids = take(engine.template generate<std::size_t>(shape({batch, length}), [vocab, i = std::size_t{}]() mutable {
        return i++ % vocab;
    }));
    const auto full = read(engine, take(model.forward(engine, ids)));
    const auto last = take(model.forward_last(engine, ids));
    check(last.layout().shape() == shape({batch, 1, vocab}) && last.layout().is_contiguous(), "last logits [B,1,V]");
    const auto logits = read(engine, last);
    using Acc = neuralforge::accumulator_t<T>;
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t v = 0; v < vocab; ++v) {
            const auto expected = full[((b + 1) * length - 1) * vocab + v];
            check(std::abs(static_cast<Acc>(logits[b * vocab + v]) - static_cast<Acc>(expected)) < 2e-5,
                  "project the final time step independently for each sample");
        }
    }
}

template<typename T, typename Engine>
void test_generation(const Engine& engine, bool tie_weights) {
    std::mt19937_64 init{17};
    const GPTConfig config{.vocab_size = 7, .block_size = 4, .num_layers = 1, .num_heads = 2, .embed_dim = 8,
                           .tie_weights = tie_weights};
    const auto model = take(GPT<T>::create(engine, config, init));
    check_last(engine, model, 0, 3);
    check_last(engine, model, 1, 1);
    check_last(engine, model, 1, 4);
    check_last(engine, model, 2, 3);

    const auto params = take(model.make_parameters(engine));
    std::vector<std::vector<T>> weights;
    for (const auto& parameter : params) {
        weights.push_back(read(engine, parameter.value()));
    }

    // 逐步用完整前向的最后一行做参考，覆盖窗口增长、首次截断和连续滑动。
    const Tokens prompt{2, 6};
    Tokens expected = prompt;
    for (std::size_t step = 0; step < 6; ++step) {
        const auto context = std::span{expected}.last(std::min(config.block_size, expected.size()));
        const auto ids = take(engine.template from_host<std::size_t>(shape({1, context.size()}), context));
        const auto logits = read(engine, take(model.forward(engine, ids)));
        const auto last = std::span{logits}.last(config.vocab_size);
        expected.push_back(static_cast<std::size_t>(std::max_element(last.begin(), last.end()) - last.begin()));
    }

    std::mt19937_64 rng{19}, replay{19};
    check(take(generate(engine, model, prompt, 6, rng, {.temperature = 0})) == expected, "greedy sliding window");
    const Tokens longer(expected.begin(), expected.begin() + 5);
    check(take(generate(engine, model, longer, 3, rng, {.top_k = 1})) == expected, "preserve the entire long prompt");
    check(take(generate(engine, model, longer, 0, rng)) == longer && rng == replay, "zero steps and greedy preserve RNG");
    const SamplingConfig sampling{.temperature = .8, .top_k = 3};
    const auto sampled = take(generate(engine, model, prompt, 5, rng, sampling));
    check(sampled.size() == prompt.size() + 5 && std::equal(prompt.begin(), prompt.end(), sampled.begin()) &&
          std::all_of(sampled.begin(), sampled.end(), [&](auto id) { return id < config.vocab_size; }), "valid sampled IDs");
    check(rng != replay && sampled == take(generate(engine, model, prompt, 5, replay, sampling)) && rng == replay,
          "repeat sampling with the same RNG state");
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(read(engine, params[i].value()) == weights[i], "generation does not update parameters");
    }
}

} // namespace generation_test
