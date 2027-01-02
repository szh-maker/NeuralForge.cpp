#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/data/byte_tokenizer.h>
#include <neuralforge/data/language_model_dataset.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/model/gpt_config.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/optim/adamw.h>

namespace language_model_dataset_test {

using Dataset = neuralforge::LanguageModelDataset;
using Tokens = std::vector<std::size_t>;

inline void check(bool ok, const char* name) {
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

template<typename Engine>
Tokens read(const Engine& engine, const neuralforge::Tensor<std::size_t>& tensor) {
    Tokens result(tensor.layout().shape().numel());
    check(engine.read(tensor, result).has_value(), "read token IDs");
    return result;
}

template<typename Engine>
void test_windows(const Engine& engine) {
    const auto data = take(Dataset::create({0, 1, 2, 3, 4, 5, 6, 7}, 3));
    check(data.size() == 5 && data.block_size() == 3 && data.stride() == 1, "count complete next-token windows");
    const auto last = take(data.batch(engine, 3, 2));
    check(last.inputs.layout().shape() == take(neuralforge::Shape::create({2, 3})) &&
          last.targets.layout().shape() == take(neuralforge::Shape::create({1, 6})), "GPT inputs and loss targets");
    check(read(engine, last.inputs) == Tokens{3, 4, 5, 4, 5, 6} && read(engine, last.targets) == Tokens{4, 5, 6, 5, 6, 7},
          "shift each overlapping window by one through the final token");
    const auto selected = take(data.gather(engine, std::array<std::size_t, 3>{4, 0, 4}));
    check(selected.inputs.layout().is_contiguous() && selected.targets.layout().is_contiguous(), "pack both tensors");
    check(read(engine, selected.inputs) == Tokens{4, 5, 6, 0, 1, 2, 4, 5, 6} &&
          read(engine, selected.targets) == Tokens{5, 6, 7, 1, 2, 3, 5, 6, 7}, "keep repeated windows in requested order");
}

template<typename Engine>
void test_text_training(const Engine& engine) {
    using namespace neuralforge;
    const auto data = take(Dataset::create(take(ByteTokenizer::encode("bytebytebyteb")), 4, 4));
    std::mt19937_64 rng{19};
    const GPTConfig config{.vocab_size = ByteTokenizer::vocab_size, .block_size = data.block_size(),
                           .num_layers = 1, .num_heads = 2, .embed_dim = 16};
    const auto model = take(GPT<float>::create(engine, config, rng));
    const auto params = take(model.make_parameters(engine));
    auto optimizer = take(AdamW<float>::create(engine, params, {.learning_rate = .003}));
    const CrossEntropyLoss<float> loss;
    const auto evaluate = [&] {
        const auto batch = take(data.batch(engine, 0, data.size()));
        const auto output = take(model.forward(engine, batch.inputs));
        return take(loss.forward(engine, take(model.logits_view(engine, output)), batch.targets));
    };
    const auto initial = evaluate();
    const auto status = for_each_batch(engine, data, 2, [&](const auto& ids, const auto& labels) {
        const auto pass = take(model.forward_train(engine, ids));
        const auto scores = take(model.logits_view(engine, pass.output));
        const auto batch = take(loss.forward_backward(engine, scores, labels));
        const auto gradients = take(model.backward_columns(engine, pass, batch.gradient));
        return optimizer.step(engine, gradients);
    });
    check(status && optimizer.step_count() == 2, "train on a full batch and its tail");
    const auto final_loss = evaluate();
    check(std::isfinite(initial) && std::isfinite(final_loss) && final_loss < initial, "reduce next-byte loss");
}

} // namespace language_model_dataset_test
