#include <neuralforge/model/gpt.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/model/gpt_config.h>

#include "gpt_checks.h"

namespace {

using namespace gpt_test;
using neuralforge::CpuEngine;

void test_causality(const CpuEngine& cpu) {
    std::mt19937_64 rng{31};
    const GPTConfig config{.vocab_size = 5, .block_size = 3, .num_layers = 2, .num_heads = 2, .embed_dim = 4, .tie_weights = false};
    const auto model = take(GPT<double>::create(cpu, config, rng));
    const auto ids = take(cpu.from_host<std::size_t>(shape({2, 3}), std::array<std::size_t, 6>{0, 1, 2, 3, 4, 2}));
    const auto changed = take(cpu.from_host<std::size_t>(shape({2, 3}), std::array<std::size_t, 6>{0, 1, 4, 1, 2, 0}));
    const auto pass = take(model.forward_train(cpu, ids));
    const auto later = take(model.forward_train(cpu, changed));
    const auto first = read(cpu, pass.output);
    const auto second = read(cpu, later.output);
    check(std::equal(first.begin(), first.begin() + 10, second.begin()), "future and foreign tokens cannot change the prefix");
    check(!std::equal(first.begin() + 10, first.begin() + 15, second.begin() + 10), "changed token affects its own logits");

    // 解绑输出词表，使输入词表只包含查表分支，只有第一个样本的前两个位置能收到梯度。
    std::vector<double> upstream(first.size());
    upstream[5] = 1.;
    const auto dy = take(cpu.from_host<double>(pass.output.layout().shape(), upstream));
    const auto gradients = take(model.backward(cpu, pass, dy));
    const auto words = read(cpu, gradients[0]);
    const auto positions = read(cpu, gradients[1]);
    const auto zero = [](double x) { return x == 0.; };
    check(!std::all_of(words.begin(), words.begin() + 4, zero) && !std::all_of(words.begin() + 4, words.begin() + 8, zero),
          "both visible tokens contribute to the second position");
    check(std::all_of(words.begin() + 8, words.end(), zero) && std::all_of(positions.begin() + 8, positions.end(), zero),
          "no gradient reaches future or foreign tokens");
}

void test_assignment(const CpuEngine& cpu) {
    std::mt19937_64 rng{42};
    auto model = take(GPT<float>::create(cpu, {5, 4, 1, 2, 4}, rng));
    const auto ids = take(cpu.zeros<std::size_t>(shape({1, 3})));
    const auto old_pass = take(model.forward_train(cpu, ids));
    const auto other = take(GPT<float>::create(cpu, {5, 4, 2, 2, 4, 5, false}, rng));
    const auto pass = take(other.forward_train(cpu, ids));
    model = other;
    check(model.config().num_layers == 2 && !model.config().tie_weights && model.parameter_count() == 354,
          "assignment replaces the architecture and parameter bindings together");
    reject(model.backward(cpu, old_pass, old_pass.output), EngineErrorCode::invalid_argument);
    auto& alias = model;
    model = std::move(alias);
    check(read(cpu, take(model.forward(cpu, ids))) == read(cpu, pass.output), "self move preserves all blocks");
    const auto moved = std::move(model);
    reject(model.parameter_values(cpu), EngineErrorCode::invalid_argument);
    reject(model.forward(cpu, ids), EngineErrorCode::invalid_argument);
    check(model.parameter_count() == 0 && take(moved.backward(cpu, pass, pass.output)).size() == 29,
          "moved model accepts the shared training record");
}

void test_half(const CpuEngine& cpu) {
    using T = neuralforge::f16;
    std::mt19937_64 rng{14};
    const GPTConfig config{.vocab_size = 3, .block_size = 2, .num_layers = 1, .num_heads = 1, .embed_dim = 4};
    const auto model = take(GPT<T>::create(cpu, config, rng));
    // 只提供矩阵校验，不提供创建梯度的原语。
    struct MatrixChecker {
        const CpuEngine& engine;
        auto check_matrix(const Tensor<T>& value) const { return engine.check_matrix(value); }
    };
    check(take(model.parameter_values(MatrixChecker{cpu})).size() == 16, "inspect f16 weights without allocating gradients");
    const auto ids = take(cpu.zeros<std::size_t>(shape({1, 1})));
    const auto pass = take(model.forward_train(cpu, ids));
    check(pass.output.layout().shape() == shape({1, 1, 3}) && read(cpu, pass.output) == read(cpu, take(model.forward(cpu, ids))),
          "f16 single-token inference and training agree");
    const auto gradients = take(model.backward(cpu, pass, pass.output));
    check(gradients.size() == 16 && gradients.front().layout().shape() == shape({3, 4}), "f16 tied word gradient");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create(4));
    for (const bool tied : {true, false}) {
        test_training<double>(cpu, tied, 1e-7);
        test_training<float>(cpu, tied, 2e-5);
    }
    test_causality(cpu);
    test_assignment(cpu);
    test_half(cpu);
    test_validation(cpu, take(CpuEngine::create()));
}
