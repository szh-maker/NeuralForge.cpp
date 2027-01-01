#include <neuralforge/model/gpt_config.h>

#include <cstddef>
#include <initializer_list>
#include <limits>
#include <random>
#include <vector>

#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/model/transformer_block.h>

#include "attention_test_support.h"

namespace {

using namespace attention_test_support;
using neuralforge::GPTConfig;
using neuralforge::detail::gpt_parameter_count;
using neuralforge::detail::resolve_gpt_config;

void test_sizes() {
    const GPTConfig tiny{.vocab_size = 256, .block_size = 64, .num_layers = 2, .num_heads = 4, .embed_dim = 128};
    const auto resolved = take(resolve_gpt_config(tiny));
    check(tiny.hidden_dim == 0 && resolved.hidden_dim == 512 && resolved.tie_weights, "resolve defaults on a copy");
    check(take(gpt_parameter_count(resolved)) == 437760, "tied parameter count");
    const auto custom = take(resolve_gpt_config({5, 4, 2, 2, 4, 5, false}));
    check(custom.hidden_dim == 5 && take(gpt_parameter_count(custom)) == 354, "independent projection and custom width");
    const auto large = take(resolve_gpt_config({50257, 1024, 12, 12, 768}));
    check(take(gpt_parameter_count(large)) == 124439808, "count large configuration without allocating weights");
}

void test_rejections() {
    const auto cpu = take(neuralforge::CpuEngine::create());
    std::mt19937_64 rng{29};
    const auto initial = rng;
    const auto reject = [&](GPTConfig config, EngineErrorCode code) {
        const auto result = neuralforge::GPT<float>::create(cpu, config, rng);
        check(!result && result.error().code == code && rng == initial, "reject invalid GPT before initialization");
    };
    for (auto field : {&GPTConfig::vocab_size, &GPTConfig::block_size, &GPTConfig::num_layers,
                       &GPTConfig::num_heads, &GPTConfig::embed_dim}) {
        GPTConfig config{5, 4, 2, 2, 4};
        config.*field = 0;
        reject(config, EngineErrorCode::invalid_argument);
    }
    reject({5, 4, 2, 3, 4}, EngineErrorCode::invalid_argument);

    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    for (const auto config : {GPTConfig{1, 1, 1, 1, limit / 4 + 1}, GPTConfig{1, 1, 1, 1, limit / 4, 1},
                              GPTConfig{1, 1, 1, 1, 1, limit}, GPTConfig{limit, 1, 1, 1, 2},
                              GPTConfig{1, limit, 1, 1, 1}, GPTConfig{1, 1, limit, 1, 1},
                              GPTConfig{limit / 2, 1, 1, 1, 1, 1, false}}) {
        const auto result = resolve_gpt_config(config);
        check(!result && result.error().code == EngineErrorCode::size_overflow, "detect scalar count overflow");
        reject(config, EngineErrorCode::size_overflow);
    }
    // 标量个数可以表示，参数字节数或每层训练记录的容器长度仍可能越界。
    reject({1, limit / sizeof(float), 1, 1, 1}, EngineErrorCode::size_overflow);
    const auto max_layers = std::vector<neuralforge::TransformerBlock<float>::TrainingPass>{}.max_size();
    reject({1, 1, max_layers + 1, 1, 1}, EngineErrorCode::size_overflow);
}

} // namespace

int main() {
    test_sizes();
    test_rejections();
}
