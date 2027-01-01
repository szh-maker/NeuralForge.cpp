#include <neuralforge/model/gpt.h>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/model/gpt_config.h>

#include "benchmark_runner.h"
#include "projection_runner.h"
#include "sequence_runner.h"

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::check;
using benchmark::take;

template<typename T>
struct Inputs {
    GPT<T> model;
    Tensor<std::size_t> ids;
    Tensor<T> dy;
};

template<typename T, typename Engine>
Inputs<T> make_inputs(const Engine& engine, const GPTConfig& config, const Shape& tokens, const Shape& logits) {
    std::mt19937_64 init{5489};
    auto model = take(GPT<T>::create(engine, config, init), "Cannot initialize GPT");
    if constexpr (std::same_as<T, double>) {
        benchmark::round_reference_parameters(engine, model);
    }

    // 数据随机流与模型初始化分开，切换层数或权重绑定时保持输入和上游梯度不变。
    std::mt19937_64 rng{5489};
    std::uniform_int_distribution<std::size_t> pick(0, config.vocab_size - 1);
    auto ids = take(engine.template generate<std::size_t>(tokens, [&] { return pick(rng); }), "Cannot generate GPT token IDs");
    const float scale = 1.f / std::sqrt(static_cast<float>(logits.numel()));
    auto dy = take(engine.template generate<T>(logits, [&] {
        return (static_cast<float>(rng() >> 40) * 0x1p-23f - 1.f) * scale;
    }), "Cannot generate GPT upstream gradients");
    return {std::move(model), std::move(ids), std::move(dy)};
}

struct Data {
    GPTConfig config;
    Shape tokens, logits;
    CpuEngine reference;
    Tensor<double> output;
    GPT<double>::Gradients gradients;

    template<typename Engine>
    void run(const Engine& engine, SequenceOptions options) const;
};

Data make_data(const SequenceOptions& options, const Shape& scores) {
    const auto config = take(detail::resolve_gpt_config({
        .vocab_size = options.vocab_size,
        .block_size = options.length,
        .num_layers = options.layers,
        .num_heads = options.batch.heads,
        .embed_dim = options.embed_dim(),
        .hidden_dim = options.hidden_dim,
        .tie_weights = options.tie_weights
    }), "Invalid GPT configuration");
    const auto count = take(detail::gpt_parameter_count(config), "GPT parameter count overflow");
    check(count <= std::vector<double>{}.max_size(), "GPT reference parameter size overflow");
    benchmark::check_gradient_group<GPT<float>::Gradients>(options, {count});

    // 注意力分数会按层缓存。词表投影不带头维，不能把 heads 计入 logits 元素数。
    check(scores.numel() <= std::vector<double>{}.max_size() / config.num_layers, "GPT attention cache size overflow");
    const auto input = benchmark::sequence_shape(options, options.width).numel();
    static_cast<void>(benchmark::attention_parameters(options, input));
    static_cast<void>(benchmark::feed_forward_parameters(options, input));
    auto tokens = take(Shape::create({options.batch.batches, options.length}), "GPT token shape overflow");
    auto logits = take(Shape::create({options.batch.batches, options.length, config.vocab_size}), "GPT logits shape overflow");
    check(logits.numel() <= std::vector<double>{}.max_size() &&
          logits.numel() <= std::numeric_limits<std::size_t>::max() / sizeof(float) / options.samples.operations,
          "GPT logits size overflow");
    check(options.backend == "cpu" || std::max(logits.numel(), config.vocab_size * config.embed_dim) <= std::numeric_limits<std::int32_t>::max(),
          "GPT vocabulary projection exceeds Metal index range");

    const auto cpu = take(CpuEngine::create(), "Cannot initialize reference CPU");
    const auto [model, ids, dy] = make_inputs<double>(cpu, config, tokens, logits);
    auto pass = take(model.forward_train(cpu, ids), "GPT reference forward failed");
    auto gradients = take(model.backward(cpu, pass, dy), "GPT reference backward failed");
    return {config, std::move(tokens), std::move(logits), cpu, std::move(pass.output), std::move(gradients)};
}

template<typename Engine>
void Data::run(const Engine& engine, SequenceOptions options) const {
    const auto [model, ids, dy] = make_inputs<float>(engine, config, tokens, logits);
    auto verify = benchmark::projection_verifier(engine, reference);
    options.samples.force_group = true;
    const auto forward = [&] { return model.forward(engine, ids); };
    benchmark::measure_sequence(engine, options, "forward", forward, [&](const auto& result) {
        return verify("logits", result, output);
    });

    // 单独准备可复用的反向记录。校验训练输出后立即释放其 [B,T,V] 存储。
    auto pass = take(model.forward_train(engine, ids), "Cannot prepare GPT training pass");
    {
        const auto training_output = std::move(pass.output);
        verify("training logits", training_output, output);
    }
    const auto backward = [&] { return model.backward(engine, pass, dy); };
    benchmark::measure_sequence(engine, options, "backward", backward, [&](const auto& result) {
        check(result.size() == gradients.size(), "Wrong GPT gradient count");
        double maximum = 0;
        for (std::size_t i = 0; i < gradients.size(); ++i) {
            const auto label = "gradient[" + std::to_string(i) + "]";
            maximum = std::max(maximum, verify(label.c_str(), result[i], gradients[i]));
        }
        return maximum;
    });
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "gpt", make_data);
}
