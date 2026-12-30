#include <neuralforge/model/transformer_block.h>

#include <concepts>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>

#include "benchmark_runner.h"
#include "projection_runner.h"
#include "sequence_runner.h"

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::check;
using benchmark::take;
using Reference = benchmark::ProjectionReference<12>;

template<typename T, typename Engine>
auto make_inputs(const Engine& engine, const SequenceOptions& options) {
    std::mt19937_64 rng{5489};
    auto block = take(TransformerBlock<T>::create(engine, options.embed_dim(), options.batch.heads, options.hidden_dim, rng),
                      "Cannot create Transformer block");
    if constexpr (std::same_as<T, double>) {
        // 使用与单精度后端完全相同的初始参数，保留双精度计算。临时梯度在参考前向前释放。
        const auto parameters = take(block.make_parameters(engine), "Cannot bind reference parameters");
        std::vector<double> host;
        for (const auto& parameter : parameters) {
            auto value = parameter.value();
            host.resize(value.layout().shape().numel());
            check(engine.read(value, host).has_value(), "Cannot read reference parameter");
            for (auto& element : host) {
                element = static_cast<float>(element);
            }
            check(engine.write(value, host).has_value(), "Cannot write reference parameter");
        }
    }
    benchmark::ProjectionGenerator<T, Engine> generator(engine);
    return generator.inputs(std::move(block), options);
}

struct Data {
    Reference reference;

    template<typename Engine>
    void run(const Engine& engine, SequenceOptions options) const;
};

template<typename Engine>
void Data::run(const Engine& engine, SequenceOptions options) const {
    reference.measure(engine, options, make_inputs<float>(engine, options),
                      {"ln1.gamma", "ln1.beta", "qkv.weight", "qkv.bias", "out.weight", "out.bias",
                       "ln2.gamma", "ln2.beta", "up.weight", "up.bias", "down.weight", "down.bias"});
}

Data make_data(const SequenceOptions& options, const Shape&) {
    const auto count = benchmark::sequence_shape(options, options.width).numel();
    const auto attention = benchmark::attention_parameters(options, count);
    const auto ffn = benchmark::feed_forward_parameters(options, count);
    const auto norms = 4 * options.embed_dim();
    benchmark::check_gradient_group<TransformerBlock<float>::Gradients>(options, {count, attention, ffn, norms});
    const auto cpu = take(CpuEngine::create(), "Cannot initialize reference CPU");
    return {Reference::create(cpu, make_inputs<double>(cpu, options))};
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "transformer_block", make_data);
}
