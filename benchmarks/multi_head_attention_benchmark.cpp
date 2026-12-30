#include "benchmark_runner.h"
#include "projection_runner.h"
#include "sequence_runner.h"

#include <utility>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/multi_head_attention.h>

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::take;
using Reference = benchmark::ProjectionReference<4>;

template<typename T, typename Engine>
auto make_inputs(const Engine& engine, const SequenceOptions& options) {
    const auto width = options.embed_dim();
    benchmark::ProjectionGenerator<T, Engine> generator(engine);
    const auto qkv = generator.projection(3 * width, width);
    const auto out = generator.projection(width, width);
    auto layer = take(MultiHeadAttention<T>::create(engine, qkv, out, options.batch.heads), "Cannot create multi-head attention");
    return generator.inputs(std::move(layer), options);
}

struct Data {
    Reference reference;

    template<typename Engine>
    void run(const Engine& engine, SequenceOptions options) const;
};

template<typename Engine>
void Data::run(const Engine& engine, SequenceOptions options) const {
    reference.measure(engine, options, make_inputs<float>(engine, options), {"qkv.weight", "qkv.bias", "out.weight", "out.bias"});
}

Data make_data(const SequenceOptions& options, const Shape&) {
    const auto count = benchmark::sequence_shape(options, options.width).numel();
    benchmark::check_gradient_group<MultiHeadAttention<float>::Gradients>(options, {count, benchmark::attention_parameters(options, count)});
    const auto cpu = take(CpuEngine::create(), "Cannot initialize reference CPU");
    return {Reference::create(cpu, make_inputs<double>(cpu, options))};
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "multi_head_attention", make_data);
}
