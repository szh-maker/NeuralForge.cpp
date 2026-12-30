#include "benchmark_runner.h"
#include "projection_runner.h"
#include "sequence_runner.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/multi_head_attention.h>

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::check;
using benchmark::take;

template<typename T, typename Engine>
auto make_inputs(const Engine& engine, const SequenceOptions& options) {
    const auto width = options.batch.heads * options.width;
    benchmark::ProjectionGenerator<T, Engine> generator(engine);
    const auto qkv = generator.projection(3 * width, width);
    const auto out = generator.projection(width, width);
    auto layer = take(MultiHeadAttention<T>::create(engine, qkv, out, options.batch.heads), "Cannot create multi-head attention");
    return generator.inputs(std::move(layer), options);
}

struct Data {
    benchmark::ProjectionReference reference;

    template<typename Engine>
    void run(const Engine& engine, SequenceOptions options) const;
};

template<typename Engine>
void Data::run(const Engine& engine, SequenceOptions options) const {
    reference.measure(engine, options, make_inputs<float>(engine, options), {"qkv.weight", "qkv.bias", "out.weight", "out.bias"});
}

Data make_data(const SequenceOptions& options, const Shape&) {
    const auto count = benchmark::sequence_shape(options, options.width).numel();
    const auto width = options.batch.heads * options.width;
    const auto weights = take(Shape::create({width, width}), "Projection weight shape overflow").numel();
    const auto largest = std::max(count, weights);
    check(largest <= std::vector<double>{}.max_size() / 3, "QKV projection size overflow");
    check(options.backend == "cpu" || largest <= std::numeric_limits<std::int32_t>::max() / 3, "QKV Metal index range exceeded");
    const auto operations = options.samples.operations;
    check(operations <= std::vector<MultiHeadAttention<float>::Gradients>{}.max_size() &&
          count + 4 * (weights + width) <= std::numeric_limits<std::size_t>::max() / sizeof(float) / operations,
          "Gradient group byte count overflow");

    const auto cpu = take(CpuEngine::create(), "Cannot initialize reference CPU");
    return {benchmark::ProjectionReference::create(cpu, make_inputs<double>(cpu, options))};
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "multi_head_attention", make_data);
}
