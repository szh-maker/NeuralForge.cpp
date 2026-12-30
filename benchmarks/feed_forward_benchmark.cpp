#include "benchmark_runner.h"
#include "projection_runner.h"
#include "sequence_runner.h"

#include <utility>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/feed_forward.h>

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::take;
using Reference = benchmark::ProjectionReference<4>;

template<typename T, typename Engine>
auto make_inputs(const Engine& engine, const SequenceOptions& options) {
    benchmark::ProjectionGenerator<T, Engine> generator(engine);
    const auto up = generator.projection(options.hidden_dim, options.width);
    const auto down = generator.projection(options.width, options.hidden_dim);
    auto layer = take(FeedForward<T>::create(engine, up, down), "Cannot create feed-forward layer");
    return generator.inputs(std::move(layer), options);
}

struct Data {
    Reference reference;

    template<typename Engine>
    void run(const Engine& engine, SequenceOptions options) const;
};

template<typename Engine>
void Data::run(const Engine& engine, SequenceOptions options) const {
    reference.measure(engine, options, make_inputs<float>(engine, options), {"up.weight", "up.bias", "down.weight", "down.bias"});
}

Data make_data(const SequenceOptions& options, const Shape& input) {
    const auto count = input.numel();
    benchmark::check_gradient_group<FeedForward<float>::Gradients>(options, {count, benchmark::feed_forward_parameters(options, count)});
    const auto cpu = take(CpuEngine::create(), "Cannot initialize reference CPU");
    return {Reference::create(cpu, make_inputs<double>(cpu, options))};
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "feed_forward", make_data);
}
