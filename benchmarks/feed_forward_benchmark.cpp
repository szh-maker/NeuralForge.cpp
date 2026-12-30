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
#include <neuralforge/nn/feed_forward.h>

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::check;
using benchmark::take;

template<typename T, typename Engine>
auto make_inputs(const Engine& engine, const SequenceOptions& options) {
    benchmark::ProjectionGenerator<T, Engine> generator(engine);
    const auto up = generator.projection(options.hidden_dim, options.width);
    const auto down = generator.projection(options.width, options.hidden_dim);
    auto layer = take(FeedForward<T>::create(engine, up, down), "Cannot create feed-forward layer");
    return generator.inputs(std::move(layer), options);
}

struct Data {
    benchmark::ProjectionReference reference;

    template<typename Engine>
    void run(const Engine& engine, SequenceOptions options) const;
};

template<typename Engine>
void Data::run(const Engine& engine, SequenceOptions options) const {
    reference.measure(engine, options, make_inputs<float>(engine, options), {"up.weight", "up.bias", "down.weight", "down.bias"});
}

Data make_data(const SequenceOptions& options, const Shape& input) {
    // 隐藏层缓存为 [B*T,H]，两次投影各持有 C*H 个权重。
    const auto tokens = input.numel() / options.width;
    const auto hidden = take(Shape::create({tokens, options.hidden_dim}), "Hidden shape overflow").numel();
    const auto weights = take(Shape::create({options.width, options.hidden_dim}), "Projection weight shape overflow").numel();
    const auto largest = std::max(hidden, weights);
    check(largest <= std::vector<double>{}.max_size(), "Feed-forward tensor size overflow");
    check(options.backend == "cpu" || largest <= std::numeric_limits<std::int32_t>::max(), "Feed-forward Metal index range exceeded");
    const auto operations = options.samples.operations;
    const auto gradients = input.numel() + 2 * weights + options.width + options.hidden_dim;
    check(operations <= std::vector<FeedForward<float>::Gradients>{}.max_size() &&
          gradients <= std::numeric_limits<std::size_t>::max() / sizeof(float) / operations,
          "Gradient group byte count overflow");

    const auto cpu = take(CpuEngine::create(), "Cannot initialize reference CPU");
    return {benchmark::ProjectionReference::create(cpu, make_inputs<double>(cpu, options))};
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "feed_forward", make_data);
}
