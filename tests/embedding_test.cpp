#include <neuralforge/nn/embedding.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/optim/sgd.h>

#include "embedding_checks.h"

namespace {

using namespace embedding_test;
using neuralforge::CpuEngine;
using Layer = Embedding<double>;

void test_training(const CpuEngine& cpu) {
    std::mt19937_64 rng{11}, reference{11};
    const auto layer = take(Layer::create(cpu, 3, 2, rng));
    const auto expected = take(neuralforge::initialize<double>(cpu, shape({3, 2}), neuralforge::Normal{0., 0.02}, reference));
    auto params = take(layer.make_parameters(cpu));
    static_assert(params.size() == 1);
    auto weight = params[0].value();
    auto values = read(cpu, weight);
    check(layer.num_embeddings() == 3 && layer.embed_dim() == 2 && rng == reference && values == read(cpu, expected),
          "default normal initialization");
    check(read(cpu, params[0].grad()) == std::vector<double>(6), "initial parameter gradient");
    const auto ids = take(cpu.from_host<std::size_t>(shape({1, 3}), std::array<std::size_t, 3>{2, 0, 2}));
    constexpr std::array upstream{0.125, -0.5, 1., 0.75, -0.25, -0.5};
    const auto dy = take(cpu.from_host<double>(shape({1, 3, 2}), upstream));
    const auto pass = take(layer.forward_train(cpu, ids));
    const auto dw = take(layer.backward(cpu, pass, dy));
    const auto actual = read(cpu, dw);
    const auto objective = [&] {
        const auto y = read(cpu, take(layer.forward(cpu, ids)));
        return std::inner_product(y.begin(), y.end(), upstream.begin(), 0.);
    };
    constexpr double step = 1e-5;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double original = values[i];
        values[i] = original + step;
        check(cpu.write(weight, values).has_value(), "positive perturbation");
        const double plus = objective();
        values[i] = original - step;
        check(cpu.write(weight, values).has_value(), "negative perturbation");
        check(std::abs((plus - objective()) / (2 * step) - actual[i]) < 1e-10, "embedding central difference");
        values[i] = original;
    }
    check(cpu.write(weight, values).has_value(), "restore weights");
    const auto before = objective();
    const auto optimizer = take(neuralforge::SGD<double>::create(0.01));
    check(optimizer.step(cpu, params[0], dw) && objective() < before, "SGD updates the shared embedding table");
    const auto after = read(cpu, layer.weight());
    check(after[2] == values[2] && after[3] == values[3], "SGD preserves unused rows");
}

void test_validation(const CpuEngine& cpu) {
    std::mt19937_64 rng{13};
    const auto initial = rng;
    reject(Layer::create(cpu, 0, 2, rng), EngineErrorCode::invalid_argument);
    reject(Layer::create(cpu, 3, 0, rng), EngineErrorCode::invalid_argument);
    reject(Layer::create(cpu, std::numeric_limits<std::size_t>::max(), 2, rng), EngineErrorCode::size_overflow);
    check(rng == initial, "invalid dimensions leave RNG untouched");
    const auto layer = take(Layer::create(cpu, 4, 2, rng));
    const auto ids = take(cpu.zeros<std::size_t>(shape({2, 3})));
    auto original = take(layer.forward_train(cpu, ids));
    const auto pass = std::move(original);
    const auto& dy = pass.output;
    reject(layer.backward(cpu, original, dy), EngineErrorCode::invalid_argument);
    reject(take(Layer::create(cpu, 4, 2, rng)).backward(cpu, pass, dy), EngineErrorCode::invalid_argument);
    reject(Layer::create(cpu, take(cpu.zeros<double>(shape({0, 2})))), EngineErrorCode::invalid_argument);
    reject(Layer::create(cpu, take(cpu.transpose_view(layer.weight()))), EngineErrorCode::unsupported_layout);
    reject(layer.forward(cpu, take(cpu.reshape_view(ids, shape({6})))), EngineErrorCode::layout_error);
    reject(layer.forward_train(cpu, take(cpu.transpose_view(ids))), EngineErrorCode::unsupported_layout);
    reject(layer.backward(cpu, pass, take(cpu.reshape_view(dy, shape({6, 2})))), EngineErrorCode::layout_error);
    reject(layer.backward(cpu, pass, take(cpu.reshape_view(dy, shape({3, 2, 2})))), EngineErrorCode::shape_mismatch);
    reject(layer.backward(cpu, pass, take(cpu.slice_view(dy, 1, 2, 3, -1))), EngineErrorCode::unsupported_layout);
    const auto other = take(CpuEngine::create());
    reject(Layer::create(other, layer.weight()), EngineErrorCode::device_mismatch);
    reject(layer.make_parameters(other), EngineErrorCode::device_mismatch);
    reject(layer.forward(cpu, take(other.zeros<std::size_t>(shape({2, 3})))), EngineErrorCode::device_mismatch);
    reject(layer.backward(cpu, pass, take(other.zeros<double>(shape({2, 3, 2})))), EngineErrorCode::device_mismatch);
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create(4));
    test_lookup<double>(cpu);
    test_lookup<float>(cpu);
    test_lookup<neuralforge::f16>(cpu);
    test_transformer_input(cpu);
    test_collisions<float>(cpu);
    test_collisions<neuralforge::f16>(cpu);
    test_mixed_groups(cpu);
    test_special_values(cpu);
    test_cached_validation(cpu, take(CpuEngine::create()));
    test_invalid_ids(cpu);
    test_training(cpu);
    test_validation(cpu);
}
