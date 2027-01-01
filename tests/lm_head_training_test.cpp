#include <neuralforge/nn/lm_head.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <random>

#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/model/transformer_block.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/nn/embedding.h>
#include <neuralforge/nn/layer_norm.h>
#include <neuralforge/optim/sgd.h>

#include "attention_test_support.h"

namespace {

using namespace attention_test_support;

// 只扰动一张词表，数值微分同时经过查表和输出投影两条路径。
void test_tied_weight_gradient(const neuralforge::CpuEngine& cpu) {
    using Table = neuralforge::Embedding<double>;
    std::mt19937_64 rng{19};
    const auto words = take(Table::create(cpu, 5, 4, rng));
    const auto positions = take(Table::create(cpu, 3, 4, rng));
    const auto block = take(neuralforge::TransformerBlock<double>::create(cpu, 4, 2, rng));
    const auto norm = take(neuralforge::LayerNorm<double>::create(cpu, 4));
    const auto head = take(neuralforge::LMHead<double>::tie(cpu, words));
    const neuralforge::CrossEntropyLoss<double> loss;
    const auto ids = take(cpu.from_host<std::size_t>(shape({2, 3}), std::array<std::size_t, 6>{0, 1, 2, 2, 1, 3}));
    const auto offsets = take(cpu.from_host<std::size_t>(shape({2, 3}), std::array<std::size_t, 6>{0, 1, 2, 0, 1, 2}));
    const auto labels = take(cpu.from_host<std::size_t>(shape({1, 6}), std::array<std::size_t, 6>{1, 2, 4, 1, 3, 0}));
    const auto pos = take(positions.forward(cpu, offsets));
    const auto objective = [&] {
        auto x = take(words.forward(cpu, ids));
        check(cpu.add_inplace(x, pos).has_value(), "add positional vectors");
        const auto hidden = take(norm.forward(cpu, take(block.forward(cpu, x))));
        const auto logits = take(head.logits_view(cpu, take(head.forward(cpu, hidden))));
        return take(loss.forward(cpu, logits, labels));
    };

    auto params = take(words.make_parameters(cpu));
    auto& table = params.front();
    double before = 0.;
    {
        auto lookup = take(words.forward_train(cpu, ids));
        check(cpu.add_inplace(lookup.output, pos).has_value(), "form block input");
        const auto body = take(block.forward_train(cpu, lookup.output));
        const auto final_norm = take(norm.forward_train(cpu, body.output));
        const auto pass = take(head.forward_train(cpu, final_norm.output));
        const auto scores = take(head.logits_view(cpu, pass.output));
        const auto batch = take(loss.forward_backward(cpu, scores, labels));
        before = batch.loss;
        const auto projection = take(head.backward_columns(cpu, pass, batch.gradient));
        const auto final_grad = take(norm.backward(cpu, final_norm, projection.dx));
        const auto body_grad = take(block.backward(cpu, body, final_grad.dx));
        const auto lookup_grad = take(words.backward(cpu, lookup, body_grad.dx));
        check(table.accumulate_grad(cpu, projection.dw) && table.accumulate_grad(cpu, lookup_grad),
              "accumulate both paths into the single word parameter");
    }

    check(std::abs(objective() - before) < 1e-12, "training and inference use identical token order");
    auto weight = table.value();
    auto values = read(cpu, weight);
    const auto gradient = read(cpu, table.grad());
    constexpr double step = 1e-6;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double original = values[i];
        values[i] = original + step;
        check(cpu.write(weight, values).has_value(), "increase shared weight");
        const auto plus = objective();
        values[i] = original - step;
        check(cpu.write(weight, values).has_value(), "decrease shared weight");
        const auto minus = objective();
        check(std::abs((plus - minus) / (2 * step) - gradient[i]) < 1e-6, "tied gradient matches central difference");
        values[i] = original;
    }
    check(cpu.write(weight, values).has_value(), "restore shared weights");
    constexpr double rate = 1e-4;
    const auto optimizer = take(neuralforge::SGD<double>::create(rate));
    check(optimizer.step(cpu, table).has_value(), "apply one shared update");
    const auto updated = read(cpu, head.weight());
    for (std::size_t i = 0; i < updated.size(); ++i) {
        check(std::abs(updated[i] - (values[i] - rate * gradient[i])) < 1e-14, "apply the shared gradient exactly once");
    }
    check(updated == read(cpu, words.weight()) && objective() < before, "shared step decreases next-token loss");
}

} // namespace

int main() {
    test_tied_weight_gradient(take(neuralforge::CpuEngine::create()));
}
