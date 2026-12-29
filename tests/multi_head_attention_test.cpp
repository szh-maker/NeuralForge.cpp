#include <neuralforge/nn/multi_head_attention.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/optim/sgd.h>

#include "multi_head_attention_checks.h"

namespace {

using namespace multi_head_attention_test;
using neuralforge::CpuEngine;
using Attention = MultiHeadAttention<double>;

void test_training(const CpuEngine& cpu) {
    std::mt19937_64 rng(17);
    const auto layer = take(Attention::create(cpu, 6, 3, rng));
    check(layer.embed_dim() == 6 && layer.num_heads() == 3, "attention dimensions");
    auto params = take(layer.make_parameters(cpu));
    const std::array shapes{shape({18, 6}), shape({18, 1}), shape({6, 6}), shape({6, 1})};
    const auto dims = shape({2, 3, 6});
    std::vector<double> data(dims.numel(), 0.25);
    const auto x = take(cpu.from_host<double>(dims, data));
    const auto pass = take(layer.forward_train(cpu, x));
    const auto initial = read(cpu, pass.output);
    std::fill(data.begin() + 6, data.end(), -0.5);
    const auto other = take(cpu.from_host<double>(dims, data));
    const auto changed = read(cpu, take(layer.forward(cpu, other)));
    check(std::equal(initial.begin(), initial.begin() + 6, changed.begin()), "future tokens and other batches cannot affect the first query");

    // 只对第一个位置的第一个输出求导，其他位置不能收到梯度。
    std::vector<double> upstream(dims.numel());
    upstream.front() = 1.;
    const auto dy = take(cpu.from_host<double>(dims, upstream));
    const auto gradients = take(layer.backward(cpu, pass, dy));
    const auto dx = read(cpu, gradients.dx);
    check(std::all_of(dx.begin() + 6, dx.end(), [](double value) { return value == 0.; }), "no gradient reaches a future or foreign token");
    const auto optimizer = take(neuralforge::SGD<double>::create(0.001));
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(params[i].value().layout().shape() == shapes[i], "QKV and output parameter order");
        check(optimizer.step(cpu, params[i], gradients.dparams[i]).has_value(), "apply parameter gradient");
    }
    check(read(cpu, take(layer.forward(cpu, x))).front() < initial.front(), "a small SGD update decreases the objective");
}

void test_validation(const CpuEngine& cpu) {
    const auto reject = [](const auto& result, EngineErrorCode error) {
        check(!result && result.error().code == error, "multi-head validation error");
    };
    std::mt19937_64 rng(42);
    const auto before = rng;
    reject(Attention::create(cpu, 0, 1, rng), EngineErrorCode::invalid_argument);
    reject(Attention::create(cpu, 4, 0, rng), EngineErrorCode::invalid_argument);
    reject(Attention::create(cpu, 4, 3, rng), EngineErrorCode::invalid_argument);
    reject(Attention::create(cpu, std::numeric_limits<std::size_t>::max() / 3 + 1, 1, rng), EngineErrorCode::size_overflow);
    check(before == rng, "invalid dimensions do not consume randomness");

    const auto qkv = take(Linear<double>::create(cpu, 4, 12, rng));
    const auto out = take(Linear<double>::create(cpu, 4, 4, rng));
    reject(Attention::create(cpu, out, out, 2), EngineErrorCode::shape_mismatch);
    reject(Attention::create(cpu, qkv, qkv, 2), EngineErrorCode::shape_mismatch);
    const auto shared = take(Linear<double>::create(cpu, take(cpu.slice_view(qkv.weight(), 0, 0, 4)), out.bias()));
    reject(take(Attention::create(cpu, qkv, shared, 2)).make_parameters(cpu), EngineErrorCode::overlapping_write);

    const auto layer = take(Attention::create(cpu, 4, 2, rng));
    const auto dims = shape({2, 3, 4});
    const auto x = take(cpu.zeros<double>(dims));
    auto original = take(layer.forward_train(cpu, x));
    const auto pass = std::move(original);
    reject(layer.backward(cpu, original, x), EngineErrorCode::invalid_argument);
    const auto copy = layer;
    check(copy.backward(cpu, pass, x).has_value(), "a layer copy shares the projections recorded by the pass");
    const auto reversed = take(cpu.slice_view(x, 1, 2, 3, -1));
    reject(layer.forward(cpu, reversed), EngineErrorCode::unsupported_layout);
    reject(layer.backward(cpu, pass, reversed), EngineErrorCode::unsupported_layout);
    reject(layer.forward(cpu, take(cpu.zeros<double>(shape({6, 4})))), EngineErrorCode::layout_error);
    reject(layer.forward_train(cpu, take(cpu.zeros<double>(shape({2, 0, 4})))), EngineErrorCode::empty_reduction);
    reject(layer.forward(cpu, take(cpu.zeros<double>(shape({2, 3, 5})))), EngineErrorCode::shape_mismatch);
    reject(layer.backward(cpu, pass, take(cpu.zeros<double>(shape({3, 2, 4})))), EngineErrorCode::shape_mismatch);
    const auto other = take(Attention::create(cpu, 4, 2, rng));
    reject(other.backward(cpu, pass, x), EngineErrorCode::invalid_argument);
    const auto foreign = take(CpuEngine::create());
    const auto y = take(foreign.zeros<double>(dims));
    reject(layer.forward(cpu, y), EngineErrorCode::device_mismatch);
    reject(layer.backward(cpu, pass, y), EngineErrorCode::device_mismatch);

    const auto empty = take(cpu.zeros<double>(shape({0, 3, 4})));
    const auto saved = take(layer.forward_train(cpu, empty));
    const auto gradients = take(layer.backward(cpu, saved, empty));
    check(saved.output.layout().shape() == empty.layout().shape() && gradients.dx.layout().shape() == empty.layout().shape(),
          "preserve empty batch dimensions");
    for (const auto& gradient : gradients.dparams) {
        check(read(cpu, gradient) == std::vector<double>(gradient.layout().shape().numel()), "empty batch produces zero parameter gradients");
    }
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_projection<double>(cpu, 1e-9);
    test_projection<float>(cpu, 5e-6);
    test_projection<neuralforge::f16>(cpu, 0.003);
    test_training(cpu);
    test_validation(cpu);
}
