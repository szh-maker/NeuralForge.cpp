#include <neuralforge/nn/feed_forward.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/layer_norm.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/multi_head_attention.h>
#include <neuralforge/optim/sgd.h>

#include "feed_forward_checks.h"

namespace {

using namespace feed_forward_test;
using neuralforge::CpuEngine;
using FFN = FeedForward<double>;

void test_training(const CpuEngine& cpu) {
    std::mt19937_64 rng{17}, explicit_rng{17};
    const auto layer = take(FFN::create(cpu, 3, rng));
    const auto other = take(FFN::create(cpu, 3, 12, explicit_rng));
    check(layer.embed_dim() == 3 && layer.hidden_dim() == 12 && rng == explicit_rng, "default fourfold expansion");
    auto params = take(layer.make_parameters(cpu));
    const auto shapes = std::array{shape({12, 3}), shape({12, 1}), shape({3, 12}), shape({3, 1})};
    const auto x = take(cpu.from_host<double>(shape({1, 2, 3}), std::array{1., -0.5, 0.25, 0., 1., -1.}));
    const auto pass = take(layer.forward_train(cpu, x));
    const auto before = read(cpu, pass.output);
    check(before == read(cpu, take(other.forward(cpu, x))), "implicit and explicit hidden widths agree");
    const auto dy = take(cpu.from_host<double>(shape({1, 2, 3}), std::array{1., 0., 0., 0., 0., 0.}));
    const auto second = take(layer.forward_train(cpu, dy));
    const auto copy = layer;
    const auto gradients = take(copy.backward(cpu, pass, dy));
    const auto repeated = take(layer.backward(cpu, pass, dy));
    const auto dx = read(cpu, gradients.dx);
    check(cpu.check_disjoint(gradients.dx, repeated.dx) && dx == read(cpu, repeated.dx), "independent gradients from a shared pass");
    check(dx != read(cpu, take(layer.backward(cpu, second, dy)).dx), "training records keep distinct activations");
    check(std::all_of(dx.begin() + 3, dx.end(), [](double v) { return v == 0.; }), "no gradient crosses token boundaries");
    const auto optimizer = take(neuralforge::SGD<double>::create(0.001));
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(params[i].value().layout().shape() == shapes[i], "projection parameter order");
        check(optimizer.step(cpu, params[i], gradients.dparams[i]).has_value(), "update shared weights and biases");
    }
    check(read(cpu, take(layer.forward(cpu, x))).front() < before.front(), "SGD decreases the selected output");
}

void test_validation(const CpuEngine& cpu) {
    const auto reject = [](const auto& result, EngineErrorCode error) {
        check(!result && result.error().code == error, "FeedForward validation error");
    };
    std::mt19937_64 rng{13};
    const auto initial = rng;
    reject(FFN::create(cpu, 0, rng), EngineErrorCode::invalid_argument);
    reject(FFN::create(cpu, 3, 0, rng), EngineErrorCode::invalid_argument);
    reject(FFN::create(cpu, std::numeric_limits<std::size_t>::max() / 4 + 1, rng), EngineErrorCode::size_overflow);
    check(initial == rng, "invalid dimensions leave RNG untouched");
    const auto square = take(Linear<double>::create(cpu, 4, 4, rng));
    const auto up = take(Linear<double>::create(cpu, 4, 7, rng));
    reject(FFN::create(cpu, up, square), EngineErrorCode::shape_mismatch);
    reject(take(FFN::create(cpu, square, square)).make_parameters(cpu), EngineErrorCode::overlapping_write);

    const auto layer = take(FFN::create(cpu, 4, 7, rng));
    const auto x = take(cpu.zeros<double>(shape({2, 3, 4})));
    auto original = take(layer.forward_train(cpu, x));
    const auto pass = std::move(original);
    reject(layer.backward(cpu, original, x), EngineErrorCode::invalid_argument);
    reject(take(FFN::create(cpu, 4, 7, rng)).backward(cpu, pass, x), EngineErrorCode::invalid_argument);
    reject(layer.forward(cpu, take(cpu.zeros<double>(shape({6, 4})))), EngineErrorCode::layout_error);
    reject(layer.forward(cpu, take(cpu.zeros<double>(shape({2, 3, 5})))), EngineErrorCode::shape_mismatch);
    reject(layer.backward(cpu, pass, take(cpu.reshape_view(x, shape({3, 2, 4})))), EngineErrorCode::shape_mismatch);
    const auto reversed = take(cpu.slice_view(x, 1, 2, 3, -1));
    reject(layer.forward_train(cpu, reversed), EngineErrorCode::unsupported_layout);
    reject(layer.backward(cpu, pass, reversed), EngineErrorCode::unsupported_layout);
    const auto foreign = take(CpuEngine::create());
    const auto y = take(foreign.zeros<double>(x.layout().shape()));
    reject(FFN::create(foreign, up, square), EngineErrorCode::device_mismatch);
    reject(layer.forward(cpu, y), EngineErrorCode::device_mismatch);
    reject(layer.backward(cpu, pass, y), EngineErrorCode::device_mismatch);
    reject(layer.make_parameters(foreign), EngineErrorCode::device_mismatch);
    for (const auto& dims : {shape({0, 3, 4}), shape({2, 0, 4})}) {
        const auto empty = take(cpu.zeros<double>(dims));
        const auto saved = take(layer.forward_train(cpu, empty));
        const auto gradients = take(layer.backward(cpu, saved, empty));
        check(saved.output.layout().shape() == dims && gradients.dx.layout().shape() == dims, "preserve empty token dimensions");
        for (const auto& gradient : gradients.dparams) {
            check(read(cpu, gradient) == std::vector<double>(gradient.layout().shape().numel()), "zero gradients for empty tokens");
        }
    }
}

// 对一个完整的 Pre-LN 残差路径做输入梯度检查，覆盖两个分支的梯度相加。
void test_pre_norm(const CpuEngine& cpu) {
    std::mt19937_64 rng{71};
    const auto norm1 = take(neuralforge::LayerNorm<double>::create(cpu, 4));
    const auto attention = take(neuralforge::MultiHeadAttention<double>::create(cpu, 4, 2, rng));
    const auto norm2 = take(neuralforge::LayerNorm<double>::create(cpu, 4));
    const auto ffn = take(FFN::create(cpu, 4, 9, rng));
    const auto dims = shape({1, 2, 4});
    std::array data{0.2, 0.7, -0.5, 0.8, 0.4, -0.3, 0.6, 1.};
    constexpr std::array weights{0.4, -0.1, 0.7, 0.3, -0.2, 0.1, 0.9, -0.6};
    const auto x = take(cpu.from_host<double>(dims, data));
    const auto dy = take(cpu.from_host<double>(dims, weights));
    const auto first = take(norm1.forward_train(cpu, x));
    auto attn = take(attention.forward_train(cpu, first.output));
    check(cpu.add_inplace(attn.output, x).has_value(), "attention residual");
    const auto second = take(norm2.forward_train(cpu, attn.output));
    const auto pass = take(ffn.forward_train(cpu, second.output));
    const auto dffn = take(ffn.backward(cpu, pass, dy));
    auto dh = take(norm2.backward(cpu, second, dffn.dx));
    check(cpu.add_inplace(dh.dx, dy).has_value(), "feed-forward residual gradient");
    const auto dattn = take(attention.backward(cpu, attn, dh.dx));
    auto dx = take(norm1.backward(cpu, first, dattn.dx));
    check(cpu.add_inplace(dx.dx, dh.dx).has_value(), "attention residual gradient");
    const auto actual = read(cpu, dx.dx);
    const auto loss = [&] {
        const auto input = take(cpu.from_host<double>(dims, data));
        auto h = take(attention.forward(cpu, take(norm1.forward(cpu, input))));
        check(cpu.add_inplace(h, input).has_value(), "attention skip connection");
        auto out = take(ffn.forward(cpu, take(norm2.forward(cpu, h))));
        check(cpu.add_inplace(out, h).has_value(), "feed-forward skip connection");
        const auto values = read(cpu, out);
        return std::inner_product(values.begin(), values.end(), weights.begin(), 0.);
    };
    constexpr double step = 1e-5;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const auto saved = data[i];
        data[i] = saved + step;
        const auto high = loss();
        data[i] = saved - step;
        const auto low = loss();
        data[i] = saved;
        check(std::abs(actual[i] - (high - low) / (2 * step)) < 1e-7, "Pre-LN input gradient matches finite differences");
    }
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create(4));
    test_gradients<double>(cpu, 1e-9);
    test_gradients<float>(cpu, 2e-6);
    test_gradients<neuralforge::f16>(cpu, 2e-3);
    test_training(cpu);
    test_validation(cpu);
    test_pre_norm(cpu);
}
