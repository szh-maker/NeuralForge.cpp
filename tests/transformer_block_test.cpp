#include <neuralforge/model/transformer_block.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/optim/sgd.h>

#include "transformer_block_checks.h"

namespace {

using namespace transformer_block_test;
using neuralforge::CpuEngine;
using Block = TransformerBlock<double>;

void test_training(const CpuEngine& cpu) {
    std::mt19937_64 rng{130}, explicit_rng{130};
    const auto block = take(Block::create(cpu, 4, 2, rng));
    const auto other = take(Block::create(cpu, 4, 2, 16, explicit_rng));
    check(block.embed_dim() == 4 && block.num_heads() == 2 && block.hidden_dim() == 16 && rng == explicit_rng,
          "default and explicit widths consume the same random sequence");
    auto params = take(block.make_parameters(cpu));
    const std::array shapes{shape({1, 4}), shape({1, 4}), shape({12, 4}), shape({12, 1}), shape({4, 4}), shape({4, 1}),
                            shape({1, 4}), shape({1, 4}), shape({16, 4}), shape({16, 1}), shape({4, 16}), shape({4, 1})};
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(params[i].value().layout().shape() == shapes[i], "parameter order");
        for (std::size_t j = 0; j < i; ++j) {
            check(cpu.check_disjoint(params[i].value(), params[j].value()).has_value(), "independent parameters");
        }
    }
    const auto dims = shape({2, 3, 4});
    std::vector<double> data(dims.numel());
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<double>(i % 7) / 4. - 0.5;
    }
    const auto x = take(cpu.from_host<double>(dims, data));
    const auto pass = take(block.forward_train(cpu, x));
    const auto initial = read(cpu, pass.output);
    check(initial == read(cpu, take(other.forward(cpu, x))) && data == read(cpu, x), "inference agrees and input is unchanged");
    std::fill(data.begin() + 4, data.end(), -0.25);
    const auto changed = take(cpu.from_host<double>(dims, data));
    const auto later = take(block.forward_train(cpu, changed));
    const auto altered = read(cpu, later.output);
    check(std::equal(initial.begin(), initial.begin() + 4, altered.begin()), "causality across tokens and batches");

    std::vector<double> upstream(dims.numel());
    upstream.front() = 1.;
    const auto dy = take(cpu.from_host<double>(dims, upstream));
    const auto copy = block;
    const auto gradients = take(copy.backward(cpu, pass, dy));
    const auto repeated = take(block.backward(cpu, pass, dy));
    const auto dx = read(cpu, gradients.dx);
    check(read(cpu, dy) == upstream && dx == read(cpu, repeated.dx) && cpu.check_disjoint(repeated.dx, gradients.dx),
          "a shared pass can be reused without changing dy");
    check(std::all_of(dx.begin() + 4, dx.end(), [](double v) { return v == 0.; }), "no gradient reaches a future or foreign token");

    const auto optimizer = take(neuralforge::SGD<double>::create(1e-4));
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(optimizer.step(cpu, params[i], gradients.dparams[i]).has_value(), "update TransformerBlock parameters");
    }
    check(read(cpu, take(block.forward(cpu, x))).front() < initial.front(), "one SGD step decreases the selected output");
}

void test_residuals(const CpuEngine& cpu) {
    // 两个子层均为零时，前向和反向都只能经过残差分支。
    using T = neuralforge::f16;
    std::mt19937_64 rng{22};
    const auto block = take(TransformerBlock<T>::create(cpu, 4, 1, 7, rng));
    const auto params = take(block.make_parameters(cpu));
    for (const auto& param : params) {
        auto value = param.value();
        check(cpu.zero_inplace(value).has_value(), "zero all weights and biases");
    }
    const auto dims = shape({1, 2, 4});
    const auto x = take(cpu.from_host<T>(dims, std::array<T, 8>{0, 1, -1, 2, -2, 3, 7, 4}));
    const auto dy = take(cpu.from_host<T>(dims, std::array<T, 8>{-3, 1, 2, 5, 2, -1, 0, 1}));
    auto pass = take(block.forward_train(cpu, x));
    check(read(cpu, pass.output) == read(cpu, x) && cpu.check_disjoint(pass.output, x), "identity residual forward");
    check(cpu.zero_inplace(pass.output).has_value(), "reuse output storage");
    const auto g = take(block.backward(cpu, pass, dy));
    check(read(cpu, g.dx) == read(cpu, dy) && cpu.check_disjoint(g.dx, dy), "identity residual backward");
}

void test_validation(const CpuEngine& cpu) {
    const auto reject = [](const auto& result, EngineErrorCode error) {
        check(!result && result.error().code == error, "TransformerBlock validation error");
    };
    std::mt19937_64 rng{91};
    const auto initial = rng;
    reject(Block::create(cpu, 0, 1, rng), EngineErrorCode::invalid_argument);
    reject(Block::create(cpu, 4, 0, rng), EngineErrorCode::invalid_argument);
    reject(Block::create(cpu, 4, 3, rng), EngineErrorCode::invalid_argument);
    reject(Block::create(cpu, 4, 2, 0, rng), EngineErrorCode::invalid_argument);
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    reject(Block::create(cpu, limit / 4 + 1, 1, rng), EngineErrorCode::size_overflow);
    reject(Block::create(cpu, 4, 2, limit, rng), EngineErrorCode::size_overflow);
    check(rng == initial, "reject invalid dimensions before initialization");
    const auto block = take(Block::create(cpu, 4, 2, 5, rng));
    const auto x = take(cpu.zeros<double>(shape({2, 3, 4})));
    auto original = take(block.forward_train(cpu, x));
    const auto pass = std::move(original);
    reject(block.backward(cpu, original, x), EngineErrorCode::invalid_argument);
    reject(take(Block::create(cpu, 4, 2, 5, rng)).backward(cpu, pass, x), EngineErrorCode::invalid_argument);
    reject(block.forward(cpu, take(cpu.zeros<double>(shape({6, 4})))), EngineErrorCode::layout_error);
    reject(block.forward_train(cpu, take(cpu.zeros<double>(shape({2, 0, 4})))), EngineErrorCode::empty_reduction);
    reject(block.forward(cpu, take(cpu.zeros<double>(shape({2, 3, 5})))), EngineErrorCode::shape_mismatch);
    reject(block.backward(cpu, pass, take(cpu.reshape_view(x, shape({3, 2, 4})))), EngineErrorCode::shape_mismatch);
    const auto reversed = take(cpu.slice_view(x, 1, 2, 3, -1));
    reject(block.forward_train(cpu, reversed), EngineErrorCode::unsupported_layout);
    reject(block.backward(cpu, pass, reversed), EngineErrorCode::unsupported_layout);
    const auto foreign = take(CpuEngine::create());
    const auto y = take(foreign.zeros<double>(x.layout().shape()));
    reject(block.forward(cpu, y), EngineErrorCode::device_mismatch);
    reject(block.backward(cpu, pass, y), EngineErrorCode::device_mismatch);
    reject(block.make_parameters(foreign), EngineErrorCode::device_mismatch);

    const auto empty = take(cpu.zeros<double>(shape({0, 3, 4})));
    const auto saved = take(block.forward_train(cpu, empty));
    const auto gradients = take(block.backward(cpu, saved, empty));
    check(saved.output.layout().shape() == empty.layout().shape() && gradients.dx.layout().shape() == empty.layout().shape(),
          "preserve empty batch");
    for (const auto& gradient : gradients.dparams) {
        check(read(cpu, gradient) == std::vector<double>(gradient.layout().shape().numel()), "zero parameter gradients for empty input");
    }
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create(4));
    test_gradients<double>(cpu, 1e-9);
    test_gradients<float>(cpu, 5e-6);
    test_gradients<neuralforge::f16>(cpu, 0.005);
    test_training(cpu);
    test_residuals(cpu);
    test_validation(cpu);
}
