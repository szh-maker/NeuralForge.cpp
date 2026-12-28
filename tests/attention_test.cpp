#include <neuralforge/nn/scaled_dot_product_attention.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>

#include "attention_checks.h"

namespace {

using namespace attention_test;
using neuralforge::CpuEngine;
using neuralforge::f16;

void test_gradients(const CpuEngine& cpu) {
    const ScaledDotProductAttention<double> attention;
    const auto keys = shape({1, 1, 3, 2});
    const auto values = shape({1, 1, 3, 3});
    std::array q{0.1, -0.7, 0.8, 0.9, -1.5, 1.};
    std::array k{1., 0.2, -0.25, -0.8, 0.35, 0.7};
    std::array v{1., 3., -2., 0.3, 0.5, 2., 1.5, 0., -1.};
    constexpr std::array upstream{0.1, -0.5, 0.7, 1.5, 2., -1., 0.8, 0.3, -1.5};
    const auto query = [&] { return take(cpu.from_host<double>(keys, q)); };
    const auto key = [&] { return take(cpu.from_host<double>(keys, k)); };
    const auto value = [&] { return take(cpu.from_host<double>(values, v)); };
    // 前向的三个临时张量在调用结束后已销毁，反向仍能使用训练记录。
    auto pass = take(attention.forward_train(cpu, query(), key(), value()));
    const auto dy = take(cpu.from_host<double>(values, upstream));
    const auto g = take(attention.backward(cpu, pass, dy));
    const auto objective = [&] {
        const auto y = read(cpu, take(attention.forward(cpu, query(), key(), value())));
        return std::inner_product(y.begin(), y.end(), upstream.begin(), 0.);
    };
    const auto compare = [&](auto& input, const Tensor<double>& gradient) {
        constexpr double step = 1e-5;
        const auto dx = read(cpu, gradient);
        check(dx.size() == input.size(), "one gradient for every input element");
        for (std::size_t i = 0; i < input.size(); ++i) {
            const auto original = input[i];
            input[i] = original + step;
            const auto plus = objective();
            input[i] = original - step;
            const auto minus = objective();
            input[i] = original;
            check(std::abs(dx[i] - (plus - minus) / (2 * step)) < 1e-9, "central difference for Q, K and V");
        }
    };
    compare(q, g.dq);
    compare(k, g.dk);
    compare(v, g.dv);
    auto moved = std::move(pass);
    const auto stale = attention.backward(cpu, pass, dy);
    check(!stale && stale.error().code == EngineErrorCode::invalid_tensor, "reject a moved-from training pass");
    const auto output = std::move(moved.output);
    check(output.layout().shape() == values, "extract the output without invalidating the backward cache");
    const auto repeated = take(attention.backward(cpu, moved, dy));
    check(read(cpu, g.dq) == read(cpu, repeated.dq) && read(cpu, g.dk) == read(cpu, repeated.dk)
          && read(cpu, g.dv) == read(cpu, repeated.dv), "another forward does not invalidate the saved probabilities");
}

void test_f16(const CpuEngine& cpu) {
    const ScaledDotProductAttention<f16> attention;
    const auto keys = shape({1, 1, 2, 4});
    const auto values = shape({1, 1, 2, 1});
    const auto q = take(cpu.from_host<f16>(keys, std::array<f16, 8>{0, 0, 0, 0, 1, 0, 0, 0}));
    const auto k = take(cpu.from_host<f16>(keys, std::array<f16, 8>{0, -1, 0, 0, 0, 1, 0, 0}));
    const auto v = take(cpu.from_host<f16>(values, std::array<f16, 2>{2, 4}));
    const auto dy = take(cpu.from_host<f16>(values, std::array<f16, 2>{1, 2}));
    const auto pass = take(attention.forward_train(cpu, q, k, v));
    const auto g = take(attention.backward(cpu, pass, dy));
    check(read(cpu, pass.output) == std::vector<f16>{2, 3}, "half precision attention output");
    check(read(cpu, g.dq) == std::vector<f16>{0, 0, 0, 0, 0, 1, 0, 0}, "half precision query gradient");
    check(read(cpu, g.dk) == std::vector<f16>{-0.5f, 0, 0, 0, 0.5f, 0, 0, 0}, "half precision key gradient");
    check(read(cpu, g.dv) == std::vector<f16>{2, 1}, "half precision value gradient");
}

void test_f16_intermediates(const CpuEngine& cpu) {
    const ScaledDotProductAttention<f16> attention;
    const auto dims = shape({1, 1, 2, 2});
    const auto matrix = [&](std::array<f16, 4> data) { return take(cpu.from_host<f16>(dims, data)); };
    const auto column = [&](std::array<f16, 2> data) { return take(cpu.from_host<f16>(shape({1, 1, 2, 1}), data)); };
    const auto v = column({1, 3});
    // 80000 超出 f16 范围，但缩放后的得分可表示。相邻的 40000 和 40001 则会舍入到同一值。
    const auto large = matrix({200, 200, 200, 200});
    const auto y = take(attention.forward(cpu, large, large, v));
    check(read(cpu, y) == std::vector<f16>{1, 2}, "scale large half precision scores before narrowing");
    const auto q = matrix({200, 1, 200, 1});
    const auto k = matrix({200, 0, 200, 1});
    const auto pass = take(attention.forward_train(cpu, q, k, v));
    const double scale = 1. / std::sqrt(2.);
    const double expected = 1. + 2. / (1. + std::exp(-scale));
    check(std::abs(static_cast<float>(read(cpu, pass.output)[1]) - expected) < 1e-3, "preserve unit score differences");

    // 第二个概率小到会舍入为 f16 零，但与 V、dY 的乘积均可表示。
    const auto wide = column({0, 32768});
    const auto tail = take(attention.forward_train(cpu, column({0, 1}), column({0, -20}), wide));
    const auto gradients = take(attention.backward(cpu, tail, wide));
    const double weighted = 32768. / (1. + std::exp(20.));
    for (const auto* result : {&tail.output, &gradients.dv}) {
        check(std::abs(static_cast<float>(read(cpu, *result)[1]) - weighted) < 3e-8, "retain small attention probabilities");
    }

    // 第二行 dP 为 [a², a² + 1]，无论公共项能否由 f16 表示，dQ 的末项都为 scale / 4。
    const auto zero = take(cpu.zeros<f16>(dims));
    const auto key = matrix({0, 0, 0, 1});
    for (float a : {200.f, 300.f}) {
        const auto saved = take(attention.forward_train(cpu, zero, key, matrix({a, 0, a, 1})));
        const auto g = take(attention.backward(cpu, saved, matrix({0, 0, a, 1})));
        const auto dq = read(cpu, g.dq);
        check(dq[0] == 0 && dq[1] == 0 && dq[2] == 0 && std::abs(static_cast<float>(dq[3]) - scale / 4.) < 1e-4,
              "preserve unit differences in large probability gradients");
        check(read(cpu, g.dk) == std::vector<f16>(4), "large probability gradients leave zero key gradients finite");
        check(read(cpu, g.dv) == std::vector<f16>{a / 2, 0.5f, a / 2, 0.5f}, "finite value gradients");
    }
}

void test_capacity(const CpuEngine& cpu) {
    const ScaledDotProductAttention<float> attention;
    const auto scalar = take(cpu.zeros<float>(shape({1, 1, 1, 1})));
    // 广播无需真正分配数据。输入元素数可表示，但 T × T 得分或输出字节数溢出。
    constexpr auto length = std::size_t{1} << (std::numeric_limits<std::size_t>::digits / 2);
    const auto tokens = take(cpu.broadcast_view(scalar, shape({1, 1, length, 1})));
    const auto scores = attention.forward(cpu, tokens, tokens, tokens);
    check(!scores && scores.error().code == EngineErrorCode::size_overflow, "reject overflowing attention scores");
    constexpr auto width = std::numeric_limits<std::size_t>::max() / sizeof(float);
    const auto q = take(cpu.broadcast_view(scalar, shape({1, 1, 2, 1})));
    const auto v = take(cpu.broadcast_view(scalar, shape({1, 1, 2, width})));
    const auto result = attention.forward_train(cpu, q, q, v);
    check(!result && result.error().code == EngineErrorCode::size_overflow, "reject overflowing value output");
}

void test_context(const CpuEngine& cpu) {
    const ScaledDotProductAttention<float> attention;
    const auto other = take(CpuEngine::create());
    const auto dims = shape({1, 1, 1, 1});
    auto input = take(cpu.zeros<float>(dims));
    const auto x = std::move(input);
    const auto invalid = attention.forward(cpu, x, input, x);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_tensor, "reject moved-from input");
    const auto y = take(other.zeros<float>(dims));
    const auto value = attention.forward(cpu, x, x, y);
    const auto pass = take(attention.forward_train(cpu, x, x, x));
    const auto dy = attention.backward(cpu, pass, y);
    const auto foreign = attention.backward(other, pass, y);
    check(!value && !dy && !foreign && value.error().code == EngineErrorCode::device_mismatch
          && value.error().code == dy.error().code && dy.error().code == foreign.error().code,
          "reject foreign values, upstream gradients and training passes");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_interleaved(cpu);
    test_inputs(cpu);
    test_gradients(cpu);
    test_f16(cpu);
    test_f16_intermediates(cpu);
    test_value_range(cpu, 27, f16::max_finite());
    test_value_range(cpu, 10, std::numeric_limits<float>::max());
    test_capacity(cpu);
    test_context(cpu);
}
