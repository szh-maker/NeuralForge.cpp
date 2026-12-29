#include <neuralforge/nn/scaled_dot_product_attention.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/engine/gpu_engine.h>

#include "attention_checks.h"

namespace {

using namespace attention_test;
using neuralforge::EngineResult;
using neuralforge::GpuEngine;

void test_command_batch(const GpuEngine& gpu) {
    using Attention = ScaledDotProductAttention<float>;
    const Attention attention;
    const auto zeros = take(gpu.zeros<float>(shape({1, 1, 1, 1})));
    const auto qk = take(gpu.broadcast_view(zeros, shape({1, 1, 4, 2})));
    const auto dims = shape({1, 1, 4, 1});
    const auto v = take(gpu.from_host<float>(dims, std::array{1.f, 3.f, 5.f, 7.f}));
    const auto dy = take(gpu.from_host<float>(dims, std::array{1.f, 0.f, 0.f, 0.f}));
    std::optional<Tensor<float>> output;
    std::optional<Attention::Gradients> gradients;
    const auto status = gpu.with_command_batch([&]() -> EngineResult<void> {
        auto pass = take(attention.forward_train(gpu, qk, qk, v));
        output.emplace(std::move(pass.output));
        gradients.emplace(take(attention.backward(gpu, pass, dy)));
        return {};
    });
    check(status && output && gradients, "run attention forward and backward in one command batch");
    // 每个查询的输出为可见值的均值，只有第一个查询收到上游梯度。
    const auto y = read(gpu, *output);
    for (std::size_t i = 0; i < y.size(); ++i) {
        check(std::abs(y[i] - static_cast<float>(i + 1)) < 1e-6f, "uniform attention prefix mean");
    }
    check(read(gpu, gradients->dv) == std::vector<float>{1, 0, 0, 0}, "no first-query gradient reaches future tokens");
    const std::vector<float> zero_gradient(8);
    check(read(gpu, gradients->dq) == zero_gradient && read(gpu, gradients->dk) == zero_gradient,
          "zero queries and keys have zero score-path gradients");
}

void test_score_limit(const GpuEngine& gpu) {
    const auto scalar = take(gpu.zeros<float>(shape({1, 1, 1, 1})));
    const auto x = take(gpu.broadcast_view(scalar, shape({2, 1, 32768, 1})));
    const auto result = ScaledDotProductAttention<float>{}.forward(gpu, x, x, x);
    check(!result && result.error().code == EngineErrorCode::size_overflow, "check B H T T before allocating scores");
    constexpr std::size_t tokens = 2049;
    constexpr auto width = std::numeric_limits<std::int32_t>::max() / tokens + 1;
    const auto q = take(gpu.broadcast_view(scalar, shape({1, 1, tokens, 1})));
    const auto v = take(gpu.broadcast_view(scalar, shape({1, 1, tokens, width})));
    const auto output = ScaledDotProductAttention<float>{}.forward(gpu, q, q, v);
    check(!output && output.error().code == EngineErrorCode::size_overflow, "check B H T Dv before allocating scores");
}

void test_weighted_tiles(const GpuEngine& gpu, std::size_t heads, std::size_t length) {
    // 不同的头数和尺寸覆盖分块内核的完整块与边缘块。各列为常量，任何前缀的平均值都应等于该列。
    const auto dims = shape({1, heads, length, length});
    const auto scores = take(gpu.zeros<float>(dims));
    const auto p = take(gpu.causal_softmax(scores, 1.f));
    constexpr float limit = std::numeric_limits<float>::max();
    std::vector<float> values(dims.numel());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = (i % length) % 2 == 0 ? limit : -limit;
    }
    const auto v = take(gpu.from_host<float>(dims, values));
    const auto y = read(gpu, take(gpu.batched_weighted_sum(p, v)));
    check(y.size() == values.size(), "one weighted result per value");
    // P、V 分别占同一缓冲区的一半。共享内核应在完整块和尾块上保留有限值写回规则。
    auto data = read(gpu, p);
    data.insert(data.end(), values.begin(), values.end());
    const auto packed = take(gpu.from_host<float>(shape({2, heads, length, length}), data));
    const auto weights = take(gpu.slice_view(packed, 0, 0, 1));
    const auto inputs = take(gpu.slice_view(packed, 0, 1, 1));
    const auto shared = read(gpu, take(gpu.batched_weighted_sum(weights, inputs)));
    check(shared.size() == values.size(), "one weighted result per shared value");
    for (std::size_t i = 0; i < values.size(); ++i) {
        check(std::abs(y[i] / values[i] - 1.f) < 5e-6f, "finite weighted sum in full and partial tiles");
        check(std::abs(shared[i] / values[i] - 1.f) < 5e-6f, "finite weighted sum in shared tiles");
    }
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_interleaved(*gpu);
    test_inputs(*gpu);
    test_value_range(*gpu, 10, std::numeric_limits<float>::max());
    test_weighted_tiles(*gpu, 1, 33);
    test_weighted_tiles(*gpu, 1, 65);
    test_weighted_tiles(*gpu, 4, 65);
    test_command_batch(*gpu);
    test_score_limit(*gpu);
}
