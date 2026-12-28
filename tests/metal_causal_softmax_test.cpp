#include <neuralforge/engine/gpu_engine.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <optional>

#include <neuralforge/core/device.h>

#include "causal_softmax_checks.h"

namespace {

using namespace causal_softmax_test;
using neuralforge::EngineResult;
using neuralforge::GpuEngine;

void test_command_batch(const GpuEngine& gpu) {
    // 序列长度超过一个归约线程组，广播视图同时覆盖批次、行和键的零步长。
    constexpr std::size_t tokens = 513;
    const auto dims = shape({2, 1, tokens, tokens});
    const auto scores = take(gpu.broadcast_view(take(gpu.zeros<float>(shape({1, 1, 1, 1}))), dims));
    std::size_t key = 0;
    const auto row = take(gpu.generate<float>(shape({1, 1, 1, tokens}), [&] { return static_cast<float>(key++); }));
    const auto dy = take(gpu.broadcast_view(row, dims));
    std::optional<Tensor<float>> dx;
    const auto status = gpu.with_command_batch([&]() -> EngineResult<void> {
        const auto p = take(gpu.causal_softmax(scores, 0.5f));
        dx.emplace(take(gpu.causal_softmax_backward(p, dy, 0.5f)));
        return {};
    });
    check(status && dx.has_value(), "consume probabilities before ending the command batch");
    const auto grad = read(gpu, *dx);
    for (std::size_t i = 0; i < grad.size(); ++i) {
        const auto query = i / tokens % tokens;
        const auto j = i % tokens;
        // 均匀概率下，第 q 行的加权上游均值是 q / 2。
        const auto mean = static_cast<double>(query) * 0.5;
        const auto expected = 0.5 * (static_cast<double>(j) - mean) / static_cast<double>(query + 1);
        check(j <= query ? std::abs(grad[i] - expected) < 2e-6 : grad[i] == 0.f,
              "uniform prefix gradient across reduction boundaries");
    }
}

void test_size_limit(const GpuEngine& gpu) {
    const auto scalar = take(gpu.zeros<float>(shape({1, 1, 1, 1})));
    const auto huge = take(gpu.broadcast_view(scalar, shape({2, 1, 32768, 32768})));
    const auto p = gpu.causal_softmax(huge, 1.f);
    const auto dx = gpu.causal_softmax_backward(huge, huge, 1.f);
    check(!p && !dx && p.error().code == EngineErrorCode::size_overflow && dx.error().code == p.error().code,
          "check the full logical output before allocating");
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_attention_chain(*gpu);
    test_views(*gpu);
    test_symmetric_gradient(*gpu);
    test_extremes(*gpu);
    test_nonfinite(*gpu);
    test_inputs(*gpu);
    test_command_batch(*gpu);
    test_size_limit(*gpu);
}
