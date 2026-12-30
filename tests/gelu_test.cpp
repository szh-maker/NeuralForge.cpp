#include <neuralforge/nn/gelu.h>

#include <array>
#include <cstddef>
#include <type_traits>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>

#include "gelu_checks.h"

namespace {

void test_parallel(const neuralforge::CpuEngine& serial) {
    using namespace gelu_test;
    const auto parallel = take(neuralforge::CpuEngine::create(4));
    // 每块的起点可能落在行内，末块也没有填满。
    const auto run = [](const neuralforge::CpuEngine& engine) {
        std::size_t index = 0;
        const auto packed = take(engine.generate<float>(shape({257, 67}), [&] {
            return static_cast<float>(index++ % 113) / 8.f - 7.f;
        }));
        const auto x = take(engine.transpose_view(packed));
        const auto dy = take(engine.slice_view(x, 1, 256, 257, -1));
        return std::array{read(engine, take(engine.gelu(x))), read(engine, take(engine.gelu_backward(x, dy)))};
    };
    check(run(serial) == run(parallel), "parallel blocks preserve strided element order");
}

} // namespace

int main() {
    using namespace gelu_test;
    using neuralforge::f16;
    static_assert(std::is_empty_v<GELU<float>>);
    const auto cpu = take(neuralforge::CpuEngine::create());
    test_gradients<float>(cpu, 2e-6);
    test_gradients<double>(cpu, 1e-9);
    test_gradients<f16>(cpu, 5e-4);
    test_extremes<float>(cpu);
    test_extremes<double>(cpu);
    test_inputs(cpu);
    test_parallel(cpu);

    // -6 处的导数小于 f16 的最小次正规数，乘以上游梯度后可表示。
    const auto dims = shape({1, 1});
    const auto x = take(cpu.from_host<f16>(dims, std::array{f16{-6}}));
    const auto dy = take(cpu.from_host<f16>(dims, std::array{f16::max_finite()}));
    const auto dx = read(cpu, take(cpu.gelu_backward(x, dy)));
    check(dx[0] == f16{-5.0503413e-5f}, "round the half gradient only after multiplying by the upstream value");
}
