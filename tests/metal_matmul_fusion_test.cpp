#include <backend/metal/matmul_probe.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/gpu_engine.h>

namespace {

using neuralforge::GpuEngine;
using neuralforge::Shape;
using neuralforge::detail::metal::MatmulEpilogue;
using neuralforge::detail::metal::MatmulKernel;
using neuralforge::detail::metal::MatmulProbe;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_fused_views(const GpuEngine& gpu) {
    // 同时覆盖完整输出块和三条轴上的尾块。点积恒为 17，所有有限结果都能精确表示。
    constexpr std::size_t rows = 65, inner = 17, cols = 67;
    const auto lhs = Shape::create({rows, inner});
    const auto rhs = Shape::create({inner, cols});
    const auto column = Shape::create({2 * rows, 1});
    check(lhs && rhs && column, "create fusion shapes");
    const auto left = gpu.generate<float>(*lhs, [] { return 1.f; });
    const auto right = gpu.generate<float>(*rhs, [] { return 1.f; });
    std::array<float, 2 * rows> values{};
    for (std::size_t row = 0; row < rows; ++row) {
        values[2 * row + 1] = static_cast<float>(row) - 49.f;
    }
    values[1] = std::numeric_limits<float>::quiet_NaN();
    values[3] = std::numeric_limits<float>::infinity();
    values.back() = -std::numeric_limits<float>::infinity();
    const auto storage = gpu.from_host<float>(*column, values);
    check(left && right && storage, "upload fusion inputs");
    const auto bias = gpu.slice_view(*storage, 0, values.size() - 1, rows, -2);
    check(bias.has_value(), "reverse bias rows with offset and stride");

    const bool simdgroup = neuralforge::detail::metal::supports_simdgroup_matmul();
    for (const auto kernel : {MatmulKernel::naive, MatmulKernel::tiled, MatmulKernel::register_tiled,
                              MatmulKernel::register_tiled_4x4, MatmulKernel::simdgroup}) {
        if (kernel == MatmulKernel::simdgroup && !simdgroup) {
            continue;
        }
        for (const auto operation : {MatmulEpilogue::bias, MatmulEpilogue::bias_relu}) {
            std::array<double, 1> sample{};
            MatmulProbe probe{kernel, 0, 1, sample, operation};
            const bool relu = operation == MatmulEpilogue::bias_relu;
            const auto result = relu ? gpu.matmul_bias_positive(*left, *right, *bias) : gpu.matmul_bias(*left, *right, *bias);
            std::array<float, rows * cols> actual{};
            check(result && probe.complete() && gpu.read(*result, actual), "execute exactly one requested fused kernel");
            for (std::size_t i = 0; i < actual.size(); ++i) {
                const float expected = 17.f + values[values.size() - 1 - 2 * (i / cols)];
                if (relu && expected <= 0.f) {
                    check(actual[i] == 0.f && !std::signbit(actual[i]), "ReLU produces positive zero");
                } else {
                    check(std::isnan(expected) ? std::isnan(actual[i]) : actual[i] == expected, "preserve row bias and NaNs");
                }
            }
        }
    }
}

void test_shared_kernels(const GpuEngine& gpu) {
    // 强制选择每个单缓冲区入口，防止自动回退掩盖管线加载或参数绑定错误。
    constexpr std::size_t length = 33, width = 17;
    const auto shape = Shape::create({1, length, 3 * width});
    check(shape.has_value(), "create packed input shape");
    std::array<float, length * 3 * width> data{};
    for (std::size_t row = 0; row < length; ++row) {
        const auto offset = row * 3 * width;
        data[offset + row % width] = 1.f;
        for (std::size_t col = 0; col < width; ++col) {
            data[offset + width + col] = static_cast<float>(row * width + col);
        }
    }
    const auto packed = gpu.from_host<float>(*shape, data);
    check(packed.has_value(), "upload packed inputs");
    const auto q = gpu.slice_view(*packed, 2, 0, width);
    const auto k = gpu.slice_view(*packed, 2, width, width);
    check(q && k, "slice interleaved queries and keys");
    const auto kt = gpu.permute_view(*k, {0, 2, 1});
    check(kt.has_value(), "transpose packed keys");
    const bool simdgroup = neuralforge::detail::metal::supports_simdgroup_matmul();
    for (const auto kernel : {MatmulKernel::shared, MatmulKernel::shared_tiled, MatmulKernel::shared_simdgroup}) {
        if (kernel == MatmulKernel::shared_simdgroup && !simdgroup) {
            continue;
        }
        std::array<double, 1> sample{};
        MatmulProbe probe{kernel, 0, 1, sample};
        const auto scores = gpu.batched_matmul(*q, *kt);
        std::array<float, length * length> actual{};
        check(scores && probe.complete() && gpu.read(*scores, actual), "execute the requested single-binding kernel");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const auto expected = (i % length) * width + (i / length) % width;
            check(actual[i] == static_cast<float>(expected), "each query selects one component of every key");
        }
    }
}

void test_classification_batch(const GpuEngine& gpu) {
    const auto matrix = Shape::create({2, 2});
    const auto row = Shape::create({1, 2});
    check(matrix && row, "create classification shapes");
    const auto weight = gpu.from_host<float>(*matrix, std::array{2.f, 0.f, 0.f, 3.f});
    const auto input = gpu.from_host<float>(*matrix, std::array{1.f, 0.f, 0.f, 1.f});
    const auto correct = gpu.from_host<int>(*row, std::array{0, 1});
    const auto reversed = gpu.from_host<int>(*row, std::array{1, 0});
    check(weight && input && correct && reversed, "upload classification inputs");

    // 每批只有一次乘法。若清零计数时提前同步，统计内核的额外提交会使探针校验失败。
    std::array<double, 2> samples{};
    MatmulProbe probe{MatmulKernel::naive, 0, 1, samples};
    for (std::size_t i = 0; i < samples.size(); ++i) {
        std::array<std::size_t, 4> counts{};
        const auto result = gpu.with_command_batch([&]() -> neuralforge::EngineResult<void> {
            const auto scores = gpu.matmul(*weight, *input);
            check(scores.has_value(), "encode scores before counting");
            const auto matrix_counts = gpu.confusion_matrix(*scores, i == 0 ? *correct : *reversed);
            check(matrix_counts.has_value(), "encode confusion matrix in the same command");
            return gpu.read(*matrix_counts, counts);
        });
        const std::array<std::size_t, 4> expected{1 - i, i, i, 1 - i};
        check(result && counts == expected, "reset counts when reusing the previous output");
    }
    check(probe.complete(), "submit forward and classification together once per batch");
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == neuralforge::EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_fused_views(*gpu);
    test_shared_kernels(*gpu);
    test_classification_batch(*gpu);
}
