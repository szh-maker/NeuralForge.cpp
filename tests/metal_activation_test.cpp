#include <neuralforge/engine/gpu_engine.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <random>
#include <source_location>
#include <utility>

#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/mse_loss.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/nn/softmax.h>
#include <neuralforge/optim/sgd.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::EngineErrorCode;
using neuralforge::GpuEngine;
using neuralforge::LinearSpec;
using neuralforge::MSELoss;
using neuralforge::ReLU;
using neuralforge::Sequential;
using neuralforge::SGD;
using neuralforge::Shape;
using neuralforge::Softmax;
using neuralforge::Tensor;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename Error>
T take(std::expected<T, Error> result, std::source_location location = std::source_location::current()) {
    if (!result) {
        std::fprintf(stderr, "FAIL: unexpected error at %s:%u\n", location.file_name(), location.line());
        std::exit(EXIT_FAILURE);
    }
    return std::move(*result);
}

Shape matrix(std::size_t rows, std::size_t cols) {
    return take(Shape::create({rows, cols}));
}

template<std::size_t N, typename Engine>
std::array<float, N> read(const Engine& engine, const Tensor<float>& tensor) {
    std::array<float, N> values{};
    check(engine.read(tensor, values).has_value(), "read tensor");
    return values;
}

void check_close(float actual, float expected, const char* operation) {
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::abs(actual - expected) > 1e-5f + 1e-5f * std::abs(expected)) {
        std::fprintf(stderr, "FAIL: %s, Metal %.9g, expected %.9g\n", operation, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

void test_views(const CpuEngine& cpu, const GpuEngine& gpu) {
    const auto base = take(gpu.from_host<float>(matrix(2, 3), std::array{1000.f, 999.f, 998.f, -2.f, 3.f, 0.f}));
    const auto transposed = take(gpu.transpose_view(base));
    const auto input = take(gpu.slice_view(transposed, 0, 2, 3, -1));
    const auto column = take(gpu.slice_view(transposed, 1, 1, 1));
    const auto other = take(gpu.broadcast_view(column, input.layout().shape()));
    // 两个 GPU 操作数共享存储。CPU 对照使用分别按逻辑顺序打包的连续副本。
    const auto x = take(cpu.copy_from(gpu, input));
    const auto y = take(cpu.copy_from(gpu, other));
    const auto compare = [&](const Tensor<float>& result, const Tensor<float>& reference, const char* operation) {
        check(result.layout().shape() == reference.layout().shape() && result.layout().is_contiguous(), operation);
        const auto actual = read<6>(gpu, result);
        const auto expected = read<6>(cpu, reference);
        for (std::size_t i = 0; i < actual.size(); ++i) {
            check_close(actual[i], expected[i], operation);
        }
    };
    const ReLU<float> relu;
    const Softmax<float> softmax;
    const MSELoss<float> mse;
    compare(take(relu.forward(gpu, input)), take(relu.forward(cpu, x)), "ReLU forward");
    compare(take(relu.backward(gpu, input, other)), take(relu.backward(cpu, x, y)), "ReLU backward");
    compare(take(softmax.forward(gpu, input)), take(softmax.forward(cpu, x)), "Softmax forward");
    compare(take(softmax.backward(gpu, input, other)), take(softmax.backward(cpu, x, y)), "Softmax backward");
    compare(take(mse.backward(gpu, input, other)), take(mse.backward(cpu, x, y)), "MSE backward");
    check_close(take(mse.forward(gpu, input, other)), take(mse.forward(cpu, x, y)), "MSE forward");
    check_close(take(gpu.squared_distance(input, other, 2)), take(cpu.squared_distance(x, y, 2)), "custom divisor");
}

void test_numerics(const GpuEngine& gpu) {
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<float>::infinity();
    constexpr auto max = std::numeric_limits<float>::max();
    const auto shape = matrix(1, 4);
    const auto condition = take(gpu.from_host<float>(shape, std::array{-1.f, -0.f, nan, inf}));
    const auto values = take(gpu.from_host<float>(shape, std::array{nan, inf, 1.f, -7.f}));
    const auto dx = read<4>(gpu, take(ReLU<float>{}.backward(gpu, condition, values)));
    check(dx[0] == 0 && !std::signbit(dx[0]) && dx[1] == 0 && !std::signbit(dx[1])
          && std::isnan(dx[2]) && dx[3] == -7.f, "ReLU masks non-finite gradients and propagates NaN inputs");

    const auto logits = take(gpu.from_host<float>(matrix(2, 4), std::array{1.f, inf, -inf, -inf, nan, 0.f, -inf, 7.f}));
    const auto dy = take(gpu.zeros<float>(logits.layout().shape()));
    const Softmax<float> softmax;
    const auto p = read<8>(gpu, take(softmax.forward(gpu, logits)));
    const auto grad = read<8>(gpu, take(softmax.backward(gpu, logits, dy)));
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (i % 4 != 3) {
            check(std::isnan(p[i]) && std::isnan(grad[i]), "invalid Softmax column propagates NaN");
        }
    }
    check(p[3] == 0 && p[7] == 1 && grad[3] == 0 && grad[7] == 0, "Softmax isolates valid columns");

    // 第一列的最大概率会舍入为 1，第二列的两个上游梯度直接相减会溢出。
    const auto scores = take(gpu.from_host<float>(matrix(2, 2), std::array{-20.f, 0.f, 0.f, -std::log(3.f)}));
    const auto upstream = take(gpu.from_host<float>(matrix(2, 2), std::array{0.f, max, 1.f, -max}));
    const auto g = read<4>(gpu, take(softmax.backward(gpu, scores, upstream)));
    const float small = std::exp(-20.f);
    check_close(g[0] / small, -1.f, "Softmax small probability gradient");
    check_close(g[2] / small, 1.f, "Softmax dominant probability gradient");
    check_close(g[1] / max, 0.375f, "Softmax extreme positive gradient");
    check_close(g[3] / max, -0.375f, "Softmax extreme negative gradient");

    // exp(-110) 在 float 中为零，但乘以上游梯度后的结果可以表示。
    const auto tail = take(gpu.from_host<float>(matrix(2, 1), std::array{0.f, -110.f}));
    const auto large_dy = take(gpu.from_host<float>(matrix(2, 1), std::array{0.f, max}));
    const auto tail_dx = read<2>(gpu, take(softmax.backward(gpu, tail, large_dy)));
    const auto magnitude = static_cast<float>(std::exp(-110.0) * max);
    check_close(tail_dx[0] / magnitude, -1.f, "preserve peak gradient after probability underflow");
    check_close(tail_dx[1] / magnitude, 1.f, "preserve tail gradient after probability underflow");

    const MSELoss<float> mse;
    const auto large = take(gpu.from_host<float>(shape, std::array{2e19f, 0.f, 0.f, 0.f}));
    const auto zeros = take(gpu.zeros<float>(shape));
    check_close(take(mse.forward(gpu, large, zeros)), 1e38f, "finite mean despite an overflowing square");
    const auto a = take(gpu.from_host<float>(shape, std::array{max, -max, 1.f, 2.f}));
    const auto b = take(gpu.from_host<float>(shape, std::array{-max, max, 2.f, 1.f}));
    check(read<4>(gpu, take(mse.backward(gpu, a, b))) == std::array{max, -max, -0.5f, 0.5f},
          "finite gradient despite overflowing differences");
}

void test_reduction(const GpuEngine& gpu) {
    const MSELoss<float> mse;
    const auto unit = matrix(1, 1);
    const auto one = take(gpu.from_host<float>(unit, std::array{1.f}));
    const auto zero = take(gpu.zeros<float>(unit));
    check(take(mse.forward(gpu, one, zero)) == 1.f, "single-element reduction");

    // 刻意跨过两轮 256 个线程的归约，最后一个元素单独贡献一项。
    std::array<float, 513> data{};
    data.fill(1.f);
    data.back() = 2.f;
    const auto input = take(gpu.from_host<float>(matrix(27, 19), data));
    const auto zeros = take(gpu.broadcast_view(zero, input.layout().shape()));
    check(take(gpu.squared_distance(input, zeros)) == 516.f, "reduction includes the final partial iteration");
    check_close(take(mse.forward(gpu, input, zeros)), 516.f / 513.f, "normalize the complete reduction");
}

void test_errors(const CpuEngine& cpu, const GpuEngine& gpu) {
    const auto empty = take(gpu.zeros<float>(matrix(2, 0)));
    const auto no_rows = take(gpu.transpose_view(empty));
    const auto scalar = take(gpu.zeros<float>(Shape{}));
    const auto foreign = take(cpu.zeros<float>(empty.layout().shape()));
    const auto rejects = [](const auto& result, EngineErrorCode code) { return !result && result.error().code == code; };
    const Softmax<float> softmax;
    const MSELoss<float> mse;
    const auto p = take(softmax.forward(gpu, empty));
    const auto dx = take(softmax.backward(gpu, empty, empty));
    check(p.layout().shape() == empty.layout().shape() && dx.layout().shape() == empty.layout().shape(), "empty batch");
    check(rejects(softmax.forward(gpu, no_rows), EngineErrorCode::empty_reduction)
          && rejects(softmax.backward(gpu, no_rows, no_rows), EngineErrorCode::empty_reduction), "empty class axis");
    check(take(gpu.squared_distance(empty, empty)) == 0.f
          && rejects(gpu.squared_distance(empty, empty, 0), EngineErrorCode::empty_reduction), "empty sum and zero divisor");
    check(rejects(mse.forward(gpu, empty, empty), EngineErrorCode::empty_reduction)
          && rejects(mse.backward(gpu, empty, empty), EngineErrorCode::empty_reduction), "empty MSE");
    check(rejects(gpu.where_positive(empty, foreign), EngineErrorCode::device_mismatch), "foreign operand");
    check(rejects(gpu.scaled_difference(empty, no_rows, 1.f), EngineErrorCode::shape_mismatch), "mismatched shape");
    check(rejects(softmax.forward(gpu, scalar), EngineErrorCode::layout_error), "rank mismatch");

    const auto unit = take(gpu.zeros<float>(matrix(1, 1)));
    const auto huge = take(gpu.broadcast_view(unit, matrix(65536, 32768)));
    check(rejects(mse.forward(gpu, huge, huge), EngineErrorCode::size_overflow)
          && rejects(softmax.forward(gpu, huge), EngineErrorCode::size_overflow), "reject oversized logical index ranges");
}

template<typename Engine>
auto xor_step(const Engine& engine) {
    std::mt19937_64 rng{5489};
    const auto model = take(Sequential<float>::create(
        engine, rng, LinearSpec{2, 4}, ReLU<float>{}, LinearSpec{4, 2}, Softmax<float>{}));
    auto params = take(model.make_parameters(engine));
    const auto input = take(engine.template from_host<float>(matrix(2, 4), std::array{0.f, 0.f, 1.f, 1.f, 0.f, 1.f, 0.f, 1.f}));
    const auto labels = take(engine.template from_host<float>(matrix(2, 4), std::array{1.f, 0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f}));
    const auto pass = take(model.forward_train(engine, input));
    const MSELoss<float> mse;
    const auto before = take(mse.forward(engine, pass.output, labels));
    const auto dy = take(mse.backward(engine, pass.output, labels));
    const auto gradients = take(model.backward(engine, pass, dy));
    const auto optimizer = take(SGD<float>::create(0.1f));
    check(gradients.dparams.size() == params.size(), "parameter gradient count");
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(params[i].accumulate_grad(engine, gradients.dparams[i]) && optimizer.step(engine, params[i]), "SGD update");
    }
    const auto updated = take(model.forward(engine, input));
    const auto after = take(mse.forward(engine, updated, labels));
    check(after < before, "one full-batch XOR step lowers MSE");
    return std::pair{before, after};
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create the Metal engine");
    const auto cpu = take(CpuEngine::create());
    test_views(cpu, *gpu);
    test_numerics(*gpu);
    test_reduction(*gpu);
    test_errors(cpu, *gpu);
    const auto [expected_before, expected_after] = xor_step(cpu);
    const auto [before, after] = xor_step(*gpu);
    check_close(before, expected_before, "initial XOR loss");
    check_close(after, expected_after, "updated XOR loss");
    std::puts("Metal activation and loss checks passed");
}
