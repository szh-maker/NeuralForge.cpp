#include <neuralforge/model/sequential.h>

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <random>
#include <string_view>
#include <system_error>
#include <utility>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/mse_loss.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/optim/sgd.h>

namespace {

void check(bool ok, const char* operation) {
    if (!ok) {
        std::fprintf(stderr, "Failed at %s\n", operation);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, const char* operation) {
    check(result.has_value(), operation);
    return std::move(*result);
}

neuralforge::Shape matrix(std::size_t rows, std::size_t cols) {
    return take(neuralforge::Shape::create({rows, cols}), "matrix shape");
}

} // namespace

int main(int argc, char** argv) {
    using namespace neuralforge;
    constexpr auto reference_seed = std::mt19937_64::default_seed;
    auto seed = reference_seed;
    check(argc <= 2, "usage: xor_training [seed]");
    if (argc == 2) {
        const std::string_view arg(argv[1]);
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, seed);
        check(parsed.ec == std::errc{} && parsed.ptr == end, "seed must be an unsigned integer");
    }
    std::printf("seed %llu\n", static_cast<unsigned long long>(seed));
    const auto cpu = take(CpuEngine::create(), "CpuEngine");

    // 每列一个样本，依次为 (0,0)、(0,1)、(1,0)、(1,1)。
    constexpr std::array inputs{0., 0., 1., 1.,
                                0., 1., 0., 1.};
    constexpr std::array labels{0., 1., 1., 0.};
    const auto x = take(cpu.from_host<double>(matrix(2, 4), inputs), "input");
    const auto target = take(cpu.from_host<double>(matrix(1, 4), labels), "target");

    // 独立的随机流让示例不受其他层初始化顺序的影响。
    std::mt19937_64 rng{seed};
    const auto model = take(Sequential<double>::create(
        cpu, rng, LinearSpec{2, 4}, ReLU<double>{}, LinearSpec{4, 1}), "Sequential");
    auto params = take(model.make_parameters(cpu), "parameters");
    const MSELoss<double> mse;
    const auto sgd = take(SGD<double>::create(0.25), "SGD");

    constexpr int steps = 200;
    for (int step = 0; step < steps; ++step) {
        for (auto& param : params) {
            check(param.zero_grad(cpu).has_value(), "zero gradients");
        }

        const auto pass = take(model.forward_train(cpu, x), "training forward");
        const auto loss = take(mse.forward(cpu, pass.output, target), "MSE forward");
        const auto dy = take(mse.backward(cpu, pass.output, target), "MSE backward");
        const auto g = take(model.backward(cpu, pass, dy), "model backward");
        check(g.dparams.size() == params.size(), "parameter gradient count");
        for (std::size_t i = 0; i < params.size(); ++i) {
            check(params[i].accumulate_grad(cpu, g.dparams[i]).has_value(), "accumulate gradients");
        }

        // 完整反传后，再原地更新模型共享的参数。
        for (auto& param : params) {
            check(sgd.step(cpu, param).has_value(), "SGD update");
        }
        if (seed == reference_seed && step == 0) {
            std::array<double, 8> dw{}, weight{};
            const auto& w1 = params.front();
            check(cpu.read(w1.grad(), dw) && cpu.read(w1.value(), weight), "read first update");
            check(std::abs(loss - 0.729250805824016) < 1e-12, "initial MSE");
            check(std::abs(dw[0] + 0.00306292395259913) < 1e-12, "first weight gradient");
            check(std::abs(weight[0] + 0.004540612407181) < 1e-12, "first SGD update");
        }
        if (step % 50 == 0) {
            std::printf("step %3d  MSE %.12g\n", step, loss);
        }
    }

    // 最后一次更新后重新推理，评估最终参数。
    const auto pred = take(model.forward(cpu, x), "inference");
    const auto final_loss = take(mse.forward(cpu, pred, target), "final MSE");
    std::printf("step %3d  MSE %.12g\n", steps, final_loss);
    std::array<double, 4> output{};
    check(cpu.read(pred, output).has_value(), "read predictions");
    std::size_t correct = 0;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        std::printf("%.0f XOR %.0f   %.8f   target %.0f\n",
                    inputs[i], inputs[i + labels.size()], output[i], labels[i]);
        if ((output[i] >= 0.5) == (labels[i] == 1.)) {
            ++correct;
        }
    }
    std::printf("correct %zu/%zu\n", correct, labels.size());
    check(std::isfinite(final_loss), "finite final loss");
    // 其他种子用于观察初始化对收敛的影响，仅对基准种子断言固定步数下的结果。
    if (seed == reference_seed) {
        check(correct == labels.size() && final_loss < 1e-8, "XOR convergence");
    }
}
