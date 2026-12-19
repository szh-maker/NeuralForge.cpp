#include <neuralforge/nn/mse_loss.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <utility>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/optim/sgd.h>

namespace {

void check(bool success, const char* operation) {
    if (!success) {
        std::fprintf(stderr, "Failed at %s\n", operation);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, const char* operation) {
    check(result.has_value(), operation);
    return std::move(*result);
}

} // namespace

int main() {
    using namespace neuralforge;
    const auto cpu = take(CpuEngine::create(), "CpuEngine");
    const auto batch = take(Shape::create({1, 5}), "batch shape");
    const auto x = take(cpu.from_host<double>(batch, std::array{-2., -1., 0., 1., 2.}), "input");
    const auto target = take(cpu.from_host<double>(batch, std::array{-3., -1., 1., 3., 5.}), "target");

    const auto layer = take(Linear<double>::create(cpu, 1, 1, Zeros{}, Zeros{}), "Linear");
    auto [w, b] = take(layer.make_parameters(cpu), "parameters");
    const auto optimizer = take(SGD<double>::create(0.1), "SGD");
    const MSELoss<double> loss;

    for (int step = 0; step < 50; ++step) {
        check(w.zero_grad(cpu) && b.zero_grad(cpu), "zero_grad");
        const auto pred = take(layer.forward(cpu, x), "Linear forward");
        const auto value = take(loss.forward(cpu, pred, target), "MSE forward");
        const auto dy = take(loss.backward(cpu, pred, target), "MSE backward");
        const auto grad = take(layer.backward(cpu, x, dy), "Linear backward");
        check(w.accumulate_grad(cpu, grad.dw) && b.accumulate_grad(cpu, grad.db), "accumulate_grad");
        check(optimizer.step(cpu, w) && optimizer.step(cpu, b), "step");
        if (step == 0) {
            std::array<double, 1> dw{}, db{};
            check(cpu.read(w.grad(), dw) && cpu.read(b.grad(), db), "read first gradients");
            check(value == 9. && std::abs(dw[0] + 8.) < 1e-12 && std::abs(db[0] + 2.) < 1e-12,
                  "first loss and gradients");
        }
        if (step % 10 == 0) {
            std::printf("step %2d  loss %.12g\n", step, value);
        }
    }

    const auto final_pred = take(layer.forward(cpu, x), "last prediction");
    const auto final_loss = take(loss.forward(cpu, final_pred, target), "last loss");
    std::array<double, 1> weight{}, bias{};
    check(cpu.read(w.value(), weight) && cpu.read(b.value(), bias), "read parameters");
    std::printf("step 50  loss %.12g\nW %.12f  b %.12f\n", final_loss, weight[0], bias[0]);
    check(final_loss < 1e-9 && std::abs(weight[0] - 2.) < 1e-9 && std::abs(bias[0] - 1.) < 2e-5,
          "linear regression convergence");
}
