#include <neuralforge/nn/mse_loss.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <random>
#include <string_view>
#include <utility>

#include <neuralforge/core/shape.h>
#include <neuralforge/data/shuffle.h>
#include <neuralforge/data/split.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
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

int main(int argc, char** argv) {
    using namespace neuralforge;
    const bool split = argc == 2 && std::string_view{argv[1]} == "--split";
    check(argc == 1 || split, "usage: mse_regression [--split]");
    const auto cpu = take(CpuEngine::create(), "CpuEngine");
    const auto batch = take(Shape::create({1, 5}), "batch shape");
    const auto x = take(cpu.from_host<double>(batch, std::array{-2., -1., 0., 1., 2.}), "input");
    const auto target = take(cpu.from_host<double>(batch, std::array{-3., -1., 1., 3., 5.}), "target");

    const auto layer = take(Linear<double>::create(cpu, 1, 1, Zeros{}, Zeros{}), "Linear");
    auto [w, b] = take(layer.make_parameters(cpu), "parameters");
    const auto optimizer = take(SGD<double>::create(0.1), "SGD");
    const MSELoss<double> loss;

    std::size_t step = 0;
    auto train_batch = [&](const Tensor<double>& xb, const Tensor<double>& yb) -> EngineResult<void> {
        check(w.zero_grad(cpu) && b.zero_grad(cpu), "zero_grad");
        const auto pred = take(layer.forward(cpu, xb), "Linear forward");
        const auto dy = take(loss.backward(cpu, pred, yb), "MSE backward");
        const auto grad = take(layer.backward(cpu, xb, dy), "Linear backward");
        check(w.accumulate_grad(cpu, grad.dw) && b.accumulate_grad(cpu, grad.db), "accumulate_grad");
        if (!split && step % 10 == 0) {
            const auto value = take(loss.forward(cpu, pred, yb), "MSE forward");
            if (step == 0) {
                std::array<double, 1> dw{}, db{};
                check(cpu.read(w.grad(), dw) && cpu.read(b.grad(), db), "read first gradients");
                check(value == 9. && std::abs(dw[0] + 8.) < 1e-12 && std::abs(db[0] + 2.) < 1e-12,
                      "first loss and gradients");
            }
            std::printf("step %2zu  loss %.12g\n", step, value);
        }
        if (auto status = optimizer.step(cpu, w); !status) {
            return status;
        }
        if (auto status = optimizer.step(cpu, b); !status) {
            return status;
        }
        ++step;
        return {};
    };

    if (split) {
        // 划分只做一次。每轮只打乱训练集，全部更新完成后再评估保留的样本。
        const auto data = take(TensorDataset<double>::create(cpu, x, target), "dataset");
        std::mt19937_64 split_rng{42};
        std::mt19937_64 shuffle_rng{17};
        const auto [train_set, test_set] = take(train_test_split(cpu, data, 1, split_rng), "train/test split");
        for (int epoch = 0; epoch < 100; ++epoch) {
            check(for_each_shuffled_batch(cpu, train_set, 2, shuffle_rng, train_batch).has_value(), "train epoch");
        }
        auto evaluate = [&](const TensorDataset<double>& set) {
            const auto pred = take(layer.forward(cpu, set.inputs()), "evaluation");
            return take(loss.forward(cpu, pred, set.targets()), "MSE");
        };
        const auto train_loss = evaluate(train_set);
        const auto test_loss = evaluate(test_set);
        std::printf("train %zu  test %zu  updates %zu\n", train_set.size(), test_set.size(), step);
        std::printf("train MSE %.12g  test MSE %.12g\n", train_loss, test_loss);
        check(step == 200 && train_loss < 1e-9 && test_loss < 1e-9, "held-out regression");
        return 0;
    }

    for (int i = 0; i < 50; ++i) {
        check(train_batch(x, target).has_value(), "full batch");
    }

    const auto final_pred = take(layer.forward(cpu, x), "last prediction");
    const auto final_loss = take(loss.forward(cpu, final_pred, target), "last loss");
    std::array<double, 1> weight{}, bias{};
    check(cpu.read(w.value(), weight) && cpu.read(b.value(), bias), "read parameters");
    std::printf("step 50  loss %.12g\nW %.12f  b %.12f\n", final_loss, weight[0], bias[0]);
    check(final_loss < 1e-9 && std::abs(weight[0] - 2.) < 1e-9 && std::abs(bias[0] - 1.) < 2e-5,
          "linear regression convergence");
}
