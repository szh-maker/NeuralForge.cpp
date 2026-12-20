#include <neuralforge/nn/cross_entropy_loss.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <random>
#include <utility>

#include <neuralforge/core/shape.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/metrics/accuracy.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/softmax.h>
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

} // namespace

int main() {
    using namespace neuralforge;

    // 每列一个二维点。三类点分别分布在左下、右下和上方。
    constexpr std::array labels{0, 1, 2, 0, 1, 2, 0, 1, 2};
    constexpr auto n = labels.size();
    constexpr std::array<float, 2 * n> points{
        -2,  2, 0, -3,  3, -1, -1,  1, 1,
        -1, -1, 2, -2, -2,  3, -2, -2, 3
    };
    const auto cpu = take(CpuEngine::create(), "CpuEngine");
    const auto x = take(cpu.from_host<float>(take(Shape::create({2, n}), "input shape"), points), "points");
    const auto y = take(cpu.from_host<int>(take(Shape::create({1, n}), "label shape"), labels), "labels");
    const auto dataset = take(TensorDataset<float, int>::create(cpu, x, y), "dataset");

    // 交叉熵直接接收 [3, batch] 的原始得分，预测时再用 Softmax 得到概率。
    std::mt19937_64 rng{42};
    const auto model = take(Sequential<float>::create(cpu, rng, LinearSpec{2, 3}), "classifier");
    auto params = take(model.make_parameters(cpu), "parameters");
    const auto sgd = take(SGD<float>::create(0.2f), "SGD");
    const CrossEntropyLoss<float> loss;
    const auto initial_logits = take(model.forward(cpu, x), "initial logits");
    const auto initial_loss = take(loss.forward(cpu, initial_logits, y), "initial loss");

    std::size_t seen = 0;
    auto train_batch = [&](const Tensor<float>& xb, const Tensor<int>& yb) -> EngineResult<void> {
        for (auto& p : params) {
            check(p.zero_grad(cpu).has_value(), "zero_grad");
        }
        const auto pass = take(model.forward_train(cpu, xb), "training forward");
        const auto dy = take(loss.backward(cpu, pass.output, yb), "cross entropy backward");
        const auto grad = take(model.backward(cpu, pass, dy), "model backward");
        check(grad.dparams.size() == params.size(), "gradient count");
        for (std::size_t i = 0; i < params.size(); ++i) {
            check(params[i].accumulate_grad(cpu, grad.dparams[i]).has_value(), "accumulate_grad");
        }
        for (auto& p : params) {
            if (auto status = sgd.step(cpu, p); !status) {
                return status;
            }
        }
        seen += yb.layout().shape().numel();
        return {};
    };

    // 每轮先训练 6 个样本，再训练剩余 3 个。交叉熵梯度已按各批的样本数平均。
    constexpr std::size_t epochs = 40;
    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        check(for_each_batch(cpu, dataset, 6, train_batch).has_value(), "train epoch");
    }
    check(seen == epochs * n, "include the last batch");

    const auto logits = take(model.forward(cpu, x), "final logits");
    const auto final_loss = take(loss.forward(cpu, logits, y), "final loss");
    Accuracy<float> accuracy;
    check(accuracy.update(cpu, logits, y).has_value(), "training accuracy");
    std::printf("train cross entropy %.6f -> %.6f\n", initial_loss, final_loss);
    std::printf("train accuracy %.1f%%  correct %zu/%zu\n",
                100 * take(accuracy.compute(), "training accuracy"), accuracy.correct(), accuracy.total());
    check(std::isfinite(initial_loss) && std::isfinite(final_loss) && final_loss < initial_loss &&
          accuracy.correct() == n && accuracy.total() == n, "convergence");

    // 直接从 logits 选出预测类别，另用 Softmax 展示前三个训练样本的概率。
    const auto classes = take(cpu.argmax_columns(logits), "predicted classes");
    const auto probabilities = take(Softmax<float>{}.forward(cpu, logits), "Softmax");
    std::array<std::size_t, n> predicted{};
    std::array<float, 3 * n> values{};
    check(cpu.read(classes, predicted) && cpu.read(probabilities, values), "read predictions");
    for (std::size_t i = 0; i < 3; ++i) {
        std::printf("(%2.0f, %2.0f)  p [%.3f, %.3f, %.3f]  class %zu\n",
                    points[i], points[n + i], values[i], values[n + i], values[2 * n + i], predicted[i]);
    }

    // 这六个点仅用于测试。清空训练集计数，避免混入测试集准确率。
    constexpr std::array test_ids{0, 1, 2, 0, 1, 2};
    constexpr auto m = test_ids.size();
    constexpr std::array<float, 2 * m> test_points{
        -2,  2, 0, -3,  3, 0,
        -2, -2, 3, -1, -1, 4
    };
    const auto test_x_shape = take(Shape::create({2, m}), "test input shape");
    const auto test_y_shape = take(Shape::create({1, m}), "test label shape");
    const auto test_x = take(cpu.from_host<float>(test_x_shape, test_points), "test points");
    const auto test_labels = take(cpu.from_host<int>(test_y_shape, test_ids), "test labels");
    const auto test_logits = take(model.forward(cpu, test_x), "test logits");
    accuracy.reset();
    check(accuracy.update(cpu, test_logits, test_labels).has_value(), "test accuracy");
    std::printf("test accuracy %.1f%%  correct %zu/%zu\n",
                100 * take(accuracy.compute(), "test accuracy"), accuracy.correct(), accuracy.total());
    const auto matrix = take(cpu.confusion_matrix(test_logits, test_labels), "confusion matrix");
    std::array<std::size_t, 9> counts{};
    check(cpu.read(matrix, counts).has_value(), "read confusion matrix");
    std::printf("test confusion matrix (rows true, columns predicted)\n");
    for (std::size_t row = 0; row < 3; ++row) {
        std::printf("%zu %zu %zu\n", counts[3 * row], counts[3 * row + 1], counts[3 * row + 2]);
    }
    check(accuracy.total() == m && accuracy.correct() == m, "held-out classification");
}
