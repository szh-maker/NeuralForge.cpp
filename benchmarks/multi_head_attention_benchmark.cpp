#include "attention_runner.h"
#include "benchmark_runner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/multi_head_attention.h>

namespace {

using namespace neuralforge;
using benchmark::AttentionOptions;
using benchmark::check;
using benchmark::take;

template<typename T>
struct Inputs {
    MultiHeadAttention<T> layer;
    Tensor<T> x, dy;
};

struct Data {
    CpuEngine reference;
    Tensor<double> output;
    MultiHeadAttention<double>::Gradients gradients;

    template<typename Engine>
    void run(const Engine& engine, AttentionOptions options) const;
};

// 固定生成顺序，权重、偏置和输入都先取 float 值，双精度参考使用完全相同的样本。
template<typename T, typename Engine>
Inputs<T> make_inputs(const Engine& engine, const AttentionOptions& options) {
    const auto width = options.batch.heads * options.head_dim;
    const auto tokens = options.batch.batches * options.length;
    std::mt19937 rng{5489};
    const auto generate = [&](std::initializer_list<std::size_t> dimensions, float scale) {
        const auto shape = take(Shape::create(dimensions), "Tensor shape overflow");
        return take(engine.template generate<T>(shape, [&] {
            return (static_cast<float>(rng() >> 8) * 0x1p-23f - 1.f) * scale;
        }), "Cannot generate multi-head attention data");
    };
    const auto projection = [&](std::size_t rows) {
        const float scale = 1.f / std::sqrt(static_cast<float>(width));
        const auto weight = generate({rows, width}, scale);
        const auto bias = generate({rows, 1}, scale);
        return take(Linear<T>::create(engine, weight, bias), "Cannot create projection");
    };
    const auto qkv = projection(3 * width);
    const auto out = projection(width);
    const auto dimensions = {options.batch.batches, options.length, width};
    // 按 token 数归一化上游梯度，避免参数梯度的量级随序列长度增长。
    return {take(MultiHeadAttention<T>::create(engine, qkv, out, options.batch.heads), "Cannot create multi-head attention"),
            generate(dimensions, 1.f), generate(dimensions, 1.f / std::sqrt(static_cast<float>(tokens)))};
}

Data make_data(const AttentionOptions& options, const Shape&) {
    const auto count = benchmark::attention_shape(options, options.head_dim).numel();
    const auto width = options.batch.heads * options.head_dim;
    const auto weights = take(Shape::create({width, width}), "Projection weight shape overflow").numel();
    const auto largest = std::max(count, weights);
    check(largest <= std::vector<double>{}.max_size() / 3, "QKV projection size overflow");
    check(options.backend == "cpu" || largest <= std::numeric_limits<std::int32_t>::max() / 3, "QKV Metal index range exceeded");
    const auto operations = options.samples.operations;
    check(operations <= std::vector<MultiHeadAttention<float>::Gradients>{}.max_size() &&
          count + 4 * (weights + width) <= std::numeric_limits<std::size_t>::max() / sizeof(float) / operations,
          "Gradient group byte count overflow");

    auto cpu = take(CpuEngine::create(), "Cannot initialize reference CPU");
    const auto [layer, x, dy] = make_inputs<double>(cpu, options);
    auto pass = take(layer.forward_train(cpu, x), "Reference forward failed");
    auto gradients = take(layer.backward(cpu, pass, dy), "Reference backward failed");
    return {std::move(cpu), std::move(pass.output), std::move(gradients)};
}

template<typename Engine>
void Data::run(const Engine& engine, AttentionOptions options) const {
    const auto [layer, x, dy] = make_inputs<float>(engine, options);
    std::vector<float> host;
    std::vector<double> expected;
    const auto verify = [&](const char* name, const Tensor<float>& actual, const Tensor<double>& target) {
        check(actual.layout().shape() == target.layout().shape(), "Wrong multi-head attention result shape");
        host.resize(actual.layout().shape().numel());
        expected.resize(host.size());
        check(engine.read(actual, host).has_value() && reference.read(target, expected).has_value(), "Cannot read attention result");
        double maximum = 0;
        for (std::size_t i = 0; i < host.size(); ++i) {
            const double error = std::abs(host[i] - expected[i]);
            if (!std::isfinite(error) || error > 1e-5 + 1e-5 * std::abs(expected[i])) {
                std::fprintf(stderr, "%s mismatch at offset %zu: got %.9g, expected %.9g\n", name, i, host[i], expected[i]);
                std::exit(EXIT_FAILURE);
            }
            maximum = std::max(maximum, error);
        }
        return maximum;
    };

    options.samples.force_group = true;
    const auto forward = [&] { return layer.forward(engine, x); };
    benchmark::measure_attention(engine, options, "forward", forward, [&](const auto& result) {
        return verify("output", result, output);
    });

    // 将训练前向及其缓存准备移出反向计时区间，反向包含 dX 和两次投影的全部参数梯度。
    const auto pass = take(layer.forward_train(engine, x), "Cannot prepare multi-head attention training pass");
    verify("training output", pass.output, output);
    const auto backward = [&] { return layer.backward(engine, pass, dy); };
    benchmark::measure_attention(engine, options, "backward", backward, [&](const auto& result) {
        constexpr std::array names{"qkv.weight", "qkv.bias", "out.weight", "out.bias"};
        double error = verify("dX", result.dx, gradients.dx);
        for (std::size_t i = 0; i < names.size(); ++i) {
            error = std::max(error, verify(names[i], result.dparams[i], gradients.dparams[i]));
        }
        return error;
    });
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_attention(argc, argv, "multi_head_attention", make_data);
}
