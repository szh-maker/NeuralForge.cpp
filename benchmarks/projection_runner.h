#pragma once

#include "benchmark_runner.h"
#include "sequence_runner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/linear.h>

namespace neuralforge::benchmark {

template<typename Layer>
struct ProjectionInputs {
    Layer layer;
    Tensor<typename Layer::value_type> x, dy;
};

// 权重、偏置和输入先取 float 值，双精度参考和两个后端使用相同样本。
template<typename T, typename Engine>
class ProjectionGenerator {
public:
    explicit ProjectionGenerator(const Engine& engine);

    [[nodiscard]] Linear<T> projection(std::size_t rows, std::size_t cols);

    template<typename Layer>
    [[nodiscard]] ProjectionInputs<Layer> inputs(Layer layer, const SequenceOptions& options);

private:
    [[nodiscard]] Tensor<T> generate(std::initializer_list<std::size_t> dimensions, float scale);

    const Engine& engine_;
    std::mt19937 rng_{5489};
};

struct ProjectionReference {
    CpuEngine reference;
    Tensor<double> output, dx;
    std::array<Tensor<double>, 4> dparams;

    template<typename Layer>
    [[nodiscard]] static ProjectionReference create(const CpuEngine& cpu, const ProjectionInputs<Layer>& inputs);

    template<typename Engine, typename Layer>
    void measure(const Engine& engine, SequenceOptions options, const ProjectionInputs<Layer>& inputs, const std::array<const char*, 4>& names) const;
};

template<typename T, typename Engine>
ProjectionGenerator<T, Engine>::ProjectionGenerator(const Engine& engine) : engine_(engine) {}

template<typename T, typename Engine>
Linear<T> ProjectionGenerator<T, Engine>::projection(std::size_t rows, std::size_t cols) {
    const float scale = 1.f / std::sqrt(static_cast<float>(cols));
    const auto weight = generate({rows, cols}, scale);
    const auto bias = generate({rows, 1}, scale);
    return take(Linear<T>::create(engine_, weight, bias), "Cannot create projection");
}

template<typename T, typename Engine>
template<typename Layer>
ProjectionInputs<Layer> ProjectionGenerator<T, Engine>::inputs(Layer layer, const SequenceOptions& options) {
    const auto dimensions = {options.batch.batches, options.length, layer.embed_dim()};
    const auto tokens = options.batch.batches * options.length;
    // 按 token 数归一化上游梯度，避免参数梯度的量级随序列长度增长。
    return {std::move(layer), generate(dimensions, 1.f), generate(dimensions, 1.f / std::sqrt(static_cast<float>(tokens)))};
}

template<typename T, typename Engine>
Tensor<T> ProjectionGenerator<T, Engine>::generate(std::initializer_list<std::size_t> dimensions, float scale) {
    const auto shape = take(Shape::create(dimensions), "Tensor shape overflow");
    return take(engine_.template generate<T>(shape, [&] {
        return (static_cast<float>(rng_() >> 8) * 0x1p-23f - 1.f) * scale;
    }), "Cannot generate projection benchmark data");
}

template<typename Layer>
ProjectionReference ProjectionReference::create(const CpuEngine& cpu, const ProjectionInputs<Layer>& inputs) {
    const auto& [layer, x, dy] = inputs;
    auto pass = take(layer.forward_train(cpu, x), "Reference forward failed");
    auto gradients = take(layer.backward(cpu, pass, dy), "Reference backward failed");
    return {cpu, std::move(pass.output), std::move(gradients.dx), std::move(gradients.dparams)};
}

template<typename Engine, typename Layer>
void ProjectionReference::measure(const Engine& engine, SequenceOptions options, const ProjectionInputs<Layer>& inputs, const std::array<const char*, 4>& names) const {
    const auto& [layer, x, dy] = inputs;
    std::vector<float> host;
    std::vector<double> expected;
    const auto verify = [&](const char* name, const Tensor<float>& actual, const Tensor<double>& target) {
        check(actual.layout().shape() == target.layout().shape(), "Wrong sequence result shape");
        host.resize(actual.layout().shape().numel());
        expected.resize(host.size());
        check(engine.read(actual, host).has_value() && reference.read(target, expected).has_value(), "Cannot read sequence result");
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
    measure_sequence(engine, options, "forward", forward, [&](const auto& result) {
        return verify("output", result, output);
    });

    // 将训练前向及其缓存准备移出反向计时区间，反向包含 dX 和两次投影的全部参数梯度。
    const auto pass = take(layer.forward_train(engine, x), "Cannot prepare training pass");
    verify("training output", pass.output, output);
    const auto backward = [&] { return layer.backward(engine, pass, dy); };
    measure_sequence(engine, options, "backward", backward, [&](const auto& result) {
        double error = verify("dX", result.dx, dx);
        for (std::size_t i = 0; i < names.size(); ++i) {
            error = std::max(error, verify(names[i], result.dparams[i], dparams[i]));
        }
        return error;
    });
}

} // namespace neuralforge::benchmark
