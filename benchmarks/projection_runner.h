#pragma once

#include "benchmark_runner.h"
#include "sequence_runner.h"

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

namespace neuralforge::benchmark {

// 在分配双精度参考数据之前检查中间张量，并返回每次反向的参数梯度元素数。
[[nodiscard]] inline std::size_t attention_parameters(const SequenceOptions& options, std::size_t input_count) {
    const auto width = options.embed_dim();
    const auto weights = take(Shape::create({width, width}), "Projection weight shape overflow").numel();
    const auto largest = std::max(input_count, weights);
    check(largest <= std::vector<double>{}.max_size() / 3, "QKV projection size overflow");
    check(options.backend == "cpu" || largest <= std::numeric_limits<std::int32_t>::max() / 3, "QKV Metal index range exceeded");
    return 4 * (weights + width);
}

[[nodiscard]] inline std::size_t feed_forward_parameters(const SequenceOptions& options, std::size_t input_count) {
    const auto width = options.embed_dim();
    const auto tokens = input_count / width;
    const auto hidden = take(Shape::create({tokens, options.hidden_dim}), "Hidden shape overflow").numel();
    const auto weights = take(Shape::create({width, options.hidden_dim}), "Projection weight shape overflow").numel();
    const auto largest = std::max(hidden, weights);
    check(largest <= std::vector<double>{}.max_size(), "Feed-forward tensor size overflow");
    check(options.backend == "cpu" || largest <= std::numeric_limits<std::int32_t>::max(), "Feed-forward Metal index range exceeded");
    return 2 * weights + width + options.hidden_dim;
}

template<typename Gradients>
void check_gradient_group(const SequenceOptions& options, std::initializer_list<std::size_t> counts) {
    const auto operations = options.samples.operations;
    check(operations <= std::vector<Gradients>{}.max_size(), "Too many gradients per sample");
    auto remaining = std::numeric_limits<std::size_t>::max() / sizeof(float) / operations;
    for (const auto count : counts) {
        check(count <= remaining, "Gradient group byte count overflow");
        remaining -= count;
    }
}

// 使用与单精度后端完全相同的初始参数，保留双精度计算。临时梯度在参考前向前释放。
template<typename Model>
void round_reference_parameters(const CpuEngine& engine, const Model& model) {
    const auto parameters = take(model.make_parameters(engine), "Cannot bind reference parameters");
    std::vector<double> host;
    for (const auto& parameter : parameters) {
        auto value = parameter.value();
        host.resize(value.layout().shape().numel());
        check(engine.read(value, host).has_value(), "Cannot read reference parameter");
        for (auto& element : host) {
            element = static_cast<float>(element);
        }
        check(engine.write(value, host).has_value(), "Cannot write reference parameter");
    }
}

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
    [[nodiscard]] float sample();
    [[nodiscard]] Tensor<T> generate(std::initializer_list<std::size_t> dimensions, float scale);
    [[nodiscard]] Tensor<T> standardized_input(std::initializer_list<std::size_t> dimensions);

    const Engine& engine_;
    std::mt19937 rng_{5489};
};

template<std::size_t ParameterCount>
struct ProjectionReference {
    using Names = std::array<const char*, ParameterCount>;

    CpuEngine reference;
    Tensor<double> output, dx;
    std::array<Tensor<double>, ParameterCount> dparams;

    template<typename Layer>
    [[nodiscard]] static ProjectionReference create(const CpuEngine& cpu, const ProjectionInputs<Layer>& inputs);

    template<typename Engine, typename Layer>
    void measure(const Engine& engine, SequenceOptions options, const ProjectionInputs<Layer>& inputs, const Names& names) const;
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
    auto x = options.input == "standardized" ? standardized_input(dimensions) : generate(dimensions, 1.f);
    // 按 token 数归一化上游梯度，避免参数梯度的量级随序列长度增长。
    return {std::move(layer), std::move(x), generate(dimensions, 1.f / std::sqrt(static_cast<float>(tokens)))};
}

template<typename T, typename Engine>
float ProjectionGenerator<T, Engine>::sample() {
    return static_cast<float>(rng_() >> 8) * 0x1p-23f - 1.f;
}

template<typename T, typename Engine>
Tensor<T> ProjectionGenerator<T, Engine>::generate(std::initializer_list<std::size_t> dimensions, float scale) {
    const auto shape = take(Shape::create(dimensions), "Tensor shape overflow");
    return take(engine_.template generate<T>(shape, [&] { return sample() * scale; }), "Cannot generate projection benchmark data");
}

template<typename T, typename Engine>
Tensor<T> ProjectionGenerator<T, Engine>::standardized_input(std::initializer_list<std::size_t> dimensions) {
    const auto shape = take(Shape::create(dimensions), "Tensor shape overflow");
    // 特征数很少时，随机行容易接近常数，导致 LayerNorm 放大舍入误差。按 token 标准化后再舍入到 float。
    const auto width = shape.dimensions().back();
    std::vector<double> row(width);
    std::size_t column = width;
    return take(engine_.template generate<T>(shape, [&] {
        if (column == width) {
            double mean = 0;
            for (auto& x : row) {
                x = sample();
                mean += x;
            }
            mean /= static_cast<double>(width);
            double sum = 0;
            for (const auto x : row) {
                sum += (x - mean) * (x - mean);
            }
            if (sum > 0) {
                const auto scale = std::sqrt(static_cast<double>(width) / sum);
                for (auto& x : row) {
                    x = (x - mean) * scale;
                }
            }
            column = 0;
        }
        return static_cast<float>(row[column++]);
    }), "Cannot generate projection benchmark data");
}

template<std::size_t ParameterCount>
template<typename Layer>
auto ProjectionReference<ParameterCount>::create(const CpuEngine& cpu, const ProjectionInputs<Layer>& inputs) -> ProjectionReference {
    const auto& [layer, x, dy] = inputs;
    auto pass = take(layer.forward_train(cpu, x), "Reference forward failed");
    auto gradients = take(layer.backward(cpu, pass, dy), "Reference backward failed");
    return {cpu, std::move(pass.output), std::move(gradients.dx), std::move(gradients.dparams)};
}

// 在一次后端测量内复用读回缓冲区。两个引擎在校验期间均须存活。
template<typename Engine>
auto projection_verifier(const Engine& engine, const CpuEngine& reference) {
    return [&engine, &reference, host = std::vector<float>{}, expected = std::vector<double>{}]
           (const char* name, const Tensor<float>& actual, const Tensor<double>& target) mutable {
        check(actual.layout().shape() == target.layout().shape(), "Wrong sequence result shape");
        host.resize(actual.layout().shape().numel());
        expected.resize(host.size());
        check(engine.read(actual, host).has_value() && reference.read(target, expected).has_value(), "Cannot read sequence result");
        double maximum = 0;
        for (std::size_t i = 0; i < host.size(); ++i) {
            const double error = std::abs(host[i] - expected[i]);
            const double tolerance = 1e-5 + 1e-5 * std::abs(expected[i]);
            if (!std::isfinite(error) || error > tolerance) {
                std::fprintf(stderr, "%s mismatch at offset %zu: got %.9g, expected %.9g, abs_error=%.9g, tolerance=%.9g\n",
                             name, i, host[i], expected[i], error, tolerance);
                std::exit(EXIT_FAILURE);
            }
            maximum = std::max(maximum, error);
        }
        return maximum;
    };
}

template<std::size_t ParameterCount>
template<typename Engine, typename Layer>
void ProjectionReference<ParameterCount>::measure(const Engine& engine, SequenceOptions options, const ProjectionInputs<Layer>& inputs, const Names& names) const {
    const auto& [layer, x, dy] = inputs;
    auto verify = projection_verifier(engine, reference);
    options.samples.force_group = true;
    const auto forward = [&] { return layer.forward(engine, x); };
    measure_sequence(engine, options, "forward", forward, [&](const auto& result) {
        return verify("output", result, output);
    });

    // 将训练前向及其缓存准备移出反向计时区间，反向包含 dX 和全部参数梯度。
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
