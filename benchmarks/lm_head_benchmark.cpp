#include <neuralforge/nn/lm_head.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/tensor.h>

#include "benchmark_runner.h"
#include "projection_runner.h"
#include "sequence_runner.h"

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::check;
using benchmark::take;

struct Data {
    Shape input, table, logits;
    std::vector<float> x, weight, dy;
    std::vector<double> output, dx, dw;

    template<typename Engine>
    void run(const Engine& engine, SequenceOptions options) const;
};

Data make_data(const SequenceOptions& options, const Shape& input) {
    const auto width = options.width;
    const auto vocab = options.vocab_size;
    const auto tokens = input.numel() / width;
    const auto logits = benchmark::sequence_shape(options, vocab);
    const auto table = take(Shape::create({vocab, width}), "LM head weight shape overflow");
    check(table.numel() <= std::vector<double>{}.max_size(), "LM head weight size overflow");
    check(options.backend == "cpu" || table.numel() <= std::numeric_limits<std::int32_t>::max(), "Metal index range exceeded");
    benchmark::check_gradient_group<LMHead<float>::Gradients>(options, {input.numel(), table.numel()});

    std::mt19937 rng{5489};
    const auto generate = [&](const Shape& shape, float scale) {
        std::vector<float> values(shape.numel());
        for (auto& value : values) {
            value = (static_cast<float>(rng() >> 8) * 0x1p-23f - 1.f) * scale;
        }
        return values;
    };
    // dX 沿 V 求和，dW 沿 B*T 求和。按较长的归约轴缩放上游梯度。
    Data data{input, table, logits, generate(input, 1.f), generate(table, 1.f / std::sqrt(static_cast<float>(width))),
              generate(logits, 1.f / std::sqrt(static_cast<float>(std::max(tokens, vocab)))),
              std::vector<double>(logits.numel()), std::vector<double>(input.numel()), std::vector<double>(table.numel())};

    // 独立双精度参考。逐行遍历词表，在一次扫描中累计输出和两项梯度。
    for (std::size_t v = 0; v < vocab; ++v) {
        for (std::size_t t = 0; t < tokens; ++t) {
            const double delta = data.dy[t * vocab + v];
            double dot = 0;
            for (std::size_t c = 0; c < width; ++c) {
                const double x = data.x[t * width + c];
                const double w = data.weight[v * width + c];
                dot += x * w;
                data.dx[t * width + c] += delta * w;
                data.dw[v * width + c] += delta * x;
            }
            data.output[t * vocab + v] = dot;
        }
    }
    return data;
}

template<typename Engine>
void Data::run(const Engine& engine, SequenceOptions options) const {
    const auto features = take(engine.template from_host<float>(input, x), "Cannot upload hidden states");
    const auto weights = take(engine.template from_host<float>(table, weight), "Cannot upload LM head weights");
    const auto layer = take(LMHead<float>::create(engine, weights), "Cannot create LM head");
    const auto upstream = take(engine.template from_host<float>(logits, dy), "Cannot upload upstream gradients");

    std::vector<float> host(std::max({input.numel(), table.numel(), logits.numel()}));
    const auto verify = [&](const char* name, const Tensor<float>& result, const Shape& shape, std::span<const double> expected, std::size_t inner) {
        check(result.layout().shape() == shape, "Wrong LM head result shape");
        check(engine.read(result, std::span{host}.first(shape.numel())).has_value(), "Cannot read LM head result");
        // 与矩阵乘法基准一致，超长点积按实际归约轴长度放宽绝对舍入误差。
        const double absolute = std::max(1e-5, std::numeric_limits<float>::epsilon() * std::sqrt(static_cast<double>(inner)));
        double maximum = 0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const double error = std::abs(host[i] - expected[i]);
            if (!std::isfinite(error) || error > absolute + 1e-5 * std::abs(expected[i])) {
                std::fprintf(stderr, "%s mismatch at offset %zu: got %.9g, expected %.9g\n", name, i, host[i], expected[i]);
                std::exit(EXIT_FAILURE);
            }
            maximum = std::max(maximum, error);
        }
        return maximum;
    };

    options.samples.force_group = true;
    const auto forward = [&] { return layer.forward(engine, features); };
    benchmark::measure_sequence(engine, options, "forward", forward, [&](const auto& y) {
        return verify("output", y, logits, output, options.width);
    });

    auto pass = take(layer.forward_train(engine, features), "Cannot prepare LM head training pass");
    {
        // 反向无需保留 [B,T,V] 的训练输出。
        const auto y = std::move(pass.output);
        verify("training output", y, logits, output, options.width);
    }
    const auto backward = [&] { return layer.backward(engine, pass, upstream); };
    benchmark::measure_sequence(engine, options, "backward", backward, [&](const auto& gradients) {
        const double error = verify("dX", gradients.dx, input, dx, options.vocab_size);
        return std::max(error, verify("dW", gradients.dw, table, dw, input.numel() / options.width));
    });
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "lm_head", make_data);
}
