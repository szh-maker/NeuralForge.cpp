#include "attention_runner.h"
#include "benchmark_runner.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <vector>

#include <neuralforge/core/shape.h>

namespace {

using namespace neuralforge;
using benchmark::AttentionOptions;
using benchmark::check;
using benchmark::take;

struct Data {
    Shape shape;
    float scale;
    std::vector<float> logits, dy;
    std::vector<double> probabilities, dx;

    template<typename Engine>
    void run(const Engine& engine, const AttentionOptions& options) const;
};

// 独立参考按行计算，仅读取含对角线的前缀，上三角保留零值。
Data make_data(const AttentionOptions& options, const Shape& shape) {
    const auto count = shape.numel();
    const auto length = options.length;
    const float scale = 1.f / std::sqrt(static_cast<float>(options.head_dim));
    Data data{shape, scale, std::vector<float>(count), std::vector<float>(count), std::vector<double>(count), std::vector<double>(count)};
    std::mt19937 rng{5489};
    const auto sample = [&] { return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.f; };
    for (std::size_t i = 0; i < count; ++i) {
        data.logits[i] = 3.f * sample() / scale;
        data.dy[i] = sample();
    }
    for (std::size_t row = 0; row < count / length; ++row) {
        const auto start = row * length;
        const auto end = start + row % length + 1;
        double peak = data.logits[start];
        for (auto i = start + 1; i < end; ++i) {
            peak = std::max(peak, static_cast<double>(data.logits[i]));
        }
        double sum = 0;
        for (auto i = start; i < end; ++i) {
            data.probabilities[i] = std::exp((data.logits[i] - peak) * scale);
            sum += data.probabilities[i];
        }
        double dot = 0;
        for (auto i = start; i < end; ++i) {
            data.probabilities[i] /= sum;
            dot += data.probabilities[i] * data.dy[i];
        }
        for (auto i = start; i < end; ++i) {
            data.dx[i] = scale * data.probabilities[i] * (data.dy[i] - dot);
        }
    }
    return data;
}

double verify(std::span<const float> actual, std::span<const double> expected, std::size_t length, double scale) {
    double maximum = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(actual[i] - expected[i]);
        const bool masked = i % length > (i / length) % length;
        const double tolerance = masked ? 0 : 1e-6 * scale + 1e-5 * std::abs(expected[i]);
        if (!std::isfinite(error) || error > tolerance) {
            std::fprintf(stderr, "Mismatch at offset %zu: got %.9g, expected %.9g\n", i, actual[i], expected[i]);
            std::exit(EXIT_FAILURE);
        }
        maximum = std::max(maximum, error);
    }
    return maximum;
}

template<typename Engine>
void Data::run(const Engine& engine, const AttentionOptions& options) const {
    const auto input = take(engine.template from_host<float>(shape, logits), "Cannot upload logits");
    const auto upstream = take(engine.template from_host<float>(shape, dy), "Cannot upload upstream gradients");
    std::vector<float> host(shape.numel());
    const auto measure = [&](const char* name, const auto& compute, std::span<const double> expected, double factor) {
        benchmark::measure_attention(engine, options, name, compute, [&](const auto& output) {
            check(output.layout().shape() == shape, "Wrong output shape");
            check(engine.read(output, host).has_value(), "Cannot read result");
            return verify(host, expected, options.length, factor);
        });
    };
    const auto forward = [&] { return engine.causal_softmax(input, scale); };
    measure("forward", forward, probabilities, 1.);
    // 反向计时只包含从概率及上游梯度求原始得分梯度的操作。
    const auto saved = take(forward(), "Cannot prepare backward input");
    const auto backward = [&] { return engine.causal_softmax_backward(saved, upstream, scale); };
    measure("backward", backward, dx, scale);
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_attention(argc, argv, "causal_softmax", make_data);
}
