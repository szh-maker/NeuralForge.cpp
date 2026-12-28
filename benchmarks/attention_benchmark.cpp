#include "attention_runner.h"
#include "benchmark_runner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/scaled_dot_product_attention.h>

namespace {

using namespace neuralforge;
using benchmark::AttentionOptions;
using benchmark::check;
using benchmark::take;
using Attention = ScaledDotProductAttention<float>;

struct Data {
    Shape shape;
    std::vector<float> q, k, v, dy;
    std::vector<double> output, dq, dk, dv;

    template<typename Engine>
    std::array<Tensor<float>, 3> inputs(const Engine& engine, const AttentionOptions& options) const;

    template<typename Engine>
    void run(const Engine& engine, AttentionOptions options) const;
};

// 直接遍历每个查询的可见键。双精度参考仅复用两行工作区，不调用被测引擎。
Data make_data(const AttentionOptions& options, const Shape& scores) {
    const auto length = options.length;
    const auto width = options.head_dim;
    const auto shape = benchmark::attention_shape(options, width);
    const auto count = shape.numel();
    const auto operations = options.samples.operations;
    check(operations <= std::vector<Attention::Gradients>{}.max_size() &&
          count <= std::numeric_limits<std::size_t>::max() / sizeof(float) / 3 / operations,
          "Gradient group byte count overflow");
    if (options.layout == "packed" || options.layout == "all") {
        check(count <= std::vector<float>{}.max_size() / 3, "Packed QKV size overflow");
        check(options.backend == "cpu" || count <= std::numeric_limits<std::int32_t>::max() / 3, "Packed Metal index range exceeded");
    }
    Data data{shape, std::vector<float>(count), std::vector<float>(count), std::vector<float>(count), std::vector<float>(count),
              std::vector<double>(count), std::vector<double>(count), std::vector<double>(count), std::vector<double>(count)};
    std::mt19937 rng{5489};
    const auto sample = [&] { return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.f; };
    for (std::size_t i = 0; i < count; ++i) {
        data.q[i] = sample();
        data.k[i] = sample();
        data.v[i] = sample();
        data.dy[i] = sample();
    }

    const double scale = 1. / std::sqrt(static_cast<double>(width));
    std::vector<double> weights(length), dp(length);
    for (std::size_t row = 0; row < scores.numel() / length; ++row) {
        const auto query = row * width;
        const auto first = row / length * length * width;
        const auto visible = row % length + 1;
        double peak = -std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < visible; ++j) {
            const auto key = first + j * width;
            double score = 0, gradient = 0;
            for (std::size_t d = 0; d < width; ++d) {
                score += static_cast<double>(data.q[query + d]) * data.k[key + d];
                gradient += static_cast<double>(data.dy[query + d]) * data.v[key + d];
            }
            weights[j] = score * scale;
            dp[j] = gradient;
            peak = std::max(peak, weights[j]);
        }
        double sum = 0, dot = 0;
        for (std::size_t j = 0; j < visible; ++j) {
            weights[j] = std::exp(weights[j] - peak);
            sum += weights[j];
            dot += weights[j] * dp[j];
        }
        // dS = scale * P * (dP - sum(P * dP))，按原始键顺序累加 dK 和 dV。
        for (std::size_t j = 0; j < visible; ++j) {
            const auto key = first + j * width;
            const double p = weights[j] / sum;
            const double ds = scale * p * (dp[j] - dot / sum);
            for (std::size_t d = 0; d < width; ++d) {
                data.output[query + d] += p * data.v[key + d];
                data.dq[query + d] += ds * data.k[key + d];
                data.dk[key + d] += ds * data.q[query + d];
                data.dv[key + d] += p * data.dy[query + d];
            }
        }
    }
    return data;
}

template<typename Engine>
std::array<Tensor<float>, 3> Data::inputs(const Engine& engine, const AttentionOptions& options) const {
    if (options.layout != "packed") {
        return {take(engine.template from_host<float>(shape, q), "Cannot upload queries"),
                take(engine.template from_host<float>(shape, k), "Cannot upload keys"),
                take(engine.template from_host<float>(shape, v), "Cannot upload values")};
    }

    // 将同一份逻辑输入排成 [B,T,H,3D]，每个头的 Q/K/V 共享存储，计时前仅上传一次。
    const auto batches = options.batch.batches;
    const auto heads = options.batch.heads;
    const auto length = options.length;
    const auto width = options.head_dim;
    const auto packed_shape = take(Shape::create({batches, length, heads, 3 * width}), "Packed QKV shape overflow");
    std::vector<float> packed(packed_shape.numel());
    for (std::size_t b = 0; b < batches; ++b) {
        for (std::size_t t = 0; t < length; ++t) {
            for (std::size_t h = 0; h < heads; ++h) {
                const auto src = ((b * heads + h) * length + t) * width;
                auto* dst = packed.data() + ((b * length + t) * heads + h) * 3 * width;
                std::copy_n(q.data() + src, width, dst);
                std::copy_n(k.data() + src, width, dst + width);
                std::copy_n(v.data() + src, width, dst + 2 * width);
            }
        }
    }
    const auto storage = take(engine.template from_host<float>(packed_shape, packed), "Cannot upload packed QKV");
    const auto view = take(engine.permute_view(storage, {0, 2, 1, 3}), "Cannot permute packed QKV");
    const auto part = [&](std::size_t offset) { return take(engine.slice_view(view, 3, offset, width), "Cannot slice packed QKV"); };
    return {part(0), part(width), part(2 * width)};
}

template<typename Engine>
void Data::run(const Engine& engine, AttentionOptions options) const {
    const auto [queries, keys, values] = inputs(engine, options);
    const auto upstream = take(engine.template from_host<float>(shape, dy), "Cannot upload upstream gradients");
    std::vector<float> host(shape.numel());
    const auto inner = static_cast<double>(std::max(options.length, options.head_dim));
    const double absolute = std::max(1e-5, std::numeric_limits<float>::epsilon() * std::sqrt(inner));
    const auto verify = [&](const char* name, const Tensor<float>& result, std::span<const double> expected) {
        check(result.layout().shape() == shape, "Wrong attention result shape");
        check(engine.read(result, host).has_value(), "Cannot read attention result");
        double maximum = 0;
        for (std::size_t i = 0; i < host.size(); ++i) {
            const double error = std::abs(host[i] - expected[i]);
            if (!std::isfinite(error) || error > absolute + 1e-5 * std::abs(expected[i])) {
                std::fprintf(stderr, "%s mismatch at offset %zu: got %.9g, expected %.9g\n", name, i, host[i], expected[i]);
                std::exit(EXIT_FAILURE);
            }
            maximum = std::max(maximum, error);
        }
        return maximum;
    };

    const Attention attention;
    // 单次注意力也包含多个内核，统一在样本结束时同步。
    options.samples.force_group = true;
    const auto forward = [&] { return attention.forward(engine, queries, keys, values); };
    benchmark::measure_attention(engine, options, "forward", forward, [&](const auto& result) {
        return verify("output", result, output);
    });

    // 反向复用同一次训练前向的缓存，计时区间包含所有三个输入梯度。
    const auto pass = take(attention.forward_train(engine, queries, keys, values), "Cannot prepare attention training pass");
    verify("training output", pass.output, output);
    const auto backward = [&] { return attention.backward(engine, pass, upstream); };
    benchmark::measure_attention(engine, options, "backward", backward, [&](const auto& gradients) {
        return std::max({verify("dQ", gradients.dq, dq), verify("dK", gradients.dk, dk), verify("dV", gradients.dv, dv)});
    });
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_attention(argc, argv, "attention", make_data);
}
