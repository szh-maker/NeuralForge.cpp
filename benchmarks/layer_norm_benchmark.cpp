#include "benchmark_runner.h"
#include "sequence_runner.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include <backend/metal/layer_norm_probe.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/layer_norm.h>

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::check;
using benchmark::take;
using detail::metal::LayerNormKernel;
using detail::metal::LayerNormOperation;
using detail::metal::LayerNormParamsKernel;
using detail::metal::LayerNormProbe;

constexpr float epsilon = 1e-5f;

struct Data {
    Shape tokens, parameters;
    std::vector<float> x, dy, gamma, beta;
    std::vector<double> y, dx, dgamma, dbeta;

    template<typename Engine>
    void run(const Engine& engine, SequenceOptions options) const;
};

// 参考计算直接对均值和总体方差求导，输入取与两个后端相同的单精度值。
void reference(Data& data) {
    const auto width = data.gamma.size();
    const double count = static_cast<double>(width);
    for (std::size_t row = 0; row < data.x.size(); row += width) {
        double mean = 0.;
        for (std::size_t c = 0; c < width; ++c) {
            mean += data.x[row + c];
        }
        mean /= count;
        double sum_squares = 0.;
        for (std::size_t c = 0; c < width; ++c) {
            const double delta = data.x[row + c] - mean;
            sum_squares += delta * delta;
        }
        const double inv = 1. / std::sqrt(sum_squares / count + epsilon);
        double dmean = 0., dinv = 0.;
        for (std::size_t c = 0; c < width; ++c) {
            const auto i = row + c;
            const double delta = data.x[i] - mean;
            const double normalized = delta * inv;
            const double upstream = data.dy[i];
            const double gradient = upstream * data.gamma[c];
            data.y[i] = normalized * data.gamma[c] + data.beta[c];
            data.dgamma[c] += upstream * normalized;
            data.dbeta[c] += upstream;
            data.dx[i] = gradient * inv;
            dmean -= data.dx[i];
            dinv += gradient * delta;
        }
        const double dvar = -0.5 * dinv * inv * inv * inv;
        for (std::size_t c = 0; c < width; ++c) {
            const auto i = row + c;
            data.dx[i] += (dmean + 2. * dvar * (data.x[i] - mean)) / count;
        }
    }
}

Data make_data(const SequenceOptions& options, const Shape& shape) {
    const auto count = shape.numel();
    const auto width = options.width;
    const auto rows = count / width;
    // 训练缓存每行额外保留一个标准差倒数。反向一组结果持有多份 dX、dGamma、dBeta。
    check(options.backend == "cpu" || count + rows <= std::numeric_limits<std::int32_t>::max(), "LayerNorm cache exceeds Metal index range");
    check(options.samples.operations <= std::vector<LayerNorm<float>::Gradients>{}.max_size() &&
          count + 2 * width <= std::numeric_limits<std::size_t>::max() / sizeof(float) / options.samples.operations,
          "LayerNorm gradient group byte count overflow");
    std::mt19937 rng{5489};
    const auto random = [&](std::size_t n, float scale = 1.f) {
        std::vector<float> values(n);
        for (auto& v : values) {
            v = (static_cast<float>(rng() >> 8) * 0x1p-23f - 1.f) * scale;
        }
        return values;
    };
    // 参数梯度沿 token 维求和。缩放上游梯度以保持不同序列长度下的量级相近。
    Data data{shape, take(Shape::create({1, width}), "Invalid parameter shape"),
              random(count), random(count, 1.f / std::sqrt(static_cast<float>(rows))), random(width), random(width),
              std::vector<double>(count), std::vector<double>(count), std::vector<double>(width), std::vector<double>(width)};
    reference(data);
    return data;
}

template<typename Engine, typename Operation, typename Verify>
void measure_layer_norm(
    const Engine& engine, const SequenceOptions& options, LayerNormOperation operation,
    const Operation& compute, const Verify& verify
) {
    const auto backend = engine.device().backend;
    const auto& samples = options.samples;
    const auto* name = operation == LayerNormOperation::forward ? "forward"
                     : operation == LayerNormOperation::backward ? "backward" : "params";
    const auto run = [&](std::optional<LayerNormKernel> requested, std::optional<LayerNormParamsKernel> requested_params) {
        std::vector<double> gpu_samples;
        std::optional<LayerNormProbe> probe;
        if (backend == BackendKind::metal) {
            gpu_samples.resize(samples.iterations);
            probe.emplace(requested, samples.warmup, samples.operations, gpu_samples, operation, requested_params);
        }
        const auto [stats, error] = benchmark::measure_tensor(engine, samples, compute, verify, "LayerNorm operation failed");
        const char* kernel = "-";
        const char* params_kernel = "-";
        std::optional<benchmark::Statistics> gpu;
        if (probe) {
            check(probe->complete(), "Inconsistent Metal LayerNorm kernel or command count");
            const bool row_fallback = requested && probe->selected() != requested;
            const bool params_fallback = requested_params && probe->selected_params() != requested_params;
            check(!row_fallback || options.kernel == "all", "Metal LayerNorm simdgroup kernel is unavailable for this device or shape");
            check(!params_fallback || options.params_kernel == "all", "Metal LayerNorm tiled kernel is unavailable for this device or shape");
            // all 总是先测基础内核。任一维回退意味着该组合已测过。
            if (row_fallback || params_fallback) {
                return;
            }
            if (const auto row = probe->selected()) {
                kernel = *row == LayerNormKernel::simdgroup ? "simdgroup" : "threadgroup";
            }
            if (const auto params = probe->selected_params()) {
                params_kernel = *params == LayerNormParamsKernel::tiled ? "tiled" : "column";
            }
            gpu = benchmark::summarize(gpu_samples, samples.operations);
        }
        benchmark::print_sequence(backend, name, stats, error);
        if (options.backend != "cpu") {
            std::printf(" %11s %13s", kernel, params_kernel);
            if (gpu) {
                std::printf(" %11.6f", gpu->median_ms);
            } else {
                std::printf(" %11s", "-");
            }
        }
        std::putchar('\n');
    };
    if (backend == BackendKind::cpu) {
        run(std::nullopt, std::nullopt);
        return;
    }
    // 只有完整反向同时使用两类内核，前向和独立参数梯度各遍历一维。
    const auto run_row = [&](std::optional<LayerNormKernel> row) {
        if (operation == LayerNormOperation::forward || options.params_kernel == "auto") {
            run(row, std::nullopt);
        } else {
            if (options.params_kernel == "column" || options.params_kernel == "all") {
                run(row, LayerNormParamsKernel::column);
            }
            if (options.params_kernel == "tiled" || options.params_kernel == "all") {
                run(row, LayerNormParamsKernel::tiled);
            }
        }
    };
    if (operation == LayerNormOperation::params || options.kernel == "auto") {
        run_row(std::nullopt);
    } else {
        if (options.kernel == "threadgroup" || options.kernel == "all") {
            run_row(LayerNormKernel::threadgroup);
        }
        if (options.kernel == "simdgroup" || options.kernel == "all") {
            run_row(LayerNormKernel::simdgroup);
        }
    }
}

template<typename Engine>
void Data::run(const Engine& engine, SequenceOptions options) const {
    const auto upload = [&](const Shape& shape, std::span<const float> values) {
        return take(engine.template from_host<float>(shape, values), "Cannot upload LayerNorm data");
    };
    const auto input = upload(tokens, x);
    const auto upstream = upload(tokens, dy);
    const auto layer = take(LayerNorm<float>::create(engine, upload(parameters, gamma), upload(parameters, beta), epsilon),
                            "Cannot create LayerNorm");
    std::vector<float> host(tokens.numel());
    const auto verify = [&](const char* name, const Tensor<float>& actual, const Shape& shape, std::span<const double> expected) {
        check(actual.layout().shape() == shape, "Wrong LayerNorm result shape");
        check(engine.read(actual, std::span{host}.first(expected.size())).has_value(), "Cannot read LayerNorm result");
        double maximum = 0.;
        for (std::size_t i = 0; i < expected.size(); ++i) {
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
    const auto forward = [&] { return layer.forward(engine, input); };
    measure_layer_norm(engine, options, LayerNormOperation::forward, forward, [&](const auto& result) {
        return verify("output", result, tokens, y);
    });

    // 所有反向组合和独立参数梯度复用同一份训练缓存，准备及读回不计时。
    const auto pass = take(engine.layer_norm_train(input, layer.gamma(), layer.beta(), epsilon), "Cannot prepare LayerNorm backward pass");
    verify("training output", pass.output, tokens, y);
    const auto verify_params = [&](const auto& gradients) {
        return std::max(verify("dgamma", gradients[0], parameters, dgamma), verify("dbeta", gradients[1], parameters, dbeta));
    };
    const auto backward = [&] { return engine.layer_norm_backward(pass.cache, layer.gamma(), upstream); };
    measure_layer_norm(engine, options, LayerNormOperation::backward, backward, [&](const auto& result) {
        return std::max(verify("dx", result.dx, tokens, dx), verify_params(result.dparams));
    });
    if (options.params_kernel == "all") {
        const auto params = [&] { return engine.layer_norm_parameter_gradients(pass.cache, upstream); };
        measure_layer_norm(engine, options, LayerNormOperation::params, params, verify_params);
    }
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "layer_norm", make_data);
}
