#include "benchmark_runner.h"
#include "sequence_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <random>
#include <ratio>
#include <span>
#include <unordered_map>
#include <vector>

#include <backend/metal/embedding_probe.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/embedding.h>

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::check;
using benchmark::take;

struct Data {
    Shape tokens, output, table;
    std::vector<std::size_t> ids;
    std::vector<float> dy;
    std::unordered_map<std::size_t, std::vector<double>> gradients;

    template<typename Engine>
    void run(const Engine& engine, const SequenceOptions& options) const;
};

Data make_data(const SequenceOptions& options, const Shape& shape) {
    const auto width = options.width;
    const auto table = take(Shape::create({options.vocab_size, width}), "Embedding table shape overflow");
    check(table.numel() <= std::vector<float>{}.max_size() &&
          table.numel() <= std::numeric_limits<std::size_t>::max() / sizeof(float) / options.samples.operations,
          "Embedding gradient group byte count overflow");
    check(options.backend == "cpu" || table.numel() <= std::numeric_limits<std::int32_t>::max(), "Metal index range exceeded");
    const auto tokens = take(Shape::create({options.batch.batches, options.length}), "Invalid token shape");
    Data data{tokens, shape, table, std::vector<std::size_t>(tokens.numel()), std::vector<float>(shape.numel()), {}};
    std::mt19937_64 rng{5489};
    std::uniform_int_distribution<std::size_t> pick(0, options.vocab_size - 1);
    const float scale = 1.f / std::sqrt(static_cast<float>(tokens.numel()));
    // 参考只保存出现过的行。两种输入使用相同的 dy，重复模式让所有位置更新同一行。
    for (std::size_t i = 0; i < tokens.numel(); ++i) {
        const auto id = pick(rng);
        data.ids[i] = options.input == "repeated" ? options.vocab_size - 1 : id;
        auto& row = data.gradients.try_emplace(data.ids[i], width).first->second;
        for (std::size_t c = 0; c < width; ++c) {
            const float value = (static_cast<float>(rng() >> 40) * 0x1p-23f - 1.f) * scale;
            data.dy[i * width + c] = value;
            row[c] += value;
        }
    }
    return data;
}

template<typename Engine, typename Operation, typename Verify>
void measure_embedding(
    const Engine& engine, const benchmark::Samples& samples, const char* mode, const char* name,
    const Operation& compute, const Verify& verify
) {
    const auto backend = engine.device().backend;
    std::vector<double> gpu_samples, wait_samples;
    std::optional<detail::metal::EmbeddingProbe> probe;
    if (backend == BackendKind::metal) {
        gpu_samples.resize(samples.iterations);
        wait_samples.resize(samples.iterations);
        probe.emplace(samples.warmup, samples.operations, gpu_samples, wait_samples);
    }
    const auto [stats, error] = benchmark::measure_tensor(engine, samples, compute, verify, "Embedding operation failed");
    benchmark::print_sequence(backend, name, stats, error);
    std::printf(" %7s", mode);
    if (!probe) {
        std::printf(" %11s %11s %7s %5s\n", "-", "-", "-", "-");
        return;
    }
    check(probe->complete(), "Inconsistent Metal embedding samples");
    // GPU 执行与宿主等待可能重叠。两列分别按每个样本的操作数摊销，提交和等待次数保留整组计数。
    const auto gpu = benchmark::summarize(gpu_samples, samples.operations);
    const auto wait = benchmark::summarize(wait_samples, samples.operations);
    check(wait.has_value(), "Invalid Metal wait samples");
    if (gpu) {
        std::printf(" %11.6f", gpu->median_ms);
    } else {
        std::printf(" %11s", "-");
    }
    std::printf(" %11.6f %7zu %5zu\n", wait->median_ms, probe->commits_per_sample(), probe->waits_per_sample());
}

template<typename Engine>
void Data::run(const Engine& engine, const SequenceOptions& options) const {
    const auto width = options.width;
    const auto input = take(engine.template from_host<std::size_t>(tokens, ids), "Cannot upload token IDs");
    const auto upstream = take(engine.template from_host<float>(output, dy), "Cannot upload upstream gradients");
    // 上传权重后复用同一块宿主内存读回结果，词表再大也只需一份完整的临时表。
    std::vector<float> host(std::max(table.numel(), output.numel()));
    std::mt19937 rng{5489};
    auto weights = std::span{host}.first(table.numel());
    for (auto& value : weights) {
        value = static_cast<float>(rng() >> 8) * 0x1p-23f - 1.f;
    }
    const auto weight = take(engine.template from_host<float>(table, weights), "Cannot upload embedding table");
    const auto layer = take(Embedding<float>::create(engine, weight), "Cannot create embedding layer");
    std::vector<float> expected(output.numel());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        std::copy_n(weights.data() + ids[i] * width, width, expected.data() + i * width);
    }
    const auto read = [&](const Tensor<float>& result, const Shape& shape) {
        check(result.layout().shape() == shape, "Wrong embedding result shape");
        check(engine.read(result, std::span{host}.first(shape.numel())).has_value(), "Cannot read embedding result");
    };
    const auto verify_forward = [&](const Tensor<float>& result) {
        read(result, output);
        check(std::equal(expected.begin(), expected.end(), host.begin()), "Embedding lookup mismatch");
        return 0.;
    };
    const auto verify_backward = [&](const Tensor<float>& result) {
        read(result, table);
        double maximum = 0.;
        for (std::size_t id = 0; id < options.vocab_size; ++id) {
            const auto row = gradients.find(id);
            for (std::size_t c = 0; c < width; ++c) {
                const auto actual = host[id * width + c];
                const double target = row == gradients.end() ? 0. : row->second[c];
                const double error = std::abs(actual - target);
                const double tolerance = row == gradients.end() ? 0. : 1e-5 + 1e-5 * std::abs(target);
                if (!std::isfinite(error) || error > tolerance) {
                    std::fprintf(stderr, "dW[%zu,%zu] mismatch: got %.9g, expected %.9g\n", id, c, actual, target);
                    std::exit(EXIT_FAILURE);
                }
                maximum = std::max(maximum, error);
            }
        }
        return maximum;
    };

    if (options.ids != "cached") {
        // 直接使用原始 ID，前向和反向均重新检查其取值。
        const auto forward = [&] { return layer.forward(engine, input); };
        const auto backward = [&] { return engine.embedding_backward(weight, input, upstream); };
        measure_embedding(engine, options.samples, "checked", "forward", forward, verify_forward);
        measure_embedding(engine, options.samples, "checked", "backward", backward, verify_backward);
    }
    if (options.ids != "checked") {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const auto prepared = take(engine.prepare_embedding_ids(weight, input), "Cannot prepare embedding IDs");
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start);
        const auto forward = [&] { return layer.forward(engine, prepared); };
        measure_embedding(engine, options.samples, "cached", "forward", forward, verify_forward);
        const auto pass = take(layer.forward_train(engine, prepared), "Cannot prepare embedding backward pass");
        verify_forward(pass.output);
        const auto backward = [&] { return layer.backward(engine, pass, upstream); };
        measure_embedding(engine, options.samples, "cached", "backward", backward, verify_backward);
        std::printf("  %s prepare_ids_ms=%.6f (once, excluded from cached timings)\n",
                    engine.device().backend == BackendKind::cpu ? "cpu" : "metal", elapsed.count());
    }
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "embedding", make_data);
}
