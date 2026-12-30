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
#include <string_view>
#include <unordered_map>
#include <vector>

#include <backend/metal/embedding_probe.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/embedding.h>

namespace {

using namespace neuralforge;
using benchmark::SequenceOptions;
using benchmark::check;
using benchmark::take;
using detail::metal::EmbeddingKernel;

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
    // 先按相同顺序生成 ID 和上游梯度，改变热点比例时保持 dy 不变。
    for (std::size_t i = 0; i < tokens.numel(); ++i) {
        data.ids[i] = pick(rng);
        for (std::size_t c = 0; c < width; ++c) {
            data.dy[i * width + c] = (static_cast<float>(rng() >> 40) * 0x1p-23f - 1.f) * scale;
        }
    }
    if (options.input == "repeated") {
        std::ranges::fill(data.ids, options.vocab_size - 1);
    } else if (options.input == "hot") {
        // 将热点数向上取整，避免直接计算 tokens * percent 溢出。其他位置不抽取热点行。
        const auto n = tokens.numel();
        const auto hot = n / 100 * options.hot_percent + (n % 100 * options.hot_percent + 99) / 100;
        std::uniform_int_distribution<std::size_t> other(0, options.vocab_size - 2);
        // 每次消耗相同数量的随机数，使热点比例递增时保留已有的热点位置。
        std::ranges::generate(data.ids, [&] { return other(rng); });
        std::fill_n(data.ids.begin(), hot, options.vocab_size - 1);
        std::ranges::shuffle(data.ids, rng);
    }
    // 按原 token 顺序计算双精度参考，只保存出现过的行。
    for (std::size_t i = 0; i < tokens.numel(); ++i) {
        auto& row = data.gradients.try_emplace(data.ids[i], width).first->second;
        for (std::size_t c = 0; c < width; ++c) {
            row[c] += data.dy[i * width + c];
        }
    }
    return data;
}

const char* kernel_name(EmbeddingKernel kernel) {
    return kernel == EmbeddingKernel::atomic ? "atomic" : kernel == EmbeddingKernel::grouped ? "grouped" : "auto";
}

struct Preparation {
    EmbeddingIds ids;
    double median_ms;
    double group_ms;
    std::size_t groups;
    std::size_t frequency;
};

template<typename Prepare>
Preparation measure_preparation(const benchmark::Samples& samples, bool metal, EmbeddingKernel requested, const Prepare& prepare) {
    std::optional<EmbeddingIds> last;
    std::optional<detail::metal::EmbeddingPreparationProbe> probe;
    std::vector<double> group_times(metal ? samples.iterations : 0);
    std::size_t count = 0;
    // 每个样本只准备一份独立快照，分组耗时已包含在准备耗时内。只保留最后一份给后续前反向。
    const auto stats = benchmark::measure(samples.warmup, samples.iterations, [&] {
        if (metal) {
            probe.emplace(requested);
        }
        auto snapshot = take(prepare(), "Cannot prepare embedding IDs");
        if (probe && count >= samples.warmup) {
            group_times[count - samples.warmup] = probe->group_ms();
        }
        ++count;
        return snapshot;
    }, [&](const EmbeddingIds& snapshot) {
        last.emplace(snapshot);
    });
    check(stats && last, "Invalid embedding preparation samples");
    const auto grouping = benchmark::summarize(group_times);
    check(!metal || grouping.has_value(), "Invalid embedding grouping samples");
    return {*last, stats->median_ms, grouping ? grouping->median_ms : 0.,
            probe ? probe->group_count() : 0, probe ? probe->max_frequency() : 0};
}

template<typename Engine, typename Operation, typename Verify>
void measure_embedding(
    const Engine& engine, const benchmark::Samples& samples, const char* mode, const char* name,
    const Operation& compute, const Verify& verify, EmbeddingKernel requested = EmbeddingKernel::automatic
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
    const char* selected = "-";
    if (probe) {
        check(probe->complete(), "Inconsistent Metal embedding samples");
        const auto kernel = probe->selected();
        check(kernel.has_value() == (std::string_view{name} == "backward"), "Missing or unexpected Metal embedding kernel");
        if (kernel) {
            check(*kernel != EmbeddingKernel::automatic, "Missing Metal embedding kernel selection");
            check(requested == EmbeddingKernel::automatic || *kernel == requested, "Requested Metal embedding kernel unavailable");
            selected = kernel_name(*kernel);
        }
    }
    benchmark::print_sequence(backend, name, stats, error);
    std::printf(" %7s %7s", mode, selected);
    if (!probe) {
        std::printf(" %11s %11s %7s %5s\n", "-", "-", "-", "-");
        return;
    }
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
        measure_embedding(engine, options.samples, "checked", "backward", backward, verify_backward, EmbeddingKernel::atomic);
    }
    if (options.ids == "checked") {
        return;
    }
    const bool metal = engine.device().backend == BackendKind::metal;
    const auto run_cached = [&](EmbeddingKernel requested, bool time_forward) {
        const auto prepared = measure_preparation(options.samples, metal, requested, [&] {
            return engine.prepare_embedding_ids(weight, input);
        });
        if (time_forward) {
            const auto forward = [&] { return layer.forward(engine, prepared.ids); };
            measure_embedding(engine, options.samples, "cached", "forward", forward, verify_forward);
        }
        const auto pass = take(layer.forward_train(engine, prepared.ids), "Cannot prepare embedding backward pass");
        verify_forward(pass.output);
        const auto backward = [&] { return layer.backward(engine, pass, upstream); };
        measure_embedding(engine, options.samples, "cached", "backward", backward, verify_backward, requested);
        std::printf("  %s prepare_ids_ms=%.6f", metal ? "metal" : "cpu", prepared.median_ms);
        if (metal) {
            std::printf(" requested=%s group_ms=%.6f", kernel_name(requested), prepared.group_ms);
            if (prepared.groups != 0) {
                std::printf(" group_count=%zu max_frequency=%zu", prepared.groups, prepared.frequency);
            }
        }
        std::printf(" (median per snapshot, samples=%zu, warmup=%zu, excluded from cached timings)\n",
                    options.samples.iterations, options.samples.warmup);
    };
    if (metal && options.kernel == "all") {
        run_cached(EmbeddingKernel::atomic, true);
        run_cached(EmbeddingKernel::grouped, false);
    } else {
        const auto kernel = options.kernel == "atomic" ? EmbeddingKernel::atomic
                          : options.kernel == "grouped" ? EmbeddingKernel::grouped : EmbeddingKernel::automatic;
        run_cached(kernel, true);
    }
}

} // namespace

int main(int argc, char** argv) {
    return neuralforge::benchmark::run_sequence(argc, argv, "embedding", make_data);
}
