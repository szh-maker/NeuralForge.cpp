#pragma once

#include "benchmark_runner.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#ifdef NEURALFORGE_WITH_METAL
#include <neuralforge/engine/gpu_engine.h>
#endif
#include <neuralforge/engine/tensor.h>

namespace neuralforge::benchmark {

struct AttentionOptions {
    std::string_view backend = "cpu";
    std::string_view layout;
    std::size_t threads = 1;
    Batch batch = parse_batch("2x4");
    std::size_t length = 128;
    std::size_t head_dim = 64;
    Samples samples{2, 7, 1};
};

inline AttentionOptions parse_attention_options(int argc, char** argv, const char* name) {
    const bool has_qkv = std::string_view{name} == "attention";
    auto usage = std::string("Usage: ") + name + "_benchmark [--backend cpu|metal|both] [--threads N]\n"
        "       [--batch BxH] [--seq-len T] [--head-dim D]\n"
        "       [--warmup N] [--iterations N] [--ops-per-sample N]";
    if (has_qkv) {
        usage += "\n       [--layout separate|packed|all]";
    }
    AttentionOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help") {
            std::puts(usage.c_str());
            std::exit(EXIT_SUCCESS);
        }
        check(i + 1 < argc, usage.c_str());
        const std::string_view value = argv[++i];
        if (arg == "--backend") {
            check(value == "cpu" || value == "metal" || value == "both", usage.c_str());
            options.backend = value;
        } else if (arg == "--threads") {
            options.threads = number(value);
        } else if (arg == "--batch") {
            options.batch = parse_batch(value);
            check(options.batch.heads > 0, "Expected --batch BxH");
        } else if (arg == "--seq-len") {
            options.length = number(value);
        } else if (arg == "--head-dim") {
            options.head_dim = number(value);
        } else if (has_qkv && arg == "--layout") {
            check(value == "separate" || value == "packed" || value == "all", usage.c_str());
            options.layout = value;
        } else if (arg == "--warmup") {
            options.samples.warmup = number(value, true);
        } else if (arg == "--iterations") {
            options.samples.iterations = number(value);
        } else if (arg == "--ops-per-sample") {
            options.samples.operations = number(value);
        } else {
            check(false, usage.c_str());
        }
    }
    check(options.backend != "metal" || options.threads == 1, "--threads requires --backend cpu or both");
    return options;
}

inline Shape attention_shape(const AttentionOptions& options, std::size_t width) {
    const auto& batch = options.batch;
    auto shape = take(Shape::create({batch.batches, batch.heads, options.length, width}), "Shape overflow");
    check(shape.numel() <= std::vector<double>{}.max_size() &&
          shape.numel() <= std::numeric_limits<std::size_t>::max() / sizeof(float) / options.samples.operations,
          "Tensor byte count overflow");
    check(options.backend == "cpu" || shape.numel() <= std::numeric_limits<std::int32_t>::max(), "Metal index range exceeded");
    return shape;
}

template<typename Engine, typename Operation, typename Verify>
void measure_attention(
    const Engine& engine,
    const AttentionOptions& options,
    const char* name,
    const Operation& compute,
    const Verify& verify
) {
    const auto [stats, error] = measure_tensor(engine, options.samples, compute, verify, "Attention operation failed");
    const auto* backend = engine.device().backend == BackendKind::cpu ? "cpu" : "metal";
    std::printf("%-7s %-9s %11.6f %11.6f %11.6f %10.3g", backend, name, stats.mean_ms, stats.median_ms, stats.min_ms, error);
    if (!options.layout.empty()) {
        std::printf(" %.*s", static_cast<int>(options.layout.size()), options.layout.data());
    }
    std::putchar('\n');
}

// 两个后端使用同一份输入和双精度参考，生成数据和读回校验均不计时。
template<typename Prepare>
int run_attention(int argc, char** argv, const char* name, Prepare prepare) try {
    const auto options = parse_attention_options(argc, argv, name);
    const auto& batch = options.batch;
    const auto& samples = options.samples;
    const auto scores = attention_shape(options, options.length);
    check(samples.operations <= std::vector<Tensor<float>>{}.max_size(), "Too many outputs per sample");
#ifdef NEURALFORGE_WITH_METAL
    std::optional<GpuEngine> gpu;
    if (options.backend != "cpu") {
        auto result = GpuEngine::create({BackendKind::metal, 0});
        if (!result && result.error().code == EngineErrorCode::backend_unavailable) {
            std::fputs("No default Metal device is available\n", stderr);
            return 77;
        }
        gpu = take(std::move(result), "Cannot initialize Metal");
    }
#else
    check(options.backend == "cpu", "Metal requires -DNEURALFORGE_ENABLE_METAL=ON");
#endif
    const auto data = prepare(options, scores);
    std::printf("%s f32  %s  seed=5489  warmup=%zu  iterations=%zu  cpu_threads=%zu  ops_per_sample=%zu  %s"
                "  batch=%zu  heads=%zu  seq_len=%zu  head_dim=%zu\n",
                name, NEURALFORGE_BENCHMARK_BUILD, samples.warmup, samples.iterations, options.backend == "metal" ? 0 : options.threads,
                samples.operations, samples.operations == 1 ? "latency" : "throughput (ms/op)",
                batch.batches, batch.heads, options.length, options.head_dim);
    std::printf("backend operation     mean_ms   median_ms      min_ms    max_abs%s\n", options.layout.empty() ? "" : " layout");
    const auto run = [&](const auto& engine) {
        if (options.layout != "all") {
            data.run(engine, options);
            return;
        }
        auto current = options;
        for (const auto layout : {"separate", "packed"}) {
            current.layout = layout;
            data.run(engine, current);
        }
    };
    if (options.backend != "metal") {
        const auto cpu = take(CpuEngine::create(options.threads), "Cannot initialize CPU or start worker threads");
        run(cpu);
    }
#ifdef NEURALFORGE_WITH_METAL
    if (gpu) {
        run(*gpu);
    }
#endif
    return EXIT_SUCCESS;
} catch (const std::length_error&) {
    std::fputs("Requested size exceeds storage limits\n", stderr);
    return EXIT_FAILURE;
} catch (const std::bad_alloc&) {
    std::fputs("Insufficient memory for this benchmark\n", stderr);
    return EXIT_FAILURE;
}

} // namespace neuralforge::benchmark
