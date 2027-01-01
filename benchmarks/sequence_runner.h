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

struct SequenceOptions {
    std::string_view backend = "cpu";
    std::string_view layout{};
    std::string_view kernel = "auto";
    std::string_view params_kernel = "auto";
    std::string_view input{};
    std::string_view ids{};
    std::size_t threads = 1;
    Batch batch;
    std::size_t length = 128;
    std::size_t width = 0;  // 多头输入的每头宽度 D，或未分头序列的特征数 C。
    std::size_t hidden_dim = 0;
    std::size_t vocab_size = 0;
    std::size_t layers = 0;
    bool tie_weights = true;
    std::size_t hot_percent = 0;
    Samples samples{2, 7, 1};

    [[nodiscard]] std::size_t embed_dim() const;
};

inline std::size_t SequenceOptions::embed_dim() const {
    const auto heads = batch.heads == 0 ? 1 : batch.heads;
    check(width <= std::numeric_limits<std::size_t>::max() / heads, "Embedding dimension overflow");
    return heads * width;
}

inline SequenceOptions parse_sequence_options(int argc, char** argv, const char* name) {
    const bool has_qkv = std::string_view{name} == "attention";
    const bool layer_norm = std::string_view{name} == "layer_norm";
    const bool feed_forward = std::string_view{name} == "feed_forward";
    const bool embedding = std::string_view{name} == "embedding";
    const bool lm_head = std::string_view{name} == "lm_head";
    const bool gpt = std::string_view{name} == "gpt";
    const bool has_vocab = embedding || lm_head || gpt;
    const bool split_heads = !layer_norm && !feed_forward && !embedding && !lm_head;
    const bool block = std::string_view{name} == "transformer_block";
    const bool has_hidden = feed_forward || block || gpt;
    auto usage = std::string("Usage: ") + name + "_benchmark [--backend cpu|metal|both] [--threads N]\n";
    usage += split_heads ? "       [--batch BxH] [--seq-len T] [--head-dim D]\n"
                         : "       [--batch B] [--seq-len T] [--features C]\n";
    usage += "       [--warmup N] [--iterations N] [--ops-per-sample N]";
    if (has_qkv) {
        usage += "\n       [--layout separate|packed|all]";
    } else if (has_hidden) {
        usage += split_heads ? "\n       [--hidden-dim N] (defaults to 4 * heads * head-dim)"
                             : "\n       [--hidden-dim H] (defaults to 4 * features)";
    } else if (layer_norm) {
        usage += "\n       [--kernel auto|threadgroup|simdgroup|all] (Metal forward/dX reduction)"
                 "\n       [--params-kernel auto|column|tiled|all] (Metal dgamma/dbeta, all also measures params separately)";
    }
    SequenceOptions options{.batch = parse_batch(split_heads ? "2x4" : "2"), .width = split_heads ? 64u : 256u};
    if (block) {
        usage += "\n       [--input standardized|uniform] (defaults to standardized)";
        options.input = "standardized";
    } else if (has_vocab) {
        usage += "\n       [--vocab-size V] (defaults to 4096)";
        options.vocab_size = 4096;
        if (gpt) {
            usage += "\n       [--layers N] [--tie-weights on|off] (defaults to 2 layers, weights tied)";
            options.layers = 2;
        } else if (embedding) {
            usage += "\n       [--input uniform|repeated|hot] (default uniform)"
                     "\n       [--hot-percent N] (hot only, 1..100, default 50, rounded up to whole tokens)"
                     "\n       [--ids checked|cached|both] (default both, cached excludes one-time ID preparation)"
                     "\n       [--kernel auto|atomic|grouped|all] (Metal cached backward only, default auto)";
            options.input = "uniform";
            options.ids = "both";
        }
    }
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
            check((options.batch.heads != 0) == split_heads, split_heads ? "Expected --batch BxH" : "Expected --batch B");
        } else if (arg == "--seq-len") {
            options.length = number(value);
        } else if (arg == (split_heads ? "--head-dim" : "--features")) {
            options.width = number(value);
        } else if (has_qkv && arg == "--layout") {
            check(value == "separate" || value == "packed" || value == "all", usage.c_str());
            options.layout = value;
        } else if (has_hidden && arg == "--hidden-dim") {
            options.hidden_dim = number(value);
        } else if (has_vocab && arg == "--vocab-size") {
            options.vocab_size = number(value);
        } else if (gpt && arg == "--layers") {
            options.layers = number(value);
        } else if (gpt && arg == "--tie-weights") {
            check(value == "on" || value == "off", usage.c_str());
            options.tie_weights = value == "on";
        } else if (embedding && arg == "--ids") {
            check(value == "checked" || value == "cached" || value == "both", usage.c_str());
            options.ids = value;
        } else if (embedding && arg == "--input") {
            check(value == "uniform" || value == "repeated" || value == "hot", usage.c_str());
            options.input = value;
        } else if (embedding && arg == "--hot-percent") {
            options.hot_percent = number(value);
            check(options.hot_percent <= 100, usage.c_str());
        } else if (embedding && arg == "--kernel") {
            check(value == "auto" || value == "atomic" || value == "grouped" || value == "all", usage.c_str());
            options.kernel = value;
        } else if (block && arg == "--input") {
            check(value == "uniform" || value == "standardized", usage.c_str());
            options.input = value;
        } else if (layer_norm && arg == "--kernel") {
            check(value == "auto" || value == "threadgroup" || value == "simdgroup" || value == "all", usage.c_str());
            options.kernel = value;
        } else if (layer_norm && arg == "--params-kernel") {
            check(value == "auto" || value == "column" || value == "tiled" || value == "all", usage.c_str());
            options.params_kernel = value;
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
    if (has_hidden && options.hidden_dim == 0) {
        const auto width = options.embed_dim();
        check(width <= std::numeric_limits<std::size_t>::max() / 4, "Hidden dimension overflow");
        options.hidden_dim = 4 * width;
    }
    if (embedding) {
        check(options.ids != "checked" || options.kernel == "auto", "--kernel requires --ids cached or both");
        check(options.input == "hot" || options.hot_percent == 0, "--hot-percent requires --input hot");
        if (options.input == "hot") {
            check(options.vocab_size >= 2, "--input hot requires a vocabulary of at least 2");
            if (options.hot_percent == 0) {
                options.hot_percent = 50;
            }
        }
    }
    check(options.backend != "metal" || options.threads == 1, "--threads requires --backend cpu or both");
    check(options.backend != "cpu" || options.kernel == "auto", "--kernel requires --backend metal or both");
    check(options.backend != "cpu" || options.params_kernel == "auto", "--params-kernel requires --backend metal or both");
    return options;
}

inline Shape sequence_shape(const SequenceOptions& options, std::size_t width) {
    const auto& batch = options.batch;
    auto shape = take(batch.heads == 0 ? Shape::create({batch.batches, options.length, width})
                                       : Shape::create({batch.batches, batch.heads, options.length, width}), "Shape overflow");
    check(shape.numel() <= std::vector<double>{}.max_size() &&
          shape.numel() <= std::numeric_limits<std::size_t>::max() / sizeof(float) / options.samples.operations,
          "Tensor byte count overflow");
    check(options.backend == "cpu" || shape.numel() <= std::numeric_limits<std::int32_t>::max(), "Metal index range exceeded");
    return shape;
}

inline void print_sequence(BackendKind backend, const char* name, const Statistics& stats, double error) {
    const auto* device = backend == BackendKind::cpu ? "cpu" : "metal";
    std::printf("%-7s %-9s %11.6f %11.6f %11.6f %10.3g", device, name, stats.mean_ms, stats.median_ms, stats.min_ms, error);
}

template<typename Engine, typename Operation, typename Verify>
void measure_sequence(
    const Engine& engine,
    const SequenceOptions& options,
    const char* name,
    const Operation& compute,
    const Verify& verify
) {
    const auto [stats, error] = measure_tensor(engine, options.samples, compute, verify, "Sequence operation failed");
    print_sequence(engine.device().backend, name, stats, error);
    if (!options.layout.empty()) {
        std::printf(" %.*s", static_cast<int>(options.layout.size()), options.layout.data());
    }
    std::putchar('\n');
}

// 两个后端使用同一份输入和双精度参考，生成数据和读回校验均不计时。
template<typename Prepare>
int run_sequence(int argc, char** argv, const char* name, Prepare prepare) try {
    const auto options = parse_sequence_options(argc, argv, name);
    const auto& batch = options.batch;
    const auto& samples = options.samples;
    // 多头注意力需要 T × T 得分。普通序列层的输入和缓存随长度线性增长。
    const auto shape = sequence_shape(options, batch.heads == 0 ? options.width : options.length);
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
    const auto data = prepare(options, shape);
    std::printf("%s f32  %s  seed=5489  warmup=%zu  iterations=%zu  cpu_threads=%zu  ops_per_sample=%zu  %s  batch=%zu",
                name, NEURALFORGE_BENCHMARK_BUILD, samples.warmup, samples.iterations, options.backend == "metal" ? 0 : options.threads,
                samples.operations, samples.operations == 1 ? "latency" : "throughput (ms/op)", batch.batches);
    const bool show_kernel = std::string_view{name} == "layer_norm" && options.backend != "cpu";
    if (batch.heads == 0) {
        std::printf("  seq_len=%zu  features=%zu", options.length, options.width);
    } else {
        std::printf("  heads=%zu  seq_len=%zu  head_dim=%zu", batch.heads, options.length, options.width);
    }
    if (options.hidden_dim != 0) {
        std::printf("  hidden_dim=%zu", options.hidden_dim);
    }
    if (options.vocab_size != 0) {
        std::printf("  vocab_size=%zu", options.vocab_size);
    }
    if (options.layers != 0) {
        std::printf("  layers=%zu  tie_weights=%s", options.layers, options.tie_weights ? "on" : "off");
    }
    if (!options.input.empty()) {
        std::printf("  input=%.*s", static_cast<int>(options.input.size()), options.input.data());
    }
    if (options.hot_percent != 0) {
        std::printf("  hot_percent=%zu", options.hot_percent);
    }
    if (!options.ids.empty()) {
        std::printf("  ids=%.*s", static_cast<int>(options.ids.size()), options.ids.data());
        if (options.backend != "cpu" && options.ids != "checked") {
            std::printf("  kernel=%.*s", static_cast<int>(options.kernel.size()), options.kernel.data());
        }
    }
    if (show_kernel) {
        std::printf("  kernel=%.*s (forward/dX)  params_kernel=%.*s (dgamma/dbeta)",
                    static_cast<int>(options.kernel.size()), options.kernel.data(),
                    static_cast<int>(options.params_kernel.size()), options.params_kernel.data());
    }
    std::putchar('\n');
    std::printf("backend operation     mean_ms   median_ms      min_ms    max_abs%s%s%s\n",
                options.layout.empty() ? "" : " layout", show_kernel ? "      kernel params_kernel      gpu_ms" : "",
                options.ids.empty() ? "" : "     ids  kernel      gpu_ms     wait_ms commits waits");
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
