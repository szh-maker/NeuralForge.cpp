#include <neuralforge/optim/adamw.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <backend/adamw_formula.h>
#include <backend/metal/adamw_probe.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#ifdef NEURALFORGE_WITH_METAL
#include <neuralforge/engine/gpu_engine.h>
#endif
#include <neuralforge/nn/parameter.h>

#include "benchmark.h"
#include "benchmark_runner.h"
#include "command_timing.h"

namespace {

using namespace neuralforge;
using benchmark::check;
using benchmark::number;
using benchmark::take;
using detail::AdamWFormula;
using detail::metal::AdamWKernel;
using detail::metal::AdamWProbe;

constexpr std::array<std::size_t, 5> threadgroups{32, 64, 128, 256, 512};
constexpr std::array formulas{AdamWFormula::original, AdamWFormula::precomputed, AdamWFormula::memory};

const char* formula_name(AdamWFormula formula) {
    return formula == AdamWFormula::original ? "original" : formula == AdamWFormula::precomputed ? "precomputed" : "memory";
}

const char* kernel_name(AdamWKernel kernel) {
    return kernel == AdamWKernel::float4 ? "float4" : kernel == AdamWKernel::scalar ? "scalar" : "auto";
}

struct Options {
    std::string_view backend = "cpu";
    std::string_view kernel = "auto";
    std::string_view threadgroup = "auto";
    std::string_view formula = "original";
    std::string_view params = "1";
    std::string_view gradients = "direct";
    std::string_view fusion = "off";
    std::size_t threads = 1;
    std::size_t elements = 1u << 20;
    benchmark::Samples samples{2, 7, 1};
    std::size_t steps = 0;
};

Options parse_options(int argc, char** argv) {
    constexpr auto usage = "Usage: adamw_benchmark [--backend cpu|metal|both] [--threads N] [--elements N]\n"
                           "       [--warmup N] [--iterations N] [--ops-per-sample N]\n"
                           "       [--formula original|precomputed|memory|all] (default original)\n"
                           "       [--kernel auto|scalar|float4|all] (Metal only, default auto)\n"
                           "       [--threadgroup auto|32|64|128|256|512|all] (Metal only, default auto)\n"
                           "       [--params N|all] (split --elements equally, default 1, all: 1,16,64,256,1024)\n"
                           "       [--gradients direct|bound] (default direct, bound uses fixed gradients and learning rate 1/1024)\n"
                           "       [--fusion off|on|both] (CPU and Metal, default off, single parameter always off)\n"
                           "                              (on/both require the original formula and Metal kernel auto or scalar)";
    Options options;
    auto& samples = options.samples;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help") {
            std::puts(usage);
            std::exit(EXIT_SUCCESS);
        }
        check(i + 1 < argc, usage);
        const std::string_view value = argv[++i];
        if (arg == "--backend") {
            check(value == "cpu" || value == "metal" || value == "both", usage);
            options.backend = value;
        } else if (arg == "--formula") {
            check(value == "all" || std::ranges::contains(formulas, value, formula_name), usage);
            options.formula = value;
        } else if (arg == "--kernel") {
            check(value == "auto" || value == "scalar" || value == "float4" || value == "all", usage);
            options.kernel = value;
        } else if (arg == "--threadgroup") {
            check(value == "auto" || value == "all" || std::ranges::contains(threadgroups, number(value)), usage);
            options.threadgroup = value;
        } else if (arg == "--threads") {
            options.threads = number(value);
        } else if (arg == "--elements") {
            options.elements = number(value);
        } else if (arg == "--params") {
            options.params = value;
        } else if (arg == "--gradients") {
            check(value == "direct" || value == "bound", usage);
            options.gradients = value;
        } else if (arg == "--fusion") {
            check(value == "off" || value == "on" || value == "both", usage);
            options.fusion = value;
        } else if (arg == "--warmup") {
            samples.warmup = number(value, true);
        } else if (arg == "--iterations") {
            samples.iterations = number(value);
        } else if (arg == "--ops-per-sample") {
            samples.operations = number(value);
        } else {
            check(false, usage);
        }
    }

    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    check(options.backend != "cpu" || options.kernel == "auto", "--kernel requires --backend metal or both");
    check(options.backend != "cpu" || options.threadgroup == "auto", "--threadgroup requires --backend metal or both");
    check(options.backend != "metal" || options.threads == 1, "--threads requires --backend cpu or both");
    if (options.fusion != "off") {
        check(options.kernel == "auto" || options.kernel == "scalar", "--fusion on or both requires --kernel auto or scalar");
        check(options.formula == "original", "--fusion on or both requires --formula original");
    }
    check(samples.iterations <= std::vector<double>{}.max_size() && samples.warmup <= limit - samples.iterations &&
          samples.warmup + samples.iterations <= limit / samples.operations, "AdamW step count overflow");
    options.steps = (samples.warmup + samples.iterations) * samples.operations;
    // 每元素读取权重、梯度和两个矩，写回权重和两个矩。字节统计和总更新数都不能溢出。
    check(options.elements <= limit / sizeof(float) / 7 && options.elements <= limit / options.steps,
          "AdamW storage or update count overflow");
    return options;
}

std::vector<std::size_t> parameter_counts(const Options& options) {
    const auto counts = options.params == "all" ? std::vector<std::size_t>{1, 16, 64, 256, 1024}
                                                 : std::vector<std::size_t>{number(options.params)};
    for (const auto count : counts) {
        check(options.elements % count == 0, "--elements must be divisible by every requested parameter count");
        check(options.backend == "cpu" || options.elements / count <= std::numeric_limits<std::int32_t>::max(), "Metal index range exceeded");
    }
    return counts;
}

// 逐元素更新互相独立。重复 257 个输入组合，只需模拟一个周期的元素就能校验全部参数。
constexpr std::size_t period = 257;
// 长时间计时后独立重放一个完整梯度周期，避免将累计舍入误差当作单步公式错误。
constexpr std::size_t strict_check_limit = 2048;
using Pattern = std::array<float, period>;

struct Reference {
    std::array<double, period> expected{};
    std::array<double, period> tolerance{};
};

struct Data {
    Pattern initial;
    std::array<Pattern, 2> gradients;
    std::array<std::size_t, period> sequence;
    Reference adamw;
    Reference memory;
    std::optional<Reference> replay;
};

Data make_data(const Options& options, const AdamWConfig& config) {
    Data data{};
    std::mt19937 rng{5489};
    const auto draw = [&] { return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.f; };
    std::ranges::generate(data.initial, draw);
    for (auto& gradient : data.gradients) {
        std::ranges::generate(gradient, draw);
        gradient.back() = 0.f;  // 仅衰减权重的元素
    }
    // 直接传入时使用两份梯度。绑定模式始终使用第 0 份，无需在计时中写入梯度。
    if (options.gradients == "direct") {
        std::ranges::generate(data.sequence, [&] { return rng() % data.gradients.size(); });
    }
    const auto count = std::min(period, options.elements);
    if (options.formula == "memory" || options.formula == "all") {
        // memory 每步把 (w, m, v) 变为 (m, v, w + g)。沿原位置累加，只需轮换读取下标。
        std::array<Pattern, 3> ring{data.initial, {}, {}};
        for (std::size_t step = 0; step < options.steps; ++step) {
            auto& slot = ring[step % ring.size()];
            const auto& gradient = data.gradients[data.sequence[step % period]];
            for (std::size_t i = 0; i < count; ++i) {
                slot[i] += gradient[i];
            }
        }
        std::ranges::copy(ring[options.steps % ring.size()], data.memory.expected.begin());
        if (options.formula == "memory") {
            return data;
        }
    }
    const bool long_run = options.steps > strict_check_limit;
    auto& reference = data.adamw;
    std::ranges::copy(data.initial, reference.expected.begin());
    // 与 f32 参数使用相同精度的超参数和衰减系数，避免长序列放大常量舍入误差。
    // 两个矩、偏差修正和权重更新均用独立的双精度递推。
    const double beta1 = static_cast<float>(config.beta1);
    const double beta2 = static_cast<float>(config.beta2);
    const double rate = static_cast<float>(config.learning_rate);
    const double epsilon = static_cast<float>(config.epsilon);
    const double decay = static_cast<float>(1. - rate * static_cast<float>(config.weight_decay));
    std::array<double, period> first{}, second{};
    double power1 = 1., power2 = 1.;
    for (std::size_t step = 0; step < options.steps; ++step) {
        power1 *= beta1;
        power2 *= beta2;
        const auto& gradient = data.gradients[data.sequence[step % period]];
        for (std::size_t i = 0; i < count; ++i) {
            const double g = gradient[i];
            first[i] = beta1 * first[i] + (1. - beta1) * g;
            second[i] = beta2 * second[i] + (1. - beta2) * g * g;
            const double direction = (first[i] / (1. - power1)) / (std::sqrt(second[i] / (1. - power2)) + epsilon);
            const double scaled = decay * reference.expected[i];
            const double delta = rate * direction;
            reference.expected[i] = scaled - delta;
            if (long_run) {
                // 按各元素的实际量级估计 f32 乘法和减法的舍入误差。历史误差随权重一起衰减。
                constexpr double unit = std::numeric_limits<float>::epsilon() / 2.;
                const auto rounding = unit * (std::abs(scaled) + std::abs(delta) + std::abs(reference.expected[i]));
                reference.tolerance[i] = decay * reference.tolerance[i] + rounding;
            }
        }
        if (long_run && step + 1 == period) {
            data.replay.emplace().expected = reference.expected;
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        reference.tolerance[i] += 1e-5 + 1e-5 * std::abs(reference.expected[i]);
        if (data.replay) {
            data.replay->tolerance[i] = 1e-5 + 1e-5 * std::abs(data.replay->expected[i]);
        }
    }
    return data;
}

// 完整序列通过校验后，复用设备存储，按原顺序写回初值。
template<typename Engine>
void prepare_replay(const Engine& engine, std::span<Tensor<float>> weights, const Data& data) {
    std::vector<float> values(weights.front().layout().shape().numel());
    std::size_t offset = 0;
    for (auto& weight : weights) {
        for (auto& value : values) {
            value = data.initial[offset++ % period];
        }
        check(engine.write(weight, values).has_value(), "Cannot reset AdamW parameter for verification");
    }
}

template<typename Engine>
double validate(const Engine& engine, std::span<const Tensor<float>> weights, const Reference& reference, AdamWFormula formula) {
    std::vector<float> actual(weights.front().layout().shape().numel());
    double maximum = 0.;
    std::size_t offset = 0;
    for (const auto& weight : weights) {
        check(engine.read(weight, actual).has_value(), "Cannot read AdamW parameter");
        for (const auto value : actual) {
            const auto expected = reference.expected[offset % period];
            const double error = std::abs(value - expected);
            if (!std::isfinite(error) || error > reference.tolerance[offset % period]) {
                std::fprintf(stderr, "AdamW %s mismatch at offset %zu: got %.9g, expected %.9g\n", formula_name(formula), offset, value, expected);
                std::exit(EXIT_FAILURE);
            }
            maximum = std::max(maximum, error);
            ++offset;
        }
    }
    return maximum;
}

// 设备未提供融合计划时，跳过 --fusion both 中重复的未融合行。
template<typename Engine>
bool run(
    const Engine& engine, const Options& options, const AdamWConfig& config, const Data& data,
    std::size_t count, AdamWFormula formula, const AdamWProbe* probe = nullptr
) {
    const auto size = options.elements / count;
    const auto shape = take(Shape::create({1, size}), "AdamW parameter shape overflow");
    const bool bound = options.gradients == "bound";
    std::vector<Tensor<float>> weights;
    weights.reserve(count);
    std::vector<Parameter<float>> params;
    params.reserve(bound ? count : 0);
    std::array<std::vector<Tensor<float>>, 2> gradients;
    std::vector<float> buffer(bound ? size : 0);
    for (std::size_t p = 0; p < count; ++p) {
        // 各张量持有独立存储。按全局偏移生成数据，改变切分位置不会改变任何元素的输入。
        const auto offset = p * size;
        const auto expand = [&](const Pattern& pattern) {
            auto i = offset;
            return take(engine.template generate<float>(shape, [&] { return pattern[i++ % period]; }), "Cannot prepare AdamW data");
        };
        weights.push_back(expand(data.initial));
        if (bound) {
            params.push_back(take(Parameter<float>::from_matrix(engine, weights.back()), "Cannot bind AdamW parameter"));
            auto grad = params.back().grad();
            for (std::size_t i = 0; i < size; ++i) {
                buffer[i] = data.gradients[0][(offset + i) % period];
            }
            check(engine.write(grad, buffer).has_value(), "Cannot initialize AdamW bound gradient");
        } else {
            for (std::size_t i = 0; i < gradients.size(); ++i) {
                gradients[i].push_back(expand(data.gradients[i]));
            }
        }
    }
    const auto check_threadgroup = [&] {
        if (probe && !probe->valid() && probe->max_threadgroup() != 0) {
            std::fprintf(stderr, "Cannot use --threadgroup %s with AdamW kernel %s (maximum %zu)\n",
                         options.threadgroup.data(), kernel_name(probe->requested()), probe->max_threadgroup());
            std::exit(EXIT_FAILURE);
        }
    };
    detail::AdamWFormulaProbe formula_probe{formula};
    const auto create_optimizer = [&] {
        auto created = bound ? AdamW<float>::create(engine, params, config) : AdamW<float>::create_direct(engine, weights, config);
        // 融合管线在准备阶段确定宽度，显式超限不能当作设备缺少融合能力。
        check_threadgroup();
        return take(std::move(created), "Cannot create AdamW optimizer");
    };
    std::optional optimizer{create_optimizer()};
    if (probe && config.fuse_parameters && !probe->fused()) {
        std::fprintf(stderr, "Skipping AdamW fusion for %zu parameters: no fused plan available on this Metal device\n", count);
        if (options.fusion == "on") {
            std::exit(77);
        }
        return false;
    }
    const auto& samples = options.samples;
    // 预热和计时共享同一份参数与动量。Metal 在每组结束时同步，组内不读回。
    const auto run_group = [&](std::size_t steps) {
        const auto group = [&]() -> EngineResult<void> {
            for (std::size_t i = 0; i < steps; ++i) {
                const auto index = data.sequence[optimizer->step_count() % period];
                auto status = bound ? optimizer->step(engine) : optimizer->step(engine, gradients[index]);
                if (!status) {
                    return status;
                }
            }
            return {};
        };
        if constexpr (requires { engine.with_command_batch(group); }) {
            const auto result = engine.with_command_batch(group);
            if (!result) {
                check_threadgroup();
            }
            check(result.has_value(), "AdamW command batch failed");
        } else {
            check(group().has_value(), "AdamW step failed");
        }
        return optimizer->step_count();
    };
    const bool metal = engine.device().backend == BackendKind::metal;
    const auto dispatches = config.fuse_parameters ? 1 : count;
    const auto [stats, timing] = benchmark::measure_commands(engine.device().backend, samples, [&] {
        const auto run_sample = [&] { return run_group(samples.operations); };
        const auto verify = [&](auto steps) { check(steps == options.steps, "AdamW step count mismatch"); };
        return benchmark::measure(samples.warmup, samples.iterations, run_sample, verify, samples.operations);
    }, dispatches);
    const bool memory = formula == AdamWFormula::memory;
    const auto maximum = validate(engine, weights, memory ? data.memory : data.adamw, formula);
    double replay_error = 0.;
    if (!memory && data.replay) {
        // 计时探针已经退出。先释放旧矩，再重建同配置的零矩和步数，沿用相同的梯度及内核。
        optimizer.reset();
        prepare_replay(engine, weights, data);
        optimizer.emplace(create_optimizer());
        for (auto remaining = period; remaining > 0;) {
            const auto steps = std::min(samples.operations, remaining);
            run_group(steps);
            remaining -= steps;
        }
        check(optimizer->step_count() == period, "AdamW verification step count mismatch");
        replay_error = validate(engine, weights, *data.replay, formula);
    }
    check(formula_probe.valid(), "Missing or inconsistent AdamW formula dispatch");
    const bool fused = formula_probe.fused();
    check(fused == config.fuse_parameters && (!probe || probe->fused() == fused), "Unexpected AdamW parameter fusion mode");
    check(stats && stats->median_ms > 0, "Invalid timing samples or clock resolution too low");
    const char* selected = "-";
    if (probe) {
        check(probe->valid(), "Missing or inconsistent Metal AdamW kernel or threadgroup");
        const auto kernel = *probe->selected();
        const auto requested = probe->requested();
        // 基准的四块存储均独立且从零偏移开始，只有不足四项时才需要回退。
        if (requested != AdamWKernel::automatic) {
            check(kernel == (size < 4 ? AdamWKernel::scalar : requested), "Requested Metal AdamW kernel unavailable");
        }
        selected = kernel_name(kernel);
    }

    if (timing) {
        check(timing->commits == 1 && timing->waits == 1, "Expected one Metal submission and wait per AdamW sample");
        check(timing->dispatches == benchmark::command_dispatch_count(samples.operations, dispatches), "Unexpected AdamW dispatch count");
    }
    const auto* backend = metal ? "metal" : "cpu";
    // 每个元素读参数、梯度和两个矩，写回参数和两个矩。按逻辑流量报告十进制 GB/s。
    const auto bytes = options.elements * 7 * sizeof(float);
    std::printf("%-7s %-9s %11.6f %11.6f %11.6f %10.3g", backend, memory ? "memory" : "step", stats->mean_ms, stats->median_ms,
                stats->min_ms, maximum);
    if (data.replay) {
        if (memory) {
            std::printf(" %10s", "-");
        } else {
            std::printf(" %10.3g", replay_error);
        }
    }
    std::printf(" %10.2f", benchmark::effective_gbps(bytes, stats->median_ms));
    benchmark::print_command_timing(timing);
    if (timing && timing->gpu_ms) {
        std::printf(" %10.2f", benchmark::effective_gbps(bytes, *timing->gpu_ms));
    } else {
        std::printf(" %10s", "-");
    }
    if (probe) {
        std::printf(" %7s %11zu", selected, probe->threadgroup());
    } else {
        std::printf(" %7s %11s", "-", "-");
    }
    std::printf(" %11s %6zu %11zu", formula_name(formula), count, size);
    if (timing) {
        std::printf(" %10zu %11.6f", timing->dispatches, timing->encode_ms);
    } else {
        std::printf(" %10s %11s", "-", "-");
    }
    std::printf(" %6s\n", fused ? "on" : "off");
    return true;
}

#ifdef NEURALFORGE_WITH_METAL
void run_metal(
    const GpuEngine& gpu, const Options& options, const AdamWConfig& config, const Data& data,
    std::size_t count, AdamWFormula formula
) {
    const auto measure = [&](AdamWKernel kernel) {
        if (options.threadgroup != "all") {
            AdamWProbe probe{kernel, options.threadgroup == "auto" ? 0 : number(options.threadgroup)};
            run(gpu, options, config, data, count, formula, &probe);
            return;
        }
        // 第一档实测时获取当前管线的上限，无须额外派发。每种内核独立检查，每行重新初始化状态。
        auto limit = std::numeric_limits<std::size_t>::max();
        auto selected = kernel;
        for (auto width : threadgroups) {
            if (width > limit) {
                std::fprintf(stderr, "Skipping AdamW %s threadgroup %zu above the pipeline limit %zu\n",
                             kernel_name(selected), width, limit);
                continue;
            }
            AdamWProbe probe{kernel, width};
            if (!run(gpu, options, config, data, count, formula, &probe)) {
                return;
            }
            limit = probe.max_threadgroup();
            selected = *probe.selected();
        }
    };
    if (options.kernel == "auto") {
        measure(AdamWKernel::automatic);
        return;
    }
    if (options.kernel == "scalar" || options.kernel == "all") {
        measure(AdamWKernel::scalar);
    }
    if (options.kernel == "float4" || (options.kernel == "all" && options.elements / count >= 4)) {
        measure(AdamWKernel::float4);
    }
}
#endif

} // namespace

int main(int argc, char** argv) try {
    const auto options = parse_options(argc, argv);
    const auto counts = parameter_counts(options);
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
    AdamWConfig config{.fuse_parameters = false};
    if (options.gradients == "bound") {
        // 固定梯度下更新方向接近 ±1。用二的整数次幂缩放，减少重复加减在非融合乘加路径上的舍入偏差。
        config.learning_rate = 1. / 1024.;
    }
    const auto data = make_data(options, config);
    const auto& samples = options.samples;
    std::printf("adamw f32  %s  seed=5489  warmup=%zu  iterations=%zu  cpu_threads=%zu  ops_per_sample=%zu  %s"
                "  learning_rate=%.10g  elements=%zu  steps=%zu  kernel=%s  threadgroup=%s  formula=%s  params=%s  gradients=%s  fusion=%s",
                NEURALFORGE_BENCHMARK_BUILD, samples.warmup, samples.iterations, options.backend == "metal" ? 0 : options.threads,
                samples.operations, samples.operations == 1 ? "latency" : "throughput (ms/op)", config.learning_rate, options.elements, options.steps,
                options.kernel.data(), options.threadgroup.data(), options.formula.data(), options.params.data(), options.gradients.data(),
                options.fusion.data());
    if (data.replay) {
        std::printf("  replay_steps=%zu  final_parameters=roundoff_check", period);
    }
    std::printf("\nbackend operation     mean_ms   median_ms      min_ms    max_abs%s", data.replay ? " replay_abs" : "");
    std::puts("       GB/s      gpu_ms     wait_ms commits waits   gpu_GB/s"
              "  kernel threadgroup     formula params elems/param dispatches   encode_ms fusion");
    auto selected = formulas | std::views::filter([&](AdamWFormula formula) {
        return options.formula == "all" || options.formula == formula_name(formula);
    });
    std::optional<CpuEngine> cpu;
    if (options.backend != "metal") {
        cpu = take(CpuEngine::create(options.threads), "Cannot initialize CPU");
    }
    for (const auto count : counts) {
        const auto measure = [&](const auto& run_row) {
            for (const auto formula : selected) {
                if (count == 1 || options.fusion != "on") {
                    run_row(config, formula);
                }
                if (count > 1 && options.fusion != "off") {
                    auto fused = config;
                    fused.fuse_parameters = true;
                    run_row(fused, formula);
                }
            }
        };
        if (cpu) {
            measure([&](const AdamWConfig& row, AdamWFormula formula) {
                run(*cpu, options, row, data, count, formula);
            });
        }
#ifdef NEURALFORGE_WITH_METAL
        if (gpu) {
            measure([&](const AdamWConfig& row, AdamWFormula formula) {
                run_metal(*gpu, options, row, data, count, formula);
            });
        }
#endif
    }
    return EXIT_SUCCESS;
} catch (const std::bad_alloc&) {
    std::fputs("Insufficient memory for AdamW benchmark\n", stderr);
    return EXIT_FAILURE;
} catch (const std::length_error&) {
    std::fputs("Requested size exceeds storage limits\n", stderr);
    return EXIT_FAILURE;
}
