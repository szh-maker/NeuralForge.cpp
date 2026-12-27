#include "benchmark.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <backend/metal/command_schedule.h>
#include <backend/metal/matmul_plan.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/matrix.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#ifdef NEURALFORGE_WITH_METAL
#include <backend/metal/matmul_probe.h>
#include <neuralforge/engine/gpu_engine.h>
#endif
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/relu.h>

namespace {
using namespace neuralforge;
using detail::metal::MatmulEpilogue;
using detail::metal::MatmulKernel;
using detail::metal::SubmissionMode;

struct Dimensions {
    std::size_t m, k, n;

    bool operator==(const Dimensions&) const = default;
};

struct Workload {
    Dimensions shape;
    std::string_view layout;
    MatmulEpilogue epilogue;
};

// 零表示未指定该轴。显式的 --batch 1 和 --batch 1x1 仍分别创建三维和四维张量。
struct Batch {
    std::size_t batches = 0;
    std::size_t heads = 0;
    std::size_t matrices = 1;
};

constexpr std::array<std::string_view, 4> layouts{"contiguous", "transpose-left", "transpose-right", "strided"};
constexpr std::array epilogues{MatmulEpilogue::none, MatmulEpilogue::bias, MatmulEpilogue::bias_relu};
constexpr std::array kernels{MatmulKernel::naive, MatmulKernel::tiled, MatmulKernel::register_tiled,
                             MatmulKernel::register_tiled_4x4, MatmulKernel::simdgroup};
constexpr std::array schedules{SubmissionMode::synchronous, SubmissionMode::merged, SubmissionMode::asynchronous};

constexpr std::string_view schedule_name(SubmissionMode schedule) {
    switch (schedule) {
    case SubmissionMode::synchronous:
        return "sync";
    case SubmissionMode::merged:
        return "merged";
    case SubmissionMode::asynchronous:
        return "async";
    case SubmissionMode::immediate:
        std::unreachable();
    }
    std::unreachable();
}

constexpr std::string_view epilogue_name(MatmulEpilogue epilogue) {
    switch (epilogue) {
    case MatmulEpilogue::none:
        return "none";
    case MatmulEpilogue::bias:
        return "bias";
    case MatmulEpilogue::bias_relu:
        return "bias-relu";
    }
    std::unreachable();
}

constexpr std::string_view kernel_name(MatmulKernel kernel) {
    switch (kernel) {
    case MatmulKernel::naive:
        return "naive";
    case MatmulKernel::tiled:
        return "tiled";
    case MatmulKernel::register_tiled:
        return "register_tiled";
    case MatmulKernel::register_tiled_4x4:
        return "register_tiled_4x4";
    case MatmulKernel::simdgroup:
        return "simdgroup";
    case MatmulKernel::shared:
        return "shared";
    }
    std::unreachable();
}

constexpr int kernel_width = static_cast<int>(kernel_name(MatmulKernel::register_tiled_4x4).size());
constexpr auto usage =
    "Usage: matmul_benchmark [--backend cpu|metal|both] [--shape MxKxN]...\n"
    "       [--kernel auto|naive|tiled|register_tiled|register_tiled_4x4|simdgroup|all] (Metal only, default auto)\n"
    "       [--schedule sync|merged|async|all] (Metal only, defaults to 32 ops per sample when specified)\n"
    "       [--ops-per-command N] (sync, async or all, default min(8, ops per sample))\n"
    "       [--max-in-flight N] (async or all, default all commands in a sample)\n"
    "       [--buffer-reuse off|on|both] (Metal across samples, default on for groups, forces grouping even for one op)\n"
    "       [--profile] (Metal host stages and GPU time, mean us/op)\n"
    "       [--layout contiguous|transpose-left|transpose-right|strided|all]\n"
    "       [--batch B|BxH] (batched matmul, incompatible with --linear and --epilogue)\n"
    "       [--epilogue none|bias|bias-relu|all] (default none)\n"
    "       [--linear] (replaces --layout and --epilogue with bias, bias-relu, dX and dW)\n"
    "       [--warmup N] [--iterations N] [--ops-per-sample N] [--threads N]";

struct Options {
    std::string_view backend = "cpu";
    std::string_view kernel = "auto";
    std::string_view schedule;
    std::string_view buffer_reuse;
    std::vector<Workload> workloads;
    Batch batch;
    bool show_epilogue = false;
    bool profile = false;
    std::size_t warmup = 2;
    std::size_t iterations = 7;
    std::size_t operations = 0;
    std::size_t operations_per_command = 0;
    std::optional<std::size_t> max_in_flight;
    std::size_t threads = 1;
};

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, const char* message) {
    check(result.has_value(), message);
    return std::move(*result);
}

std::size_t number(std::string_view text, bool allow_zero = false) {
    std::size_t value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    check(result.ec == std::errc{} && result.ptr == end && (allow_zero || value > 0), "Invalid integer or zero dimension");
    return value;
}

Dimensions parse_shape(std::string_view text) {
    const auto first = text.find('x');
    const auto last = text.rfind('x');
    check(first != last, "Expected --shape MxKxN");
    return {number(text.substr(0, first)), number(text.substr(first + 1, last - first - 1)), number(text.substr(last + 1))};
}

Batch parse_batch(std::string_view text) {
    const auto split = text.find('x');
    const auto batches = number(text.substr(0, split));
    if (split == std::string_view::npos) {
        return {batches, 0, batches};
    }
    const auto heads = number(text.substr(split + 1));
    check(batches <= std::numeric_limits<std::size_t>::max() / heads, "Batch count overflow");
    return {batches, heads, batches * heads};
}

std::vector<Workload> make_workloads(std::span<const Dimensions> shapes, std::string_view layout, std::string_view epilogue, bool linear) {
    std::vector<Workload> workloads;
    if (layout.empty()) {
        layout = "contiguous";
    }
    if (epilogue.empty()) {
        epilogue = "none";
    }
    for (const auto shape : shapes) {
        if (linear) {
            // W[M,K] × X[K,N]。两个反向乘法的逻辑形状分别来自 Wᵀ × dY 和 dY × Xᵀ。
            const auto [m, k, n] = shape;
            workloads.push_back({shape, "contiguous", MatmulEpilogue::bias});
            workloads.push_back({shape, "contiguous", MatmulEpilogue::bias_relu});
            workloads.push_back({{k, m, n}, "transpose-left", MatmulEpilogue::none});
            workloads.push_back({{m, n, k}, "transpose-right", MatmulEpilogue::none});
            continue;
        }
        for (const auto order : layouts) {
            if (layout != "all" && layout != order) {
                continue;
            }
            for (const auto operation : epilogues) {
                if (epilogue == "all" || epilogue == epilogue_name(operation)) {
                    workloads.push_back({shape, order, operation});
                }
            }
        }
    }
    return workloads;
}

Options parse_options(int argc, char** argv) {
    Options options;
    std::vector<Dimensions> shapes;
    std::string_view layout;
    std::string_view epilogue;
    bool linear = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help") {
            std::puts(usage);
            std::exit(EXIT_SUCCESS);
        }
        if (arg == "--linear") {
            linear = true;
            continue;
        }
        if (arg == "--profile") {
            options.profile = true;
            continue;
        }
        check(i + 1 < argc, usage);
        const std::string_view value = argv[++i];
        if (arg == "--backend") {
            check(value == "cpu" || value == "metal" || value == "both", usage);
            options.backend = value;
        } else if (arg == "--kernel") {
            check(value == "auto" || value == "all" || std::ranges::contains(kernels, value, kernel_name),
                  "Expected --kernel auto|naive|tiled|register_tiled|register_tiled_4x4|simdgroup|all");
            options.kernel = value;
        } else if (arg == "--schedule") {
            check(value == "all" || std::ranges::contains(schedules, value, schedule_name),
                  "Expected --schedule sync|merged|async|all");
            options.schedule = value;
        } else if (arg == "--ops-per-command") {
            options.operations_per_command = number(value);
        } else if (arg == "--max-in-flight") {
            options.max_in_flight = number(value);
        } else if (arg == "--buffer-reuse") {
            check(value == "off" || value == "on" || value == "both", "Expected --buffer-reuse off|on|both");
            options.buffer_reuse = value;
        } else if (arg == "--layout") {
            check(value == "all" || std::ranges::contains(layouts, value), usage);
            layout = value;
        } else if (arg == "--epilogue") {
            check(value == "all" || std::ranges::contains(epilogues, value, epilogue_name), usage);
            epilogue = value;
        } else if (arg == "--shape") {
            shapes.push_back(parse_shape(value));
        } else if (arg == "--batch") {
            options.batch = parse_batch(value);
        } else if (arg == "--warmup") {
            options.warmup = number(value, true);
        } else if (arg == "--iterations") {
            options.iterations = number(value);
        } else if (arg == "--ops-per-sample") {
            options.operations = number(value);
        } else if (arg == "--threads") {
            options.threads = number(value);
        } else {
            check(false, usage);
        }
    }
    check(options.backend != "metal" || options.threads == 1, "--threads requires --backend cpu or both");
    check(options.backend != "cpu" || options.kernel == "auto", "--kernel requires --backend metal or both");
    check(!options.profile || options.backend != "cpu", "--profile requires --backend metal or both");
    check(options.schedule.empty() || options.backend != "cpu", "--schedule requires --backend metal or both");
    check(options.buffer_reuse.empty() || options.backend != "cpu", "--buffer-reuse requires --backend metal or both");
    check(!options.operations_per_command || (!options.schedule.empty() && options.schedule != "merged"),
          "--ops-per-command requires --schedule sync, async or all");
    check(!options.max_in_flight || options.schedule == "async" || options.schedule == "all",
          "--max-in-flight requires --schedule async or all");
    if (!options.operations) {
        options.operations = options.schedule.empty() ? 1 : 32;
    }
    if (!options.operations_per_command) {
        options.operations_per_command = std::min<std::size_t>(8, options.operations);
    }
    check(options.operations_per_command <= options.operations, "--ops-per-command exceeds --ops-per-sample");
    check(!linear || (layout.empty() && epilogue.empty()), "--linear cannot be combined with --layout or --epilogue");
    check(!options.batch.batches || (!linear && epilogue.empty()), "--batch cannot be combined with --linear or --epilogue");
    options.show_epilogue = linear || !epilogue.empty();
    if (shapes.empty() && options.batch.batches) {
        shapes = {{128, 64, 128}, {128, 128, 64}};
    } else if (shapes.empty()) {
        shapes = {{128, 784, 64}, {256, 256, 256}, {512, 512, 512}, {1024, 1024, 1024},
                  {2048, 2048, 2048}, {512, 768, 3072}};
    }
    options.workloads = make_workloads(shapes, layout, epilogue, linear);
    // 在分配矩阵前检查所有派生形状，包括梯度输出和带间隔的右矩阵。
    const auto limit = std::numeric_limits<std::size_t>::max() / options.batch.matrices;
    for (const auto& workload : options.workloads) {
        const auto [m, k, n] = workload.shape;
        const auto stride = workload.layout == "strided" ? 2u : 1u;
        check(m <= limit / sizeof(float) / k && k <= limit / sizeof(float) / stride / n &&
              m <= limit / sizeof(double) / n && m <= limit / sizeof(float) / n / options.operations,
              "Matrix byte count overflow");
    }
    return options;
}

Matrix<float> random_matrix(std::size_t rows, std::size_t cols, std::mt19937& rng, float scale) {
    Matrix<float> values(rows, cols);
    for (float& value : values.span()) {
        value = (static_cast<float>(rng() >> 8) * 0x1p-23f - 1.f) * scale;
    }
    return values;
}

// 宿主矩阵按批次和头顺序纵向拼接。每个形状独立用 double 累加所有点积。
Matrix<double> reference_product(const Matrix<float>& left, const Matrix<float>& right, std::size_t matrices) {
    Matrix<double> result(left.rows(), right.cols());
    const auto rows = left.rows() / matrices;
    for (std::size_t i = 0; i < left.rows(); ++i) {
        const auto first = (i / rows) * left.cols();
        auto row = result.row(i);
        for (std::size_t k = 0; k < left.cols(); ++k) {
            const double a = left(i, k);
            const auto b = right.row(first + k);
            for (std::size_t j = 0; j < row.size(); ++j) {
                row[j] += a * b[j];
            }
        }
    }
    return result;
}

Shape tensor_shape(const Batch& batch, std::size_t rows, std::size_t cols) {
    auto shape = batch.heads ? Shape::create({batch.batches, batch.heads, rows, cols})
        : batch.batches ? Shape::create({batch.batches, rows, cols}) : Shape::create({rows, cols});
    return take(std::move(shape), "Cannot create matrix shape");
}

template<typename Engine>
Tensor<float> operand(
    const Engine& engine, const Matrix<float>& values, bool transpose, bool strided, const Batch& batch = {}
) {
    const auto upload = [&](const Matrix<float>& data) {
        const auto shape = tensor_shape(batch, data.rows() / batch.matrices, data.cols());
        return take(engine.template from_host<float>(shape, data.span()), "Cannot create input tensor");
    };
    if (!transpose && !strided) {
        return upload(values);
    }
    // 调整底层排列，使各布局下视图的逻辑值完全相同。
    const auto rows = values.rows() / batch.matrices;
    Matrix<float> storage(transpose ? batch.matrices * values.cols() : values.rows(), transpose ? rows : 2 * values.cols());
    for (std::size_t i = 0; i < values.rows(); ++i) {
        const auto first = (i / rows) * values.cols();
        for (std::size_t j = 0; j < values.cols(); ++j) {
            if (transpose) {
                storage(first + j, i % rows) = values(i, j);
            } else {
                storage(i, 2 * j + 1) = values(i, j);
            }
        }
    }
    const auto tensor = upload(storage);
    if (transpose) {
        if (batch.heads) {
            return take(engine.permute_view(tensor, {0, 1, 3, 2}), "Cannot transpose per-head input");
        }
        if (batch.batches) {
            return take(engine.permute_view(tensor, {0, 2, 1}), "Cannot transpose batched input");
        }
        return take(engine.transpose_view(tensor), "Cannot transpose input");
    }
    return take(engine.slice_view(tensor, tensor.layout().shape().rank() - 1, 1, values.cols(), 2), "Cannot slice input");
}

struct Matrices {
    Matrix<float> left;
    Matrix<float> right;
    Matrix<float> bias;
    Matrix<double> product;
    Shape output_shape;
};

template<typename Engine>
double verify(const Engine& engine, const Tensor<float>& output, const Matrices& data, MatmulEpilogue epilogue) {
    const auto& expected = data.product;
    const auto inner = data.left.cols();
    check(output.layout().shape() == data.output_shape, "Wrong output shape");
    Matrix<float> actual(expected.rows(), expected.cols());
    check(engine.read(output, actual.span()).has_value(), "Cannot read result");
    // 输入已按 1/sqrt(K) 缩放。超长点积的绝对误差门限随舍入次数的平方根增长。
    const double absolute = std::max(1e-5, std::numeric_limits<float>::epsilon() * std::sqrt(static_cast<double>(inner)));
    double maximum = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double value = actual.span()[i];
        double target = expected.span()[i];
        if (epilogue != MatmulEpilogue::none) {
            target += data.bias(i / actual.cols(), 0);
            if (epilogue == MatmulEpilogue::bias_relu) {
                target = std::max(0.0, target);
            }
        }
        const double error = std::abs(value - target);
        if (!std::isfinite(error) || error > absolute + 1e-5 * std::abs(target)) {
            std::fprintf(stderr, "Mismatch at [%zu, %zu]: got %.9g, expected %.9g\n",
                         i / actual.cols(), i % actual.cols(), value, target);
            std::exit(EXIT_FAILURE);
        }
        maximum = std::max(maximum, error);
    }
    return maximum;
}

// 每个样本保留全部输出。Metal 在同一个批处理作用域内按指定策略提交，退出时确保全部完成。
template<typename Engine, typename Operation>
std::vector<Tensor<float>> run_group(const Engine& engine, const Operation& compute, std::size_t count, const char* failure) {
    std::vector<Tensor<float>> outputs;
    outputs.reserve(count);
    auto run = [&]() -> EngineResult<void> {
        for (std::size_t i = 0; i < count; ++i) {
            auto product = compute();
            if (!product) {
                return std::unexpected(product.error());
            }
            outputs.push_back(std::move(*product));
        }
        return {};
    };
    if constexpr (requires { engine.with_command_batch(run); }) {
        check(engine.with_command_batch(run).has_value(), failure);
    } else {
        check(run().has_value(), failure);
    }
    return outputs;
}

const char* failure_message(std::optional<MatmulKernel> kernel) {
    if (!kernel) {
        return "Matrix multiplication failed";
    }
    switch (*kernel) {
    case MatmulKernel::simdgroup:
        return "Metal simdgroup matmul failed (requires 128 threads per threadgroup and SIMD width 32)";
    case MatmulKernel::register_tiled_4x4:
        return "Metal register_tiled_4x4 matmul failed (requires 256 threads per threadgroup)";
    case MatmulKernel::register_tiled:
        return "Metal register_tiled matmul failed (requires 256 threads per threadgroup)";
    case MatmulKernel::tiled:
        return "Metal tiled matmul failed (requires 256 threads per threadgroup)";
    case MatmulKernel::naive:
        return "Metal naive matmul failed";
    case MatmulKernel::shared:
        return "Metal shared matmul failed";
    }
    std::unreachable();
}

#ifdef NEURALFORGE_WITH_METAL
void print_profile(const detail::metal::MatmulProfile& profile, double mean_ms, const std::optional<benchmark::Statistics>& gpu, std::size_t operations) {
    // 阶段耗时与端到端耗时来自同一组样本。按调用次数均摊后，各阶段的平均值可以相加。
    const double count = static_cast<double>(operations);
    const double total = mean_ms * 1000.;
    const auto measured = profile.allocate + profile.plan + profile.encode + profile.commit + profile.wait;
    const double other = total - measured.count() / count;
    std::printf("  profile mean_us/op  alloc=%.3f  plan=%.3f  encode=%.3f  commit=%.3f  wait=%.3f  other=%.3f  total=%.3f",
                profile.allocate.count() / count, profile.plan.count() / count, profile.encode.count() / count,
                profile.commit.count() / count, profile.wait.count() / count, other, total);
    if (gpu) {
        const double gpu_us = gpu->mean_ms * 1000.;
        std::printf("  gpu=%.3f  gap=%.3f", gpu_us, total - gpu_us);
    } else {
        std::printf("  gpu=-  gap=-");
    }
    std::printf("  new_buffers=%zu  reused_buffers=%zu\n", profile.new_buffers, profile.reused_buffers);
}
#endif

template<typename Engine>
double run_case(
    const Engine& engine, const Options& options, const Workload& workload, const Matrices& data,
    double cpu_ms = 0, std::optional<MatmulKernel> kernel = std::nullopt,
    [[maybe_unused]] SubmissionMode schedule = SubmissionMode::merged, [[maybe_unused]] bool reuse_buffers = true
) {
    const auto [shape, layout, epilogue] = workload;
    const auto a = operand(engine, data.left, layout == "transpose-left", false, options.batch);
    const auto b = operand(engine, data.right, layout == "transpose-right", layout == "strided", options.batch);
    std::optional<Linear<float>> layer;
    if (epilogue != MatmulEpilogue::none) {
        const auto bias = operand(engine, data.bias, false, false);
        layer = take(Linear<float>::create(engine, a, bias), "Cannot create linear layer");
    }
    // 与 Sequential 共用层接口。输入上传和层创建在计时外，激活与中间张量计入耗时。
    const auto compute = [&]() -> EngineResult<Tensor<float>> {
        if (options.batch.batches) {
            return engine.batched_matmul(a, b);
        }
        if (!layer) {
            return engine.matmul(a, b);
        }
        if (epilogue == MatmulEpilogue::bias) {
            return layer->forward(engine, b);
        }
        if constexpr (requires { layer->forward_relu(engine, b); }) {
            return layer->forward_relu(engine, b);
        } else {
            auto result = layer->forward(engine, b);
            if (!result) {
                return result;
            }
            return ReLU<float>{}.forward(engine, *result);
        }
    };
#ifdef NEURALFORGE_WITH_METAL
    std::vector<double> gpu_samples;
    std::optional<detail::metal::MatmulProbe> probe;
    detail::metal::MatmulProfile profile;
    if (engine.device().backend == BackendKind::metal) {
        gpu_samples.resize(options.iterations);
        const auto command_ops = schedule == SubmissionMode::merged ? options.operations : options.operations_per_command;
        detail::metal::CommandSchedule policy{schedule, command_ops, 1};
        if (schedule == SubmissionMode::asynchronous) {
            const auto commands = policy.command_count(options.operations);
            policy.max_in_flight = std::min(options.max_in_flight.value_or(commands), commands);
        }
        probe.emplace(kernel, options.warmup, options.operations, gpu_samples, epilogue,
                      options.profile ? &profile : nullptr, policy, reuse_buffers);
    }
#endif
    const auto* failure = failure_message(kernel);
    double error = 0;
    std::optional<benchmark::Statistics> stats;
    // 显式比较复用时，单次乘法也走相同的批处理路径，避免将作用域开销只计入其中一组。
    if (options.operations == 1 && options.buffer_reuse.empty()) {
        stats = benchmark::measure(options.warmup, options.iterations, [&] {
            return take(compute(), failure);
        }, [&](const auto& output) {
            error = verify(engine, output, data, epilogue);
        });
    } else {
        stats = benchmark::measure(options.warmup, options.iterations, [&] {
            return run_group(engine, compute, options.operations, failure);
        }, [&](const auto& outputs) {
            check(outputs.size() == options.operations, "Incomplete operation group");
            for (const auto& output : outputs) {
                error = std::max(error, verify(engine, output, data, epilogue));
            }
        }, options.operations);
    }
    check(stats && stats->median_ms > 0, "Invalid timing samples or clock resolution too low");
    std::string_view selected = "-";
    std::optional<benchmark::Statistics> gpu_stats;
#ifdef NEURALFORGE_WITH_METAL
    if (probe) {
        check(probe->complete(), "Metal kernel, epilogue or submission schedule differed from the benchmark request");
        selected = kernel_name(*probe->selected());
        gpu_stats = benchmark::summarize(gpu_samples, options.operations);
    }
#endif
    const double work = 2.0 * static_cast<double>(options.batch.matrices) * static_cast<double>(shape.m)
        * static_cast<double>(shape.k) * static_cast<double>(shape.n);
    const char* name = engine.device().backend == BackendKind::cpu ? "cpu" : "metal";
    std::printf("%-7s %-15.*s %5zu %5zu %5zu %11.6f %11.6f %11.6f %10.2f %10.3g", name, static_cast<int>(layout.size()), layout.data(),
                shape.m, shape.k, shape.n, stats->mean_ms, stats->median_ms, stats->min_ms,
                work / (stats->median_ms * 1e6), error);
    if (cpu_ms > 0) {
        std::printf(" %7.2fx", cpu_ms / stats->median_ms);
    } else {
        std::printf(" %8s", "-");
    }
    if (options.show_epilogue) {
        const auto operation = epilogue_name(epilogue);
        std::printf(" %9.*s", static_cast<int>(operation.size()), operation.data());
    }
    if (options.backend != "cpu") {
        std::printf(" %*.*s", kernel_width, static_cast<int>(selected.size()), selected.data());
        if (gpu_stats && gpu_stats->median_ms > 0) {
            std::printf(" %11.6f %11.2f", gpu_stats->median_ms, work / (gpu_stats->median_ms * 1e6));
        } else {
            std::printf(" %11s %11s", "-", "-");
        }
    }
#ifdef NEURALFORGE_WITH_METAL
    if (!options.schedule.empty()) {
        if (probe) {
            const auto mode = schedule_name(schedule);
            std::printf(" %8.*s %7zu %5zu", static_cast<int>(mode.size()), mode.data(), probe->commits_per_sample(), probe->waits_per_sample());
        } else {
            std::printf(" %8s %7s %5s", "-", "-", "-");
        }
    }
    if (!options.buffer_reuse.empty()) {
        std::printf(" %5s", probe ? (reuse_buffers ? "on" : "off") : "-");
    }
#endif
    std::putchar('\n');
#ifdef NEURALFORGE_WITH_METAL
    if (probe && options.profile) {
        print_profile(profile, stats->mean_ms, gpu_stats, options.iterations * options.operations);
    }
#endif
    std::fflush(stdout);
    return stats->median_ms;
}

int run(const Options& options) {
    std::optional<CpuEngine> cpu;
    if (options.backend != "metal") {
        cpu = take(CpuEngine::create(options.threads), "Cannot initialize CPU or start worker threads");
    }
#ifdef NEURALFORGE_WITH_METAL
    std::optional<GpuEngine> gpu;
    bool skip_simdgroup = false;
    if (options.backend != "cpu") {
        auto result = GpuEngine::create({BackendKind::metal, 0});
        if (!result && result.error().code == EngineErrorCode::backend_unavailable) {
            std::fputs("No default Metal device is available\n", stderr);
            return 77;
        }
        gpu = take(std::move(result), "Cannot initialize Metal");
        if ((options.kernel == "all" || options.kernel == "simdgroup") && !detail::metal::supports_simdgroup_matmul()) {
            std::fputs("Skipping simdgroup: the default Metal device lacks SIMD-group matrix support\n", stderr);
            if (options.kernel == "simdgroup") {
                return 77;
            }
            skip_simdgroup = true;
        }
    }
#else
    check(options.backend == "cpu", "Metal requires -DNEURALFORGE_ENABLE_METAL=ON");
#endif
    std::printf("matmul f32  %s  seed=5489  warmup=%zu  iterations=%zu  cpu_threads=%zu  ops_per_sample=%zu  %s",
                NEURALFORGE_BENCHMARK_BUILD, options.warmup, options.iterations, cpu ? options.threads : 0, options.operations,
                options.operations == 1 ? "latency" : "throughput (ms/op)");
    if (options.backend != "cpu") {
        std::printf("  kernel=%.*s", static_cast<int>(options.kernel.size()), options.kernel.data());
    }
    if (options.batch.batches) {
        std::printf("  batch=%zu", options.batch.batches);
        if (options.batch.heads) {
            std::printf("  heads=%zu", options.batch.heads);
        }
    }
    if (!options.schedule.empty()) {
        std::printf("  schedule=%.*s", static_cast<int>(options.schedule.size()), options.schedule.data());
        if (options.schedule != "merged") {
            std::printf("  ops_per_command=%zu", options.operations_per_command);
        }
        if (options.max_in_flight) {
            std::printf("  max_in_flight=%zu", *options.max_in_flight);
        }
    }
    if (!options.buffer_reuse.empty()) {
        std::printf("  buffer_reuse=%.*s", static_cast<int>(options.buffer_reuse.size()), options.buffer_reuse.data());
    }
    std::printf("\nbackend layout              M     K     N     mean_ms   median_ms      min_ms    GFLOP/s    max_abs   vs_cpu");
    if (options.show_epilogue) {
        std::printf(" %9s", "epilogue");
    }
    if (options.backend != "cpu") {
        std::printf(" %*s %11s %11s", kernel_width, "kernel", "gpu_ms", "gpu_gflops");
    }
    if (!options.schedule.empty()) {
        std::printf(" %8s %7s %5s", "schedule", "commits", "waits");
    }
    if (!options.buffer_reuse.empty()) {
        std::printf(" %5s", "reuse");
    }
    std::putchar('\n');
    // 同一逻辑形状的各个布局、融合操作和内核共用输入和双精度点积。
    const auto same_shape = [](const Workload& a, const Workload& b) { return a.shape == b.shape; };
    for (const auto group : options.workloads | std::views::chunk_by(same_shape)) {
        const auto [m, k, n] = group.front().shape;
        std::mt19937 rng{5489};
        Matrices data;
        const auto matrices = options.batch.matrices;
        data.left = random_matrix(matrices * m, k, rng, 1.f / std::sqrt(static_cast<float>(k)));
        data.right = random_matrix(matrices * k, n, rng, 1.f);
        if (std::ranges::any_of(group, [](const Workload& w) { return w.epilogue != MatmulEpilogue::none; })) {
            data.bias = random_matrix(m, 1, rng, 0.25f);
        }
        data.product = reference_product(data.left, data.right, matrices);
        data.output_shape = tensor_shape(options.batch, m, n);
        for (const auto& workload : group) {
            [[maybe_unused]] double cpu_ms = 0;
            if (cpu) {
                cpu_ms = run_case(*cpu, options, workload, data);
            }
#ifdef NEURALFORGE_WITH_METAL
            if (gpu) {
                // 所有调度和缓冲区复用模式共用相同输入、参考值和一次 CPU 基准。
                const auto run_schedules = [&](std::optional<MatmulKernel> kernel) {
                    const auto requested = options.schedule.empty() ? "merged" : options.schedule;
                    for (const auto schedule : schedules) {
                        if (requested != "all" && requested != schedule_name(schedule)) {
                            continue;
                        }
                        if (options.buffer_reuse == "both") {
                            run_case(*gpu, options, workload, data, cpu_ms, kernel, schedule, false);
                        }
                        run_case(*gpu, options, workload, data, cpu_ms, kernel, schedule, options.buffer_reuse != "off");
                    }
                };
                if (options.kernel == "auto") {
                    run_schedules(std::nullopt);
                } else {
                    for (const auto kernel : kernels) {
                        if (skip_simdgroup && kernel == MatmulKernel::simdgroup) {
                            continue;
                        }
                        if (options.kernel == "all" || options.kernel == kernel_name(kernel)) {
                            run_schedules(kernel);
                        }
                    }
                }
            }
#endif
        }
    }
    return EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(parse_options(argc, argv));
    } catch (const std::length_error&) {
        std::fputs("Requested size exceeds storage limits\n", stderr);
    } catch (const std::bad_alloc&) {
        std::fputs("Insufficient memory for this benchmark\n", stderr);
    }
    return EXIT_FAILURE;
}
