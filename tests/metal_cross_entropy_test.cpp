#include <neuralforge/engine/gpu_engine.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <limits>
#include <random>
#include <source_location>
#include <utility>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/optim/sgd.h>

namespace {

using namespace neuralforge;
using Code = EngineErrorCode;
constexpr CrossEntropyLoss<float> loss;
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();

void check(bool ok, const char* message, std::source_location where = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s:%u %s\n", where.file_name(), where.line(), message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, std::source_location where = std::source_location::current()) {
    check(result.has_value(), "expected success", where);
    return std::move(*result);
}

Shape matrix(std::size_t rows, std::size_t cols) {
    return take(Shape::create({rows, cols}));
}

template<typename Engine>
std::vector<float> read(const Engine& engine, const Tensor<float>& tensor) {
    std::vector<float> values(tensor.layout().shape().numel());
    check(engine.read(tensor, values).has_value(), "read gradient");
    return values;
}

void check_close(float actual, float expected, std::source_location where = std::source_location::current()) {
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::abs(actual - expected) > 1e-6f + 1e-5f * std::abs(expected)) {
        std::fprintf(stderr, "FAIL %s:%u Metal %.9g, expected %.9g\n", where.file_name(), where.line(), actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

template<typename Target>
void compare(const CpuEngine& cpu, const GpuEngine& gpu, const Tensor<float>& logits, const Tensor<Target>& labels) {
    const auto x = take(cpu.copy_from(gpu, logits));
    const auto y = take(cpu.copy_from(gpu, labels));
    const auto mean = take(loss.forward(cpu, x, y));
    const auto expected = read(cpu, take(loss.backward(cpu, x, y)));
    const auto check_gradient = [&](Tensor<float>& dx) {
        check(dx.layout().shape() == logits.layout().shape() && dx.layout().is_contiguous(), "dense gradient");
        const auto actual = read(gpu, dx);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            check_close(actual[i], expected[i]);
        }
        check(gpu.zero_inplace(dx) && read(gpu, logits) == read(cpu, x), "gradient owns independent storage");
    };
    check_close(take(loss.forward(gpu, logits, labels)), mean);
    auto dx = take(loss.backward(gpu, logits, labels));
    check_gradient(dx);
    auto batch = take(loss.forward_backward(gpu, logits, labels));
    check_close(batch.loss, mean);
    check(batch.correct == take(cpu.count_correct(x, y)), "fused count matches CPU");
    check_gradient(batch.gradient);
}

void test_views(const CpuEngine& cpu, const GpuEngine& gpu) {
    const auto base = take(gpu.from_host<float>(matrix(2, 3), std::array{0.25f, 0.5f, 0.25f, 0.1f, 0.2f, 0.7f}));
    const auto labels = take(gpu.transpose_view(base));
    const auto logits = take(gpu.slice_view(labels, 0, 2, 3, -1));
    // 同一缓冲区按不同布局绑定为得分和软标签。
    compare(cpu, gpu, logits, labels);
    const auto column = take(gpu.slice_view(labels, 1, 1, 1));
    compare(cpu, gpu, logits, take(gpu.broadcast_view(column, logits.layout().shape())));
    const auto indices = take(gpu.from_host<std::int64_t>(matrix(1, 4), std::array<std::int64_t, 4>{-1, 2, -1, 0}));
    compare(cpu, gpu, logits, take(gpu.slice_view(indices, 1, 3, 2, -2)));
}

void test_reduction(const CpuEngine& cpu, const GpuEngine& gpu) {
    // 前 512 列的损失均为 log(2)，最后一列的损失为 2000。
    constexpr std::size_t n = 513;
    std::array<float, 2 * n> values{};
    values.fill(1000.f);
    values.back() = -1000.f;
    const auto x = take(gpu.from_host<float>(matrix(2, n), values));
    std::array<std::uint16_t, n> ids{};
    ids.back() = 1;
    auto y = take(gpu.from_host<std::uint16_t>(matrix(1, n), ids));
    compare(cpu, gpu, x, y);
    const float sum = 512.f * std::log(2.f) + 2000.f;
    check_close(take(gpu.negative_log_softmax_sum(x, y)), sum);
    check_close(take(gpu.negative_log_softmax_sum(x, y, 7)), sum / 7);
    const auto dx = read(gpu, take(gpu.normalized_exp_difference(x, y, 7)));
    check_close(dx.back(), -1.f / 7);
    check_close(dx[0], -0.5f / 7);
    const auto batch = take(gpu.log_softmax_batch(x, y, 7));
    check_close(batch.loss, sum / 7);
    check(batch.correct == n - 1, "divisor does not scale the count");
    const auto scaled = read(gpu, batch.gradient);
    check_close(scaled.front(), dx.front());
    check_close(scaled.back(), dx.back());

    ids.back() = 2;
    check(gpu.write(y, ids).has_value(), "invalidate the last label");
    const auto value = loss.forward(gpu, x, y);
    const auto gradient = loss.backward(gpu, x, y);
    const auto invalid = loss.forward_backward(gpu, x, y);
    check(!invalid && invalid.error().code == Code::invalid_argument, "reject an invalid label in the partial group");
    check(!value && !gradient && value.error().code == Code::invalid_argument && gradient.error().code == Code::invalid_argument,
          "propagate a label error in the last column");
}

void test_precision(const GpuEngine& gpu) {
    // 长列的舍入误差不能让有效的均匀分布被当成非法标签。
    constexpr std::size_t classes = 151936;
    const auto shape = matrix(classes, 1);
    const auto scores = take(gpu.zeros<float>(shape));
    const auto uniform = take(gpu.from_host<float>(shape, std::vector<float>(classes, 1.f / classes)));
    check_close(take(loss.forward(gpu, scores, uniform)), std::log(float(classes)));
    const auto uniform_grad = read(gpu, take(loss.backward(gpu, scores, uniform)));
    check_close(uniform_grad.front(), 0.f);
    check_close(uniform_grad.back(), 0.f);

    const auto pair = matrix(2, 1);
    const auto x = take(gpu.from_host<float>(pair, std::array{0.f, -20.f}));
    const auto verify = [&](const auto& y) {
        const float tail = std::exp(-20.f);
        check_close(take(loss.forward(gpu, x, y)) / tail, 1.f);
        const auto g = read(gpu, take(loss.backward(gpu, x, y)));
        check_close(g[0] / tail, -1.f);
        check_close(g[1] / tail, 1.f);
        const auto batch = take(loss.forward_backward(gpu, x, y));
        check_close(batch.loss / tail, 1.f);
        check_close(read(gpu, batch.gradient)[0] / tail, -1.f);
    };
    const auto one_hot = take(gpu.from_host<float>(pair, std::array{1.f, 0.f}));
    verify(one_hot);
    verify(take(gpu.zeros<int>(matrix(1, 1))));

    // 标签总质量在允许的误差内，但不能将其强制舍入为 1。
    const auto zero = take(gpu.zeros<float>(pair));
    const auto rounded = take(gpu.from_host<float>(pair, std::array{0.5f, 0.5f - 0x1p-20f}));
    const auto g = read(gpu, take(loss.backward(gpu, zero, rounded)));
    check(g[0] == -0x1p-21f && g[1] == 0x1p-21f, "use the actual target mass");

    constexpr float max = std::numeric_limits<float>::max();
    const auto far = take(gpu.from_host<float>(matrix(2, 2), std::array{max, max, -max, 0.f}));
    const auto ids = take(gpu.from_host<int>(matrix(1, 2), std::array{1, 0}));
    check_close(take(loss.forward(gpu, far, ids)) / max, 1.f);

    // 六个目标得分两两抵消，跨线程合并时仍应得到有限的最大平均损失。
    constexpr float a = 0.03f * max;
    constexpr float b = 0.95f * max;
    const auto pairs = take(gpu.from_host<float>(matrix(2, 6), std::array{max, max, max, max, max, max, -a, a, -a, a, -b, b}));
    const auto ones = take(gpu.from_host<int>(matrix(1, 6), std::array{1, 1, 1, 1, 1, 1}));
    check_close(take(loss.forward(gpu, pairs, ones)) / max, 1.f);
    check_close(take(loss.forward_backward(gpu, pairs, ones)).loss / max, 1.f);
    check(take(gpu.negative_log_softmax_sum(pairs, ones)) == inf, "unscaled sum exceeds float range");

    // 先舍入分子再除以 6 会使这个对称分布的平均损失溢出。
    constexpr float v = 0.506f * max;
    const auto extreme = take(gpu.from_host<float>(matrix(2, 6), std::array{max, max, max, max, max, max, v, -v, v, -v, v, -v}));
    check(take(loss.forward(gpu, extreme, ones)) == max, "preserve the largest finite mean");
    check(take(loss.forward_backward(gpu, extreme, ones)).loss == max, "preserve the largest finite fused mean");
    const auto metrics = take(gpu.with_deferred_metrics([&]() -> EngineResult<void> {
        take(loss.backward_deferred(gpu, extreme, ones));
        return {};
    }));
    check(metrics.total == 6 && metrics.correct == 0 && metrics.weighted_loss == 6.0 * max, "accept the largest finite deferred mean");

    const auto tiny = take(gpu.from_host<float>(matrix(2, 2), std::array{1.f, 1.f, 1e-20f, 0.f}));
    check_close(take(loss.forward(gpu, far, tiny)), max * 1e-20f);
    check_close(take(loss.forward_backward(gpu, far, tiny)).loss, max * 1e-20f);
    const auto masked = take(gpu.from_host<float>(pair, std::array{0.f, -inf}));
    check(take(loss.forward(gpu, masked, one_hot)) == 0 && take(loss.forward(gpu, masked, rounded)) == inf,
          "ignore negative infinity only when the target weight is zero");
    const auto mask = take(loss.forward_backward(gpu, masked, one_hot));
    check(mask.loss == 0 && mask.correct == 1 && read(gpu, mask.gradient) == std::vector{0.f, 0.f},
          "a finite maximum allows a masked class");
    const auto weighted = take(loss.forward_backward(gpu, masked, rounded));
    check(weighted.loss == inf && weighted.correct == 1, "positive weight on a masked class gives infinite loss");

    const auto invalid = take(gpu.from_host<float>(matrix(2, 4), std::array{1.f, inf, -inf, 0.f, nan_value, 1.f, -inf, 0.f}));
    const auto labels = take(gpu.zeros<int>(matrix(1, 4)));
    check(std::isnan(take(loss.forward(gpu, invalid, labels))), "invalid column propagates NaN to the mean");
    const auto grad = read(gpu, take(loss.backward(gpu, invalid, labels)));
    for (std::size_t i = 0; i < 3; ++i) {
        check(std::isnan(grad[i]) && std::isnan(grad[i + 4]), "propagate NaN across the affected column");
    }
    check(grad[3] == -0.125f && grad[7] == 0.125f, "other columns retain finite gradients");
}

void test_errors(const CpuEngine& cpu, const GpuEngine& gpu) {
    const auto reject = [&](const auto& x, const auto& y, Code code, std::size_t divisor = 1) {
        const auto value = gpu.negative_log_softmax_sum(x, y, divisor);
        const auto dx = gpu.normalized_exp_difference(x, y, divisor);
        check(!value && !dx && value.error().code == code && dx.error().code == code, "reject invalid operands");
        const auto batch = gpu.log_softmax_batch(x, y, divisor);
        check(!batch && batch.error().code == code, "reject invalid fused operands");
    };
    const auto pair = matrix(2, 1);
    const auto unit = matrix(1, 1);
    const auto x = take(gpu.zeros<float>(pair));
    const auto y = take(gpu.zeros<int>(unit));
    for (const auto& values : {std::array{0.f, inf}, std::array{-inf, -inf}, std::array{0.f, nan_value}}) {
        const auto scores = take(gpu.from_host<float>(pair, values));
        const auto batch = loss.forward_backward(gpu, scores, y);
        check(!batch && batch.error().code == Code::invalid_argument, "reject an unclassifiable column");
    }
    reject(x, y, Code::empty_reduction, 0);
    reject(x, take(cpu.zeros<int>(unit)), Code::device_mismatch);
    reject(x, take(gpu.zeros<int>(pair)), Code::shape_mismatch);
    reject(x, take(gpu.zeros<float>(unit)), Code::shape_mismatch);
    reject(x, take(gpu.zeros<int>(Shape{})), Code::layout_error);
    reject(take(gpu.zeros<float>(matrix(0, 1))), y, Code::empty_reduction);
    reject(take(gpu.zeros<float>(matrix(2, 0))), take(gpu.zeros<int>(matrix(1, 0))), Code::empty_reduction);
    reject(x, take(gpu.from_host<int>(unit, std::array{2})), Code::invalid_argument);
    reject(x, take(gpu.from_host<std::uint64_t>(unit, std::array<std::uint64_t, 1>{1ULL << 32})), Code::invalid_argument);
    const auto many = take(gpu.zeros<float>(matrix(256, 1)));
    reject(many, take(gpu.from_host<std::int8_t>(unit, std::array<std::int8_t, 1>{-1})), Code::invalid_argument);
    compare(cpu, gpu, many, take(gpu.from_host<std::uint8_t>(unit, std::array<std::uint8_t, 1>{255})));
    // 两个列和舍入到 float 后相同，校验时仍须区分容差内外。
    compare(cpu, gpu, x, take(gpu.from_host<float>(pair, std::array{1.f, 1e-6f})));
    reject(x, take(gpu.from_host<float>(pair, std::array{1.f, 1.01e-6f})), Code::invalid_argument);
    // 标签总质量略低于容差上界，改变预测峰值不能使同一列标签失效。
    std::array<float, 51> boundary;
    boundary.fill(2e-8f);
    boundary.front() = 1.f;
    const auto distribution = take(gpu.from_host<float>(matrix(51, 1), boundary));
    for (std::size_t peak : {0u, 1u}) {
        std::array<float, 51> scores{};
        scores[peak] = 1.f;
        compare(cpu, gpu, take(gpu.from_host<float>(matrix(51, 1), scores)), distribution);
    }
    // 误差本身也可能舍入到 1e-6f。检查边界两侧仅相差一个微小权重的分布。
    compare(cpu, gpu, x, take(gpu.from_host<float>(pair, std::array{0.999999f, 1.3279e-8f})));
    reject(x, take(gpu.from_host<float>(pair, std::array{0.999999f, 1.327894e-8f})), Code::invalid_argument);
    const auto three = matrix(3, 1);
    reject(take(gpu.zeros<float>(three)), take(gpu.from_host<float>(three, std::array{1.f, 1e-6f, 1e-14f})), Code::invalid_argument);
    for (const auto& weights : {std::array{0.f, nan_value}, std::array{-1e-8f, 1.f}, std::array{0.5f, 0.5000011f}}) {
        reject(x, take(gpu.from_host<float>(pair, weights)), Code::invalid_argument);
    }
    const auto huge = take(gpu.broadcast_view(take(gpu.zeros<float>(unit)), matrix(65536, 32768)));
    reject(huge, huge, Code::size_overflow);
}

void test_command_batch(const GpuEngine& gpu) {
    auto x = take(gpu.zeros<float>(matrix(2, 2)));
    const auto y = take(gpu.from_host<int>(matrix(1, 2), std::array{0, 1}));
    const auto bad = take(gpu.from_host<int>(matrix(1, 2), std::array{0, 2}));
    const auto status = gpu.with_command_batch([&]() -> EngineResult<void> {
        const auto first = take(gpu.log_softmax_batch(x, y));
        check_close(first.loss, 2.f * std::log(2.f));
        check(first.correct == 1, "ties choose the first class");
        check(gpu.add_scaled_inplace(x, first.gradient, -2.f).has_value(), "consume the unscaled gradient");
        const auto invalid = loss.forward_backward(gpu, x, bad);
        check(!invalid && invalid.error().code == Code::invalid_argument, "report a bad label before returning");

        auto next = take(loss.forward_backward(gpu, x, y));
        check(next.correct == 2, "count updated predictions after a rejected batch");
        check_close(next.loss, std::log1p(std::exp(-2.f)));
        check_close(read(gpu, next.gradient)[0], -0.5f / (1.f + std::exp(2.f)));
        check(gpu.zero_inplace(next.gradient) && read(gpu, first.gradient) == std::vector{-0.5f, 0.5f, 0.5f, -0.5f},
              "later batches leave earlier gradients intact");
        return {};
    });
    check(status.has_value(), "recover within the command batch");
}

void test_deferred_metrics(const GpuEngine& gpu) {
    const auto x = take(gpu.from_host<float>(matrix(2, 3), std::array{2.f, -1.f, 1.f, -1.f, 0.f, 2.f}));
    const auto y = take(gpu.from_host<int>(matrix(1, 3), std::array{0, 1, 0}));
    const auto last = take(gpu.slice_view(x, 1, 2, 1));
    const auto soft = take(gpu.from_host<float>(matrix(2, 1), std::array{0.25f, 0.75f}));
    const auto outside = loss.backward_deferred(gpu, x, y);
    check(!outside && outside.error().code == Code::invalid_argument, "deferred gradients require a metrics scope");
    const auto full = take(loss.forward_backward(gpu, x, y));
    const auto tail = take(loss.forward_backward(gpu, last, soft));
    const auto expected = read(gpu, full.gradient);
    auto result = take(gpu.zeros<float>(matrix(2, 1)));
    constexpr std::size_t batches = 19;
    const auto metrics = take(gpu.with_deferred_metrics([&]() -> EngineResult<void> {
        for (std::size_t i = 0; i < batches; ++i) {
            const auto dy = take(loss.backward_deferred(gpu, x, y));
            if (i == 0) {
                const auto actual = read(gpu, dy);
                for (std::size_t j = 0; j < expected.size(); ++j) {
                    check_close(actual[j], expected[j]);
                }
            }
        }
        const auto dy = take(loss.backward_deferred(gpu, last, soft));
        return gpu.add_scaled_inplace(result, dy, 1.f);
    }));
    check(metrics.total == 3 * batches + 1 && metrics.correct == batches * full.correct + tail.correct,
          "count all samples across an early read, full groups and the tail");
    const double weighted = static_cast<double>(full.loss) * (3 * batches) + tail.loss;
    check(std::abs(metrics.weighted_loss - weighted) <= 1e-6 * weighted, "weight each loss by its own batch size");
    check_close(read(gpu, result).front(), read(gpu, tail.gradient).front());
}

void test_deferred_updates(const GpuEngine& gpu) {
    // 每次用上一步更新后的得分计算梯度，跨过第 16 批的等待与缓存复用边界。
    constexpr std::size_t steps = 17;
    auto direct = take(gpu.zeros<float>(matrix(2, 1)));
    auto deferred = take(gpu.clone(direct));
    const auto label = take(gpu.zeros<int>(matrix(1, 1)));
    // 连续两轮使用同一上下文，参数持续更新，统计数据每轮重新计数。
    for (int epoch = 0; epoch < 2; ++epoch) {
        double total_loss = 0;
        for (std::size_t i = 0; i < steps; ++i) {
            const auto batch = take(loss.forward_backward(gpu, direct, label));
            total_loss += batch.loss;
            check(gpu.add_scaled_inplace(direct, batch.gradient, -0.1f).has_value(), "apply synchronous SGD");
        }
        const auto metrics = take(gpu.with_deferred_metrics([&]() -> EngineResult<void> {
            for (std::size_t i = 0; i < steps; ++i) {
                const auto gradient = take(loss.backward_deferred(gpu, deferred, label));
                if (auto status = gpu.add_scaled_inplace(deferred, gradient, -0.1f); !status) {
                    return status;
                }
            }
            return {};
        }));
        check(metrics.total == steps && metrics.correct == steps && metrics.weighted_loss == total_loss,
              "deferred gradients use the updated parameters at every step");
        check(read(gpu, deferred) == read(gpu, direct), "synchronous and deferred SGD agree across groups");
    }
}

void test_deferred_sync_points(const GpuEngine& gpu) {
    const auto shared = gpu;
    const auto scores = take(gpu.zeros<float>(matrix(2, 1)));
    auto label = take(gpu.zeros<int>(matrix(1, 1)));
    auto sum = take(gpu.zeros<float>(matrix(2, 1)));
    const auto accumulate = [&](int count) {
        for (int i = 0; i < count; ++i) {
            const auto dy = take(loss.backward_deferred(gpu, scores, label));
            check(shared.add_inplace(sum, dy).has_value(), "accumulate a deferred gradient");
        }
    };

    // 第 9 条记录之前已有两次提交，异常退出还须完成当前命令中的最后一次更新。
    struct Stop {};
    try {
        static_cast<void>(gpu.with_deferred_metrics([&]() -> EngineResult<void> {
            accumulate(9);
            throw Stop{};
        }));
        check(false, "propagate exception from deferred callback");
    } catch (const Stop&) {
        check(read(shared, sum) == std::vector{-4.5f, 4.5f}, "drain submitted and unsubmitted work before rethrowing");
    }

    check(gpu.zero_inplace(sum).has_value(), "reset the accumulator after an exception");
    const auto metrics = take(shared.with_deferred_metrics([&]() -> EngineResult<void> {
        accumulate(9);
        check(gpu.write(label, std::array{1}).has_value(), "finish pending label reads before a host write");
        accumulate(10);
        check(read(gpu, sum) == std::vector{0.5f, -0.5f}, "host read observes all updates across both labels");
        accumulate(1);
        return {};
    }));
    check(metrics.total == 20 && metrics.correct == 9, "count each group once across host write, read and callback exit");
    check(read(gpu, sum) == std::vector{1.f, -1.f}, "execute the final update after the early read");
}

void test_deferred_errors(const GpuEngine& gpu) {
    const auto pair = matrix(2, 1);
    const auto x = take(gpu.zeros<float>(pair));
    const auto y = take(gpu.zeros<int>(matrix(1, 1)));
    const auto reject = [&](const auto& scores, const auto& labels) {
        auto dst = take(gpu.zeros<float>(pair));
        const auto failed = gpu.with_deferred_metrics([&]() -> EngineResult<void> {
            // 让出错的第 4 批和后续的原地更新分属两个命令缓冲区。
            for (int i = 0; i < 3; ++i) {
                const auto gradient = take(loss.backward_deferred(gpu, x, y));
                check(gpu.add_scaled_inplace(dst, gradient, 1.f).has_value(), "enqueue a valid update");
            }
            take(loss.backward_deferred(gpu, scores, labels));
            check(gpu.add_scaled_inplace(dst, dst, 2.f).has_value(), "enqueue a self-update in the invalid batch");
            const auto next = take(loss.backward_deferred(gpu, x, y));
            return gpu.add_scaled_inplace(dst, next, 4.f);
        });
        check(!failed && failed.error().code == Code::invalid_argument, "report a deferred validation failure");
        check(read(gpu, dst) == std::vector{-1.5f, 1.5f}, "only updates preceding the error take effect");
    };
    reject(x, take(gpu.from_host<int>(matrix(1, 1), std::array{2})));
    reject(x, take(gpu.from_host<float>(pair, std::array{0.999999f, 1.327894e-8f})));
    reject(take(gpu.from_host<float>(pair, std::array{0.f, nan_value})), y);
    constexpr float max = std::numeric_limits<float>::max();
    reject(take(gpu.from_host<float>(pair, std::array{-max, max})), y);
}

template<typename Engine>
auto train_step(const Engine& engine) {
    std::mt19937_64 rng{42};
    const auto model = take(Sequential<float>::create(engine, rng, LinearSpec{2, 3}));
    auto params = take(model.make_parameters(engine));
    const auto x = take(engine.template from_host<float>(matrix(2, 3), std::array{1.f, 0.f, -1.f, 0.f, 1.f, -1.f}));
    const auto y = take(engine.template from_host<int>(matrix(1, 3), std::array{0, 1, 2}));
    const auto pass = take(model.forward_train(engine, x));
    const auto batch = take(loss.forward_backward(engine, pass.output, y));
    const auto gradients = take(model.backward(engine, pass, batch.gradient));
    const auto sgd = take(SGD<float>::create(0.1f));
    check(gradients.dparams.size() == params.size(), "parameter gradient count");
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(params[i].accumulate_grad(engine, gradients.dparams[i]) && sgd.step(engine, params[i]), "SGD step");
    }
    const auto after = take(loss.forward(engine, take(model.forward(engine, x)), y));
    check(after < batch.loss, "one classification step lowers cross entropy");
    return std::pair{batch.loss, after};
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == Code::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create the Metal engine");
    const auto cpu = take(CpuEngine::create());
    test_views(cpu, *gpu);
    test_reduction(cpu, *gpu);
    test_precision(*gpu);
    test_errors(cpu, *gpu);
    test_command_batch(*gpu);
    test_deferred_errors(*gpu);
    test_deferred_updates(*gpu);
    test_deferred_sync_points(*gpu);
    test_deferred_metrics(*gpu);
    const auto [expected_before, expected_after] = train_step(cpu);
    const auto [before, after] = train_step(*gpu);
    check_close(before, expected_before);
    check_close(after, expected_after);
    std::puts("Metal cross entropy checks passed");
}
