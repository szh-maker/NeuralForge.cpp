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
#include <source_location>
#include <utility>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/data/batch.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/metrics/accuracy.h>

namespace {

using namespace neuralforge;
using Code = EngineErrorCode;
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

template<typename T>
void reject(const EngineResult<T>& result, Code code, std::source_location where = std::source_location::current()) {
    check(!result && result.error().code == code, "unexpected classification status", where);
}

Shape matrix(std::size_t rows, std::size_t cols) {
    return take(Shape::create({rows, cols}));
}

template<typename Engine>
std::vector<std::size_t> read(const Engine& engine, const Tensor<std::size_t>& tensor) {
    std::vector<std::size_t> values(tensor.layout().shape().numel());
    check(engine.read(tensor, values).has_value(), "read classification result");
    return values;
}

template<typename Target>
void compare(const CpuEngine& cpu, const GpuEngine& gpu, const Tensor<float>& scores, const Tensor<Target>& target) {
    const auto x = take(cpu.copy_from(gpu, scores));
    const auto y = take(cpu.copy_from(gpu, target));
    const auto ids = take(gpu.argmax_columns(scores));
    const auto expected = take(cpu.argmax_columns(x));
    check(ids.layout().shape() == expected.layout().shape() && ids.layout().is_contiguous(), "dense prediction row");
    check(read(gpu, ids) == read(cpu, expected), "CPU and Metal predictions agree");
    check(take(gpu.count_correct(scores, target)) == take(cpu.count_correct(x, y)), "CPU and Metal counts agree");
    const auto counts = take(gpu.confusion_matrix(scores, target));
    const auto reference = take(cpu.confusion_matrix(x, y));
    check(counts.layout().shape() == reference.layout().shape() && counts.layout().is_contiguous(), "dense confusion matrix");
    check(read(gpu, counts) == read(cpu, reference), "CPU and Metal confusion matrices agree");
    const Accuracy<float> metric;
    check(take(metric.forward(gpu, scores, target)) == take(metric.forward(cpu, x, y)), "CPU and Metal accuracy agree");
}

void test_views(const CpuEngine& cpu, const GpuEngine& gpu) {
    const auto base = take(gpu.from_host<float>(matrix(4, 3), std::array{
        0.125f, 0.375f, 0.5f, 0.25f, 0.5f, 0.25f, 0.5f, 0.25f, 0.25f, 0.5f, 0.5f, 0.f}));
    const auto soft = take(gpu.transpose_view(base));
    const auto scores = take(gpu.slice_view(soft, 0, 2, 3, -1));
    // 反向切片后末列为 [0, 0.5, 0.5]，并列时选择逻辑行 1。
    const auto ids = take(gpu.argmax_columns(scores));
    check(read(gpu, ids) == std::vector<std::size_t>{0, 1, 2, 1}, "logical order breaks ties");
    check(take(gpu.count_correct(scores, ids)) == 4, "use GPU predictions directly as labels");
    compare(cpu, gpu, scores, soft);
    const auto tie = take(gpu.slice_view(soft, 1, 3, 1));
    compare(cpu, gpu, scores, take(gpu.broadcast_view(tie, scores.layout().shape())));
    const auto labels = take(gpu.from_host<std::int64_t>(matrix(1, 8), std::array<std::int64_t, 8>{-1, 1, -1, 2, -1, 1, -1, 0}));
    compare(cpu, gpu, scores, take(gpu.slice_view(labels, 1, 7, 4, -2)));
}

void test_repeated_counts(const GpuEngine& gpu) {
    // 多个线程组同时命中同一个格子。第二次调用共用输入缓冲区，结果须独立且从零开始。
    constexpr std::size_t n = 4097;
    const auto column = take(gpu.from_host<float>(matrix(3, 1), std::array{0.25f, 0.75f, 0.f}));
    const auto label = take(gpu.from_host<int>(matrix(1, 1), std::array{2}));
    const auto scores = take(gpu.broadcast_view(column, matrix(3, n)));
    const auto labels = take(gpu.broadcast_view(label, matrix(1, n)));
    const auto missed = take(gpu.confusion_matrix(scores, labels));
    const auto matched = take(gpu.confusion_matrix(scores, scores));
    check(read(gpu, missed) == std::vector<std::size_t>{0, 0, 0, 0, 0, 0, 0, n, 0}, "rows are true classes, columns are predictions");
    check(read(gpu, matched) == std::vector<std::size_t>{0, 0, 0, 0, n, 0, 0, 0, 0}, "fresh counts on every call");
}

void test_soft_label_boundary(const CpuEngine& cpu, const GpuEngine& gpu) {
    // 同一个标签跨两列广播，预测最大值分别在第 0、1 行。仅改变预测不能改变标签合法性。
    constexpr std::size_t classes = 51;
    std::array<float, classes * 2> values{};
    values[0] = values[3] = 1.f;
    const auto scores = take(gpu.from_host<float>(matrix(classes, 2), values));
    const auto target = [&](float tail) {
        std::array<float, classes> weights{};
        weights.fill(tail);
        weights[0] = 1.f;
        const auto column = take(gpu.from_host<float>(matrix(classes, 1), weights));
        return take(gpu.broadcast_view(column, scores.layout().shape()));
    };
    constexpr float tail = 2e-8f;
    const auto valid = target(tail);
    compare(cpu, gpu, scores, valid);
    check(take(gpu.count_correct(scores, valid)) == 1, "preserve the mode of a near-boundary distribution");
    const auto invalid = target(std::nextafter(tail, 1.f));
    reject(gpu.count_correct(scores, invalid), Code::invalid_argument);
    reject(gpu.confusion_matrix(scores, invalid), Code::invalid_argument);
}

void test_accuracy(const CpuEngine& cpu, const GpuEngine& gpu) {
    // 前 512 列并列，尾批仅一个样本且预测错误。
    constexpr std::size_t n = 513;
    std::array<float, 2 * n> values{};
    values.fill(-3.f);
    values[n - 1] = -inf;
    auto scores = take(gpu.from_host<float>(matrix(2, n), values));
    std::array<std::uint16_t, n> ids{};
    auto labels = take(gpu.from_host<std::uint16_t>(matrix(1, n), ids));
    compare(cpu, gpu, scores, labels);
    Accuracy<float> metric;
    const auto update = [&](const auto& x, const auto& y) { return metric.update(gpu, x, y); };
    check(for_each_batch(gpu, scores, labels, 256, update).has_value(), "accumulate a short final batch");
    check(take(metric.compute()) == 512. / n && take(metric.forward(gpu, scores, labels)) == 512. / n, "count samples across batches");

    values.back() = nan_value;
    check(gpu.write(scores, values).has_value(), "invalidate the last score");
    reject(gpu.argmax_columns(scores), Code::invalid_argument);
    reject(gpu.confusion_matrix(scores, labels), Code::invalid_argument);
    reject(metric.update(gpu, scores, labels), Code::invalid_argument);
    values.back() = -3.f;
    check(gpu.write(scores, values).has_value(), "restore finite maximum");
    ids.back() = 2;
    check(gpu.write(labels, ids).has_value(), "invalidate the last label");
    reject(gpu.confusion_matrix(scores, labels), Code::invalid_argument);
    reject(metric.update(gpu, scores, labels), Code::invalid_argument);
    reject(metric.update(gpu, take(gpu.zeros<float>(matrix(3, n))), labels), Code::shape_mismatch);
    check(metric.correct() == 512 && metric.total() == n, "forward and failed updates preserve accumulated counts");
    metric.reset();
    reject(metric.compute(), Code::empty_reduction);
}

void test_errors(const CpuEngine& cpu, const GpuEngine& gpu) {
    const auto unit = matrix(1, 1);
    const auto pair = matrix(2, 1);
    const auto x = take(gpu.zeros<float>(pair));
    const auto y = take(gpu.zeros<int>(unit));
    const auto reject_counts = [&](const auto& scores, const auto& target, Code code, std::source_location where = std::source_location::current()) {
        reject(gpu.count_correct(scores, target), code, where);
        reject(gpu.confusion_matrix(scores, target), code, where);
    };
    const auto invalid_scores = [&](const auto& scores, Code code) {
        reject(gpu.argmax_columns(scores), code);
        reject_counts(scores, y, code);
    };
    for (const auto& values : {std::array{nan_value, 0.f}, std::array{0.f, nan_value}, std::array{1.f, inf}, std::array{-inf, -inf}}) {
        invalid_scores(take(gpu.from_host<float>(pair, values)), Code::invalid_argument);
    }
    invalid_scores(take(cpu.zeros<float>(pair)), Code::device_mismatch);
    invalid_scores(take(gpu.zeros<float>(Shape{})), Code::layout_error);
    invalid_scores(take(gpu.zeros<float>(matrix(0, 1))), Code::empty_reduction);
    const auto empty = take(gpu.zeros<float>(matrix(2, 0)));
    const auto predictions = take(gpu.argmax_columns(empty));
    check(predictions.layout().shape() == matrix(1, 0), "empty batch has an empty prediction row");
    reject_counts(empty, take(gpu.zeros<int>(matrix(1, 0))), Code::empty_reduction);
    reject_counts(x, take(cpu.zeros<int>(unit)), Code::device_mismatch);
    reject_counts(x, take(gpu.zeros<int>(pair)), Code::shape_mismatch);
    reject_counts(x, take(gpu.zeros<float>(unit)), Code::shape_mismatch);
    for (const auto& weights : {std::array{1.f, nan_value}, std::array{1.f, -1e-8f}, std::array{1.f, 1.01e-6f},
                                std::array{0.999999f, 1.327894e-8f}}) {
        reject_counts(x, take(gpu.from_host<float>(pair, weights)), Code::invalid_argument);
    }
    compare(cpu, gpu, x, take(gpu.from_host<float>(pair, std::array{1.f, 1e-6f})));
    const auto wide = take(gpu.from_host<std::uint64_t>(unit, std::array<std::uint64_t, 1>{1ULL << 32}));
    reject_counts(x, wide, Code::invalid_argument);
    const auto many = take(gpu.broadcast_view(take(gpu.zeros<float>(unit)), matrix(256, 1)));
    const auto negative = take(gpu.from_host<std::int8_t>(unit, std::array<std::int8_t, 1>{-1}));
    reject_counts(many, negative, Code::invalid_argument);
    compare(cpu, gpu, many, take(gpu.from_host<std::uint8_t>(unit, std::array<std::uint8_t, 1>{255})));

    const auto huge = take(gpu.broadcast_view(take(gpu.zeros<float>(unit)), matrix(1024, 1u << 21)));
    reject(gpu.argmax_columns(huge), Code::size_overflow);
    reject_counts(huge, huge, Code::size_overflow);
    // 46341² 超过 INT32_MAX，得分本身和预测输出仍在索引范围内。
    const auto classes = take(gpu.broadcast_view(take(gpu.zeros<float>(unit)), matrix(46341, 1)));
    reject(gpu.confusion_matrix(classes, y), Code::size_overflow);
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
    test_repeated_counts(*gpu);
    test_soft_label_boundary(cpu, *gpu);
    test_accuracy(cpu, *gpu);
    test_errors(cpu, *gpu);
    std::puts("Metal classification checks passed");
}
