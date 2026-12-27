#include <neuralforge/metrics/accuracy.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <utility>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/data/batch.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/cross_entropy_loss.h>

namespace {
using namespace neuralforge;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result) {
    check(result.has_value(), "expected success");
    return std::move(*result);
}

Shape matrix(std::size_t rows, std::size_t cols) {
    return take(Shape::create({rows, cols}));
}

template<std::size_t N>
std::array<std::size_t, N> read(const CpuEngine& cpu, const Tensor<std::size_t>& tensor) {
    std::array<std::size_t, N> values{};
    check(cpu.read(tensor, values).has_value(), "read classification result");
    return values;
}

template<TrainingValue T>
void test_predictions(const CpuEngine& cpu) {
    const std::array<T, 20> logits{-7, 1, 4, -2, 0,
                                   -3, 4, 4,  0, 1,
                                   -1, 4, 1,  3, 4,
                                   -5, 2, 0,  2, 3};
    const auto scores = take(cpu.from_host<T>(matrix(4, 5), logits));
    const auto predicted = take(cpu.argmax_columns(scores));
    check(predicted.layout().shape() == matrix(1, 5) &&
          read<5>(cpu, predicted) == std::array<std::size_t, 5>{2, 1, 0, 2, 2}, "lowest index wins ties");
    const auto ids = take(cpu.from_host<std::int64_t>(matrix(1, 5), std::array<std::int64_t, 5>{2, 1, 0, 0, 0}));
    const std::array<T, 20> distributions{0, 0.25f, 0.75f, 0,
                                         0,  0.5f,  0.5f, 0,
                                      0.5f,  0.5f,     0, 0,
                                         1,     0,     0, 0,
                                     0.75f, 0.25f,     0, 0};
    const auto rows = take(cpu.from_host<T>(matrix(5, 4), distributions));
    const Accuracy<T> metric;
    const auto verify = [&](const auto& target) {
        check(take(cpu.count_correct(scores, target)) == 3, "correct predictions");
        const auto counts = take(cpu.confusion_matrix(scores, target));
        constexpr std::array<std::size_t, 16> expected{1, 0, 2, 0,
                                                       0, 1, 0, 0,
                                                       0, 0, 1, 0,
                                                       0, 0, 0, 0};
        check(counts.layout().shape() == matrix(4, 4) && read<16>(cpu, counts) == expected,
              "true rows, predicted columns and an absent class");
        static_assert(std::is_same_v<decltype(metric.forward(cpu, scores, target)), EngineResult<double>>);
        check(take(metric.forward(cpu, scores, target)) == 3. / 5, "single-batch accuracy");
    };
    verify(ids);
    verify(take(cpu.transpose_view(rows)));
}

void test_views(const CpuEngine& cpu) {
    const auto s = matrix(3, 3);
    const std::array<float, 9> probabilities{0, 0, 0.75f, 0.5f, 1, 0.25f, 0.5f, 0, 0};
    const auto base = take(cpu.from_host<float>(s, probabilities));
    const auto scores = take(cpu.slice_view(base, 0, 2, 3, -1));
    const auto column = take(cpu.from_host<float>(matrix(3, 1), std::array{0.f, 0.5f, 0.5f}));
    const auto targets = take(cpu.broadcast_view(column, s));
    check(read<3>(cpu, take(cpu.argmax_columns(scores))) == std::array<std::size_t, 3>{0, 1, 2},
          "tie-breaking follows logical class order on a reversed view");
    const auto counts = take(cpu.confusion_matrix(scores, targets));
    check(read<9>(cpu, counts) == std::array<std::size_t, 9>{0, 0, 0, 1, 1, 1, 0, 0, 0}, "broadcast soft labels");
    Accuracy<float> metric;
    check(metric.update(cpu, scores, targets) && take(metric.compute()) == 1. / 3, "accumulate soft targets");
    const auto reversed = take(cpu.from_host<int>(matrix(1, 3), std::array{2, 1, 0}));
    const auto ids = take(cpu.slice_view(reversed, 1, 2, 3, -1));
    check(take(metric.forward(cpu, scores, ids)) == 1. && metric.correct() == 1 && metric.total() == 3,
          "forward reads reversed labels without modifying accumulated counts");
}

void test_accumulation(const CpuEngine& cpu) {
    Accuracy<float> metric;
    const auto empty = [&] {
        const auto value = metric.compute();
        check(!value && value.error().code == EngineErrorCode::empty_reduction &&
              metric.correct() == 0 && metric.total() == 0, "no samples accumulated");
    };
    const auto scores = take(cpu.zeros<float>(matrix(2, 5)));
    const auto labels = take(cpu.from_host<int>(matrix(1, 5), std::array{0, 0, 0, 1, 1}));
    const double whole = take(metric.forward(cpu, scores, labels));
    empty();
    // 前三项全对，尾批两项全错。按批次平均会错误地得到 1/2。
    auto combined = take(cpu.zeros<std::size_t>(matrix(2, 2)));
    auto update = [&](const auto& x, const auto& y) {
        const auto counts = take(cpu.confusion_matrix(x, y));
        check(cpu.add_inplace(combined, counts).has_value(), "merge batch confusion matrices");
        return metric.update(cpu, x, y);
    };
    check(for_each_batch(cpu, scores, labels, 3, update).has_value(), "accumulate batches including the tail");
    check(read<4>(cpu, combined) == read<4>(cpu, take(cpu.confusion_matrix(scores, labels))),
          "batch confusion matrices add up to whole-dataset counts");
    const auto unchanged = [&] {
        check(metric.correct() == 3 && metric.total() == 5 && take(metric.compute()) == whole && whole == 3. / 5,
              "accumulate by sample count");
    };
    unchanged();
    metric.reset();
    const auto merged = [&](const auto& x, const auto& y) {
        return metric.update(take(CrossEntropyLoss<float>{}.forward_backward(cpu, x, y)));
    };
    check(for_each_batch(cpu, scores, labels, 3, merged).has_value(), "reuse correct counts including the tail");
    unchanged();
    const auto impossible = metric.update(ClassificationBatch<float>{0.f, 6, scores});
    check(!impossible && impossible.error().code == EngineErrorCode::invalid_argument, "reject more correct predictions than samples");
    const auto scalar = metric.update(ClassificationBatch<float>{0.f, 0, take(cpu.zeros<float>(Shape{}))});
    check(!scalar && scalar.error().code == EngineErrorCode::layout_error, "reject a non-matrix gradient");
    const auto no_samples = metric.update(ClassificationBatch<float>{0.f, 0, take(cpu.zeros<float>(matrix(2, 0)))});
    check(!no_samples && no_samples.error().code == EngineErrorCode::empty_reduction, "reject an empty gradient");
    unchanged();
    const auto bad = take(cpu.from_host<int>(matrix(1, 5), std::array{0, 0, 0, 0, 2}));
    const auto invalid = metric.update(cpu, scores, bad);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_argument, "reject invalid final label");
    unchanged();
    const auto more_classes = take(cpu.zeros<float>(matrix(3, 5)));
    const auto mismatch = metric.update(cpu, more_classes, labels);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "reject a different class count");
    unchanged();
    metric.reset();
    empty();
    check(metric.update(cpu, more_classes, labels) && take(metric.compute()) == whole, "reset releases class count");
}

void test_invalid_inputs(const CpuEngine& cpu) {
    using Code = EngineErrorCode;
    const auto row = matrix(1, 2);
    const auto scores = take(cpu.zeros<float>(matrix(2, 2)));
    const auto labels = take(cpu.zeros<int>(row));
    Accuracy<float> metric;
    check(metric.update(cpu, scores, labels).has_value(), "initial valid batch");
    const auto reject = [&](const auto& engine, const auto& x, const auto& y, Code code) {
        const auto n = engine.count_correct(x, y);
        const auto cm = engine.confusion_matrix(x, y);
        const auto update = metric.update(engine, x, y);
        check(!n && !cm && !update && n.error().code == code && cm.error().code == code && update.error().code == code,
              "reject invalid batch consistently");
        check(metric.total() == 2 && metric.correct() == 2, "no partial counts on error");
    };
    const auto invalid_scores = [&](const auto& x, Code code) {
        const auto prediction = cpu.argmax_columns(x);
        check(!prediction && prediction.error().code == code, "reject invalid scores");
        if (code == Code::layout_error) {
            check(prediction.error().layout == LayoutError::rank_mismatch, "retain the rank error");
        }
        reject(cpu, x, labels, code);
    };
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    const auto make_scores = [&](float a, float b) {
        return take(cpu.from_host<float>(matrix(2, 2), std::array{1.f, a, 0.f, b}));
    };
    invalid_scores(make_scores(nan, 1), Code::invalid_argument);
    invalid_scores(make_scores(1, nan), Code::invalid_argument);
    invalid_scores(make_scores(1, inf), Code::invalid_argument);
    invalid_scores(make_scores(-inf, -inf), Code::invalid_argument);
    check(read<2>(cpu, take(cpu.argmax_columns(make_scores(-inf, -1)))) == std::array<std::size_t, 2>{0, 1},
          "negative infinity can mask a class");
    invalid_scores(take(cpu.zeros<float>(matrix(0, 2))), Code::empty_reduction);
    invalid_scores(take(cpu.zeros<float>(take(Shape::create({2})))), Code::layout_error);
    const auto empty = take(cpu.zeros<float>(matrix(2, 0)));
    const auto predictions = take(cpu.argmax_columns(empty));
    check(predictions.layout().shape() == matrix(1, 0), "empty batch has an empty prediction row");
    reject(cpu, empty, take(cpu.zeros<int>(matrix(1, 0))), Code::empty_reduction);
    reject(cpu, scores, take(cpu.zeros<int>(matrix(2, 2))), Code::shape_mismatch);
    reject(cpu, scores, take(cpu.from_host<int>(row, std::array{0, -1})), Code::invalid_argument);
    reject(cpu, scores, take(cpu.from_host<float>(matrix(2, 2), std::array{1.f, 0.25f, 0.f, 0.25f})), Code::invalid_argument);
    const auto other = take(CpuEngine::create());
    invalid_scores(take(other.zeros<float>(matrix(2, 2))), Code::device_mismatch);
    reject(cpu, scores, take(other.zeros<int>(row)), Code::device_mismatch);
    auto moved = scores;
    const auto retained = std::move(moved);
    invalid_scores(moved, Code::invalid_tensor);
    auto engine = cpu;
    const auto valid = std::move(engine);
    reject(engine, retained, labels, Code::invalid_engine);
    check(valid.valid(), "engine owner remains valid");
}

void test_overflow(const CpuEngine& cpu) {
    // 使用标量广播构造超大逻辑视图，无需申请对应大小的存储。
    const auto scalar = take(cpu.zeros<float>(Shape{}));
    const auto label = take(cpu.zeros<int>(matrix(1, 1)));
    constexpr auto huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
    const auto cm = cpu.confusion_matrix(take(cpu.broadcast_view(scalar, matrix(huge, 1))), label);
    const auto scores = take(cpu.broadcast_view(scalar, matrix(1, huge)));
    const auto predictions = cpu.argmax_columns(scores);
    check(!cm && !predictions && cm.error().code == EngineErrorCode::size_overflow &&
          predictions.error().code == EngineErrorCode::size_overflow, "check output sizes before visiting scores");

    // 两种规模分别使元素数、字节数溢出。首个标签非法，若校验顺序回退会立即失败，避免遍历超大视图。
    const auto invalid_weight = take(cpu.from_host<float>(Shape{}, std::array{-1.f}));
    constexpr auto byte_overflow = std::size_t{1} << (std::numeric_limits<std::size_t>::digits / 2 - 1);
    for (const auto classes : {huge, byte_overflow}) {
        const auto dims = matrix(classes, 1);
        const auto logits = take(cpu.broadcast_view(scalar, dims));
        const auto probabilities = take(cpu.broadcast_view(invalid_weight, dims));
        const auto result = cpu.confusion_matrix(logits, probabilities);
        check(!result && result.error().code == EngineErrorCode::size_overflow,
              "reject an impossible confusion matrix before scanning broadcast probability labels");
    }

    // 单类且标签全为 0，直接返回全部命中数，避免实际遍历巨大的广播视图。
    struct SingleClassEngine {
        EngineResult<std::size_t> count_correct(const Tensor<float>& input, const Tensor<int>&) const {
            return input.layout().shape().dimensions()[1];
        }
    };
    const auto labels = take(cpu.broadcast_view(label, matrix(1, huge)));
    Accuracy<float> accuracy;
    check(accuracy.update(SingleClassEngine{}, scores, labels).has_value(), "first large batch fits");
    const auto overflow = accuracy.update(SingleClassEngine{}, scores, labels);
    check(!overflow && overflow.error().code == EngineErrorCode::size_overflow &&
          accuracy.correct() == huge && accuracy.total() == huge, "reject overflowing totals without partial updates");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_predictions<f16>(cpu);
    test_predictions<float>(cpu);
    test_predictions<double>(cpu);
    test_views(cpu);
    test_accumulation(cpu);
    test_invalid_inputs(cpu);
    test_overflow(cpu);
}
