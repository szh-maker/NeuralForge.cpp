#include <neuralforge/nn/cross_entropy_loss.h>

#include <array>
#include <cmath>
#include <concepts>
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
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {
using namespace neuralforge;

template<typename T, typename U>
concept AcceptsTarget = requires(const CrossEntropyLoss<T>& loss, const CpuEngine& cpu, const Tensor<T>& x, const Tensor<U>& y) {
    { loss.forward(cpu, x, y) } -> std::same_as<EngineResult<accumulator_t<T>>>;
    { loss.backward(cpu, x, y) } -> std::same_as<EngineResult<Tensor<T>>>;
    { loss.forward_backward(cpu, x, y) } -> std::same_as<EngineResult<ClassificationBatch<T>>>;
};

static_assert(std::is_empty_v<CrossEntropyLoss<float>>);
static_assert(AcceptsTarget<f16, int> && AcceptsTarget<double, std::int64_t> && AcceptsTarget<float, float>);
static_assert(!AcceptsTarget<float, bool> && !AcceptsTarget<float, double>);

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

template<std::size_t N, TrainingValue T>
std::array<T, N> read(const CpuEngine& cpu, const Tensor<T>& tensor) {
    std::array<T, N> values{};
    check(cpu.read(tensor, values).has_value(), "read gradient");
    return values;
}

// 仅整数标签提供融合原语，软标签走同一引擎的分步路径。
struct BatchProbe {
    const CpuEngine& cpu;
    mutable std::size_t fused = 0;
    mutable std::size_t separate = 0;
    bool fail = false;

    EngineResult<ClassificationBatch<float>> log_softmax_batch(const Tensor<float>& x, const Tensor<int>& y, std::size_t divisor) const;
    auto negative_log_softmax_sum(const Tensor<float>& x, const auto& y, std::size_t divisor) const;
    auto normalized_exp_difference(const Tensor<float>& x, const auto& y, std::size_t divisor) const;
    auto count_correct(const Tensor<float>& x, const auto& y) const;
};

EngineResult<ClassificationBatch<float>> BatchProbe::log_softmax_batch(const Tensor<float>& x, const Tensor<int>& y, std::size_t divisor) const {
    ++fused;
    check(divisor == x.layout().shape().dimensions()[1], "pass the sample count to the batch kernel");
    if (fail) {
        return std::unexpected(EngineError{EngineErrorCode::execution_failure});
    }
    return CrossEntropyLoss<float>{}.forward_backward(cpu, x, y);
}

auto BatchProbe::negative_log_softmax_sum(const Tensor<float>& x, const auto& y, std::size_t divisor) const {
    ++separate;
    return cpu.negative_log_softmax_sum(x, y, divisor);
}

auto BatchProbe::normalized_exp_difference(const Tensor<float>& x, const auto& y, std::size_t divisor) const {
    ++separate;
    return cpu.normalized_exp_difference(x, y, divisor);
}

auto BatchProbe::count_correct(const Tensor<float>& x, const auto& y) const {
    ++separate;
    return cpu.count_correct(x, y);
}

void test_batch_dispatch(const CpuEngine& cpu) {
    const CrossEntropyLoss<float> loss;
    const auto scores = take(cpu.zeros<float>(matrix(2, 3)));
    const auto labels = take(cpu.from_host<int>(matrix(1, 3), std::array{0, 1, 0}));
    BatchProbe engine{cpu};
    const auto batch = take(loss.forward_backward(engine, scores, labels));
    check(engine.fused == 1 && engine.separate == 0, "prefer one fused call");
    check(batch.correct == 2 && batch.loss == take(loss.forward(cpu, scores, labels)) &&
          read<6>(cpu, batch.gradient) == read<6>(cpu, take(loss.backward(cpu, scores, labels))), "mean loss and gradient, raw count");

    engine.fail = true;
    const auto failure = loss.forward_backward(engine, scores, labels);
    check(!failure && failure.error().code == EngineErrorCode::execution_failure && engine.fused == 2 && engine.separate == 0,
          "a failed batch kernel is never retried");
    const auto soft = take(cpu.from_host<float>(matrix(2, 3), std::array{0.5f, 0.25f, 1.f, 0.5f, 0.75f, 0.f}));
    const auto fallback = take(loss.forward_backward(engine, scores, soft));
    check(engine.fused == 2 && engine.separate == 3, "choose batch support per label type");
    check(fallback.correct == 2 && fallback.loss == take(loss.forward(cpu, scores, soft)) &&
          read<6>(cpu, fallback.gradient) == read<6>(cpu, take(loss.backward(cpu, scores, soft))), "soft labels and first-row ties");
    const auto empty = take(cpu.zeros<float>(matrix(2, 0)));
    const auto rejected = loss.forward_backward(engine, empty, labels);
    check(!rejected && rejected.error().code == EngineErrorCode::empty_reduction && engine.fused == 2 && engine.separate == 3,
          "validate the batch size before dispatch");
}

void test_targets(const CpuEngine& cpu) {
    const CrossEntropyLoss<double> loss;
    const auto s = matrix(3, 2);
    // 反转样本顺序后，两列概率分别为 (1/2, 1/4, 1/4) 和 (1/6, 1/2, 1/3)。
    const std::array base{0., std::log(2.), std::log(3.), 0., std::log(2.), 0.};
    const auto x = take(cpu.slice_view(take(cpu.from_host<double>(s, base)), 1, 1, 2, -1));
    const auto ids = take(cpu.from_host<std::int64_t>(matrix(1, 2), std::array<std::int64_t, 2>{2, 0}));
    const auto rows = take(cpu.from_host<double>(matrix(2, 3), std::array<double, 6>{1, 0, 0, 0, 0, 1}));
    const auto verify = [&](const auto& target) {
        auto dx = take(loss.backward(cpu, x, target));
        check(dx.layout().shape() == s && dx.layout().is_contiguous(), "gradient has the logits shape");
        const auto g = read<6>(cpu, dx);
        const auto batch = take(loss.forward_backward(cpu, x, target));
        check(batch.correct == 1 && batch.loss == take(loss.forward(cpu, x, target)) && read<6>(cpu, batch.gradient) == g,
              "batch results match separate reductions on strided views");
        constexpr std::array expected{-0.25, 1. / 12, 0.125, 0.25, 0.125, -1. / 3};
        for (std::size_t i = 0; i < g.size(); ++i) {
            check(std::abs(g[i] - expected[i]) < 1e-14, "divide gradients by the number of samples");
        }
        check(cpu.zero_inplace(dx) && std::abs(take(loss.forward(cpu, x, target)) - std::log(6.) / 2) < 1e-14,
              "independent gradients and mean negative log probability");
    };
    verify(take(cpu.slice_view(ids, 1, 1, 2, -1)));
    verify(take(cpu.transpose_view(rows)));
}

void test_gradient(const CpuEngine& cpu) {
    const CrossEntropyLoss<double> loss;
    const auto s = matrix(3, 2);
    constexpr std::array logits{0.1, -1.5, 2., 0., -0.75, 1.};
    const auto x = take(cpu.from_host<double>(s, logits));
    const auto verify = [&](const auto& targets) {
        const auto g = read<6>(cpu, take(loss.backward(cpu, x, targets)));
        const auto objective = [&](std::size_t i, double delta) {
            auto values = logits;
            values[i] += delta;
            return take(loss.forward(cpu, take(cpu.from_host<double>(s, values)), targets));
        };
        constexpr double h = 1e-5;
        for (std::size_t i = 0; i < g.size(); ++i) {
            const double numerical = (objective(i, h) - objective(i, -h)) / (2 * h);
            check(std::abs(numerical - g[i]) < 1e-8, "cross entropy finite differences");
        }
    };
    verify(take(cpu.from_host<int>(matrix(1, 2), std::array{1, 2})));
    const auto column = take(cpu.from_host<double>(matrix(3, 1), std::array{0.25, 0.5, 0.25}));
    const auto soft = take(cpu.broadcast_view(column, s));
    verify(soft);
    const auto zeros = take(cpu.zeros<double>(s));
    const auto g = read<6>(cpu, take(loss.backward(cpu, zeros, soft)));
    check(std::abs(take(loss.forward(cpu, zeros, soft)) - std::log(3.)) < 1e-14 &&
          std::abs(g[0] - 1. / 24) < 1e-14 && std::abs(g[3] + 1. / 12) < 1e-14, "fractional target mass");
}

void test_precision(const CpuEngine& cpu) {
    const CrossEntropyLoss<float> loss;
    constexpr float big = std::numeric_limits<float>::max();
    const auto x = take(cpu.from_host<float>(matrix(2, 2), std::array{big, -big, big, -big}));
    const auto ids = take(cpu.from_host<std::size_t>(matrix(1, 2), std::array<std::size_t, 2>{0, 1}));
    check(std::abs(take(loss.forward(cpu, x, ids)) - std::log(2.f)) < 1e-6f, "huge equal logits retain log(2)");
    check(read<4>(cpu, take(loss.backward(cpu, x, ids))) == std::array{-0.25f, 0.25f, 0.25f, -0.25f},
          "independent shifts leave probabilities unchanged");

    const CrossEntropyLoss<f16> half;
    const auto label = take(cpu.zeros<int>(matrix(1, 1)));
    const auto pair = matrix(2, 1);
    const auto far = take(cpu.from_host<f16>(pair, std::array<f16, 2>{-40000, 40000}));
    check(take(half.forward(cpu, far, label)) == 80000.f, "promote logits before subtraction");
    const auto result = take(half.forward_backward(cpu, far, label));
    check(result.loss == 80000.f && result.correct == 0 && read<2>(cpu, result.gradient) == std::array<f16, 2>{-1, 1},
          "batch loss preserves the accumulator type");
    const auto close = take(cpu.from_host<f16>(pair, std::array<f16, 2>{0, -9}));
    const auto g = read<2>(cpu, take(half.backward(cpu, close, label)));
    const float small = 1.f / (1.f + std::exp(9.f));
    check(g[0] == f16{-small} && g[1] == f16{small}, "subtract the target before rounding probabilities to f16");
}

void test_extreme_scores(const CpuEngine& cpu) {
    const CrossEntropyLoss<double> loss;
    const auto s = matrix(2, 1);
    const auto x = take(cpu.from_host<double>(s, std::array{0., -40.}));
    const auto verify = [&](const auto& target) {
        const auto g = read<2>(cpu, take(loss.backward(cpu, x, target)));
        const double tail = std::exp(-40.);
        check(std::abs(take(loss.forward(cpu, x, target)) / std::log1p(tail) - 1) < 1e-14,
              "retain the loss below machine epsilon");
        check(std::abs(g[0] / tail + 1) < 1e-14 && std::abs(g[1] / tail - 1) < 1e-14,
              "retain the gradient for a confident correct prediction");
    };
    verify(take(cpu.zeros<int>(matrix(1, 1))));
    verify(take(cpu.from_host<double>(s, std::array{1., 0.})));

    constexpr double max = std::numeric_limits<double>::max();
    const auto far = take(cpu.from_host<double>(matrix(2, 2), std::array{max, max, -max, 0.}));
    const auto labels = take(cpu.from_host<int>(matrix(1, 2), std::array{1, 0}));
    check(take(loss.forward(cpu, far, labels)) == max, "finite average for an overflowing logit difference");
    const auto large = take(cpu.from_host<double>(matrix(2, 3), std::array{0., 0., 0., max, max, max}));
    const auto first = take(cpu.zeros<int>(matrix(1, 3)));
    check(take(loss.forward(cpu, large, first)) == max, "an average at the largest finite value stays finite");
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    const auto batch = matrix(2, 2);
    const auto weights = take(cpu.from_host<double>(batch, std::array{1., 1., tiny, 0.}));
    const auto extreme = take(cpu.from_host<double>(batch, std::array{0., 0., -1e308, -1e308}));
    check(take(loss.forward(cpu, extreme, weights)) == (1e308 * tiny) / 2,
          "a large finite gap times a tiny weight survives averaging");
    const auto opposite = take(cpu.from_host<double>(batch, std::array{max, 0., -max, -max}));
    check(take(loss.forward(cpu, opposite, weights)) == max * tiny,
          "weight finite logits before an overflowing subtraction");
    const auto invalid = take(cpu.from_host<double>(matrix(3, 1), std::array{max, -max, std::numeric_limits<double>::quiet_NaN()}));
    const auto id = take(cpu.from_host<int>(matrix(1, 1), std::array{1}));
    check(std::isnan(take(loss.forward(cpu, invalid, id))), "overflow handling preserves a NaN in another class");
}

void test_many_classes(const CpuEngine& cpu) {
    constexpr std::size_t classes = 100000;
    const CrossEntropyLoss<double> loss;
    const auto s = matrix(classes, 1);
    const auto x = take(cpu.zeros<double>(s));
    const auto unit = take(cpu.from_host<double>(matrix(1, 1), std::array{1. / classes}));
    const auto uniform = take(cpu.broadcast_view(unit, s));
    const auto value = take(loss.forward(cpu, x, uniform));
    check(std::abs(value - std::log(classes)) < 1e-12, "uniform distribution across many classes");
    const auto grad = take(loss.backward(cpu, x, uniform));
    const auto first = take(cpu.slice_view(grad, 0, 0, 1));
    check(std::abs(read<1>(cpu, first)[0]) < 1e-18, "uniform probabilities match the targets");
}

void test_engine_reduction(const CpuEngine& cpu) {
    const auto s = matrix(2, 2);
    const auto x = take(cpu.zeros<float>(s));
    const auto ids = take(cpu.from_host<int>(matrix(1, 2), std::array{0, 1}));
    check(std::abs(take(cpu.negative_log_softmax_sum(x, ids)) - 2 * std::log(2.f)) < 1e-6f,
          "default reduction is a sum");
    check(read<4>(cpu, take(cpu.normalized_exp_difference(x, ids))) == std::array{-0.5f, 0.5f, 0.5f, -0.5f},
          "default divisor leaves the unscaled gradient");
    const auto value = cpu.negative_log_softmax_sum(x, ids, 0);
    const auto dx = cpu.normalized_exp_difference(x, ids, 0);
    check(!value && !dx && value.error().code == EngineErrorCode::empty_reduction && dx.error().code == value.error().code,
          "reject a zero divisor");

    // 两个 f16 标签的和与 1 有舍入差。反向须保留与前向一致的实际权重。
    const auto pair = matrix(2, 1);
    const auto zero = take(cpu.zeros<f16>(pair));
    const std::array<f16, 2> weights{0.8f, 0.2f};
    const auto soft = take(cpu.from_host<f16>(pair, weights));
    const auto mass = static_cast<float>(weights[0]) + static_cast<float>(weights[1]);
    const auto g = read<2>(cpu, take(cpu.normalized_exp_difference(zero, soft)));
    check(std::abs(take(cpu.negative_log_softmax_sum(zero, soft)) - mass * std::log(2.f)) < 1e-6f &&
          g[0] == f16{mass / 2 - static_cast<float>(weights[0])} && g[0] == -g[1],
          "preserve rounded label weights in the loss and its derivative");
}

void test_nonfinite(const CpuEngine& cpu) {
    const CrossEntropyLoss<float> loss;
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    const auto s = matrix(2, 1);
    const auto masked = take(cpu.from_host<float>(s, std::array{0.f, -inf}));
    const auto hard = take(cpu.from_host<float>(s, std::array{1.f, 0.f}));
    const auto soft = take(cpu.from_host<float>(s, std::array{0.75f, 0.25f}));
    check(take(loss.forward(cpu, masked, hard)) == 0 && take(loss.forward(cpu, masked, soft)) == inf,
          "only positive target mass at negative infinity gives infinite loss");
    check(read<2>(cpu, take(loss.backward(cpu, masked, soft))) == std::array{0.25f, -0.25f}, "masked gradient");
    const auto batch = take(loss.forward_backward(cpu, masked, soft));
    check(batch.loss == inf && batch.correct == 1 && read<2>(cpu, batch.gradient) == std::array{0.25f, -0.25f},
          "a finite maximum allows a masked score even when the loss is infinite");
    const std::array logits{nan, inf, -inf, 0.f, 1.f, 1.f, -inf, 0.f};
    const auto x = take(cpu.from_host<float>(matrix(2, 4), logits));
    const auto ids = take(cpu.zeros<int>(matrix(1, 4)));
    check(std::isnan(take(loss.forward(cpu, x, ids))), "invalid logits propagate to the mean");
    const auto g = read<8>(cpu, take(loss.backward(cpu, x, ids)));
    for (std::size_t i = 0; i < 3; ++i) {
        check(std::isnan(g[i]) && std::isnan(g[i + 4]), "invalid logits affect the entire column");
        const auto scores = take(cpu.slice_view(x, 1, i, 1));
        const auto target = take(cpu.slice_view(ids, 1, i, 1));
        const auto invalid = loss.forward_backward(cpu, scores, target);
        check(!invalid && invalid.error().code == EngineErrorCode::invalid_argument, "batch rejects unclassifiable scores");
    }
    check(g[3] == -0.125f && g[7] == 0.125f, "other columns retain finite gradients");
}

void test_gradient_size(const CpuEngine& cpu) {
    const CrossEntropyLoss<float> loss;
    // 首个标签故意非法，若退回到先扫描标签的顺序，测试会立即失败。
    const auto scalar = take(cpu.from_host<float>(Shape{}, std::array{-1.f}));
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    const auto tall = take(cpu.broadcast_view(scalar, matrix(max / sizeof(double) + 1, 1)));
    const auto workspace = loss.backward(cpu, tall, tall);
    const auto training = loss.forward_backward(cpu, tall, tall);
    check(!workspace && workspace.error().code == EngineErrorCode::size_overflow && !training && training.error().code == workspace.error().code,
          "check the column workspace before scanning broadcast probability labels");

    const auto batch = matrix(1, max / sizeof(float) + 1);
    const auto wide = take(cpu.broadcast_view(scalar, batch));
    const auto label = take(cpu.from_host<int>(Shape{}, std::array{-1}));
    const auto output = loss.backward(cpu, wide, take(cpu.broadcast_view(label, batch)));
    check(!output && output.error().code == EngineErrorCode::size_overflow,
          "check the full gradient size before scanning broadcast class indices");
}

void test_errors(const CpuEngine& cpu) {
    const CrossEntropyLoss<float> loss;
    const auto reject = [&](const auto& x, const auto& targets, EngineErrorCode code) {
        const auto value = loss.forward(cpu, x, targets);
        const auto grad = loss.backward(cpu, x, targets);
        const auto batch = loss.forward_backward(cpu, x, targets);
        check(!value && !grad && !batch && value.error().code == code && grad.error().code == code && batch.error().code == code,
              "reject invalid input");
        if (code == EngineErrorCode::layout_error) {
            check(value.error().layout == LayoutError::rank_mismatch && grad.error().layout == value.error().layout &&
                  batch.error().layout == value.error().layout,
                  "preserve rank mismatch");
        }
    };
    const auto s = matrix(2, 2);
    const auto row = matrix(1, 2);
    const auto x = take(cpu.zeros<float>(s));
    const auto ids = take(cpu.zeros<int>(row));
    for (const int label : {-1, 2}) {
        reject(x, take(cpu.from_host<int>(row, std::array{0, label})), EngineErrorCode::invalid_argument);
    }
    constexpr std::array<std::size_t, 2> huge{0, std::numeric_limits<std::size_t>::max()};
    reject(x, take(cpu.from_host<std::size_t>(row, huge)), EngineErrorCode::invalid_argument);
    const auto invalid = [&](float a, float b) {
        reject(x, take(cpu.from_host<float>(s, std::array{1.f, a, 0.f, b})), EngineErrorCode::invalid_argument);
    };
    invalid(std::numeric_limits<float>::quiet_NaN(), 0);
    invalid(-1e-8f, 1);
    invalid(1.25f, 0);
    invalid(0.25f, 0.5f);
    for (const auto& shape : {matrix(0, 2), matrix(2, 0), matrix(0, 0)}) {
        const auto empty = take(cpu.zeros<float>(shape));
        reject(empty, empty, EngineErrorCode::empty_reduction);
        reject(empty, take(cpu.zeros<int>(matrix(1, shape.dimensions()[1]))), EngineErrorCode::empty_reduction);
    }
    reject(x, take(cpu.zeros<int>(s)), EngineErrorCode::shape_mismatch);
    reject(x, take(cpu.zeros<float>(row)), EngineErrorCode::shape_mismatch);
    reject(x, take(cpu.zeros<int>(matrix(1, 1))), EngineErrorCode::shape_mismatch);
    const auto flat = take(Shape::create({2}));
    reject(take(cpu.zeros<float>(flat)), ids, EngineErrorCode::layout_error);
    reject(x, take(cpu.zeros<int>(flat)), EngineErrorCode::layout_error);
    const auto other = take(CpuEngine::create());
    reject(take(other.zeros<float>(s)), ids, EngineErrorCode::device_mismatch);
    reject(x, take(other.zeros<int>(row)), EngineErrorCode::device_mismatch);
    reject(x, take(other.zeros<float>(s)), EngineErrorCode::device_mismatch);
    auto moved_x = x;
    auto moved_y = ids;
    const auto retained_x = std::move(moved_x);
    const auto retained_y = std::move(moved_y);
    reject(moved_x, retained_y, EngineErrorCode::invalid_tensor);
    reject(retained_x, moved_y, EngineErrorCode::invalid_tensor);
    auto moved_cpu = cpu;
    const auto valid = std::move(moved_cpu);
    const auto value = loss.forward(moved_cpu, x, ids);
    const auto grad = loss.backward(moved_cpu, x, ids);
    const auto batch = loss.forward_backward(moved_cpu, x, ids);
    check(valid.valid() && !value && !grad && !batch && value.error().code == EngineErrorCode::invalid_engine &&
          grad.error().code == value.error().code && batch.error().code == value.error().code, "reject a moved-from engine");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_batch_dispatch(cpu);
    test_targets(cpu);
    test_gradient(cpu);
    test_precision(cpu);
    test_extreme_scores(cpu);
    test_many_classes(cpu);
    test_engine_reduction(cpu);
    test_nonfinite(cpu);
    test_gradient_size(cpu);
    test_errors(cpu);
}
