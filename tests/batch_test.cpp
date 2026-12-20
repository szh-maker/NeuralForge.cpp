#include <neuralforge/data/batch.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {
using namespace neuralforge;

static_assert(TrainingTarget<float, float> && TrainingTarget<int, float> && TrainingTarget<std::size_t, double>);
static_assert(!TrainingTarget<bool, float> && !TrainingTarget<double, float> && !TrainingTarget<int, int>);
static_assert(BatchCallback<EngineResult<void>(const Tensor<float>&, const Tensor<int>&), float, int>);
static_assert(!BatchCallback<void(const Tensor<float>&, const Tensor<float>&), float>);
static_assert(!BatchCallback<EngineResult<void>(Tensor<float>&, const Tensor<float>&), float>);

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

Shape shape(std::size_t rows, std::size_t cols) {
    return take(Shape::create({rows, cols}));
}

template<std::size_t N>
std::array<float, N> read(const CpuEngine& cpu, const Tensor<float>& tensor) {
    std::array<float, N> values{};
    check(cpu.read(tensor, values).has_value(), "read batch");
    return values;
}

void test_views(const CpuEngine& cpu) {
    auto input = take(cpu.from_host<float>(shape(2, 3), std::array{1.f, 2.f, 3.f, 11.f, 12.f, 13.f}));
    const auto target = take(cpu.from_host<float>(shape(1, 3), std::array{101.f, 102.f, 103.f}));
    const auto x = take(cpu.slice_view(input, 1, 2, 3, -1));
    const auto y = take(cpu.slice_view(target, 1, 2, 3, -1));
    std::optional<Tensor<float>> first;
    std::size_t calls = 0;
    auto visit = [&](const Tensor<float>& xb, const Tensor<float>& yb) -> EngineResult<void> {
        if (++calls == 1) {
            check(xb.layout().shape() == shape(2, 2) && yb.layout().shape() == shape(1, 2), "batch shapes");
            check(!xb.layout().is_contiguous() && read<4>(cpu, xb) == std::array{3.f, 2.f, 13.f, 12.f} &&
                  read<2>(cpu, yb) == std::array{103.f, 102.f}, "reversed samples and labels stay aligned");
            first = xb;
        } else {
            check(xb.layout().shape() == shape(2, 1) && yb.layout().shape() == shape(1, 1), "tail shapes");
            check(read<2>(cpu, xb) == std::array{1.f, 11.f} && read<1>(cpu, yb)[0] == 101.f, "tail values");
        }
        return {};
    };
    check(for_each_batch(cpu, x, y, 2, visit) && calls == 2, "visit each batch once");
    check(cpu.zero_inplace(input) && first && read<4>(cpu, *first) == std::array<float, 4>{},
          "a retained batch shares the input storage");
}

void test_sizes(const CpuEngine& cpu) {
    const auto widths = [&](std::size_t samples, std::size_t batch_size) {
        const auto x = take(cpu.zeros<double>(shape(1, samples)));
        std::vector<std::size_t> result;
        auto status = for_each_batch(cpu, x, x, batch_size, [&](const auto& xb, const auto&) -> EngineResult<void> {
            result.push_back(xb.layout().shape().dimensions()[1]);
            return {};
        });
        check(status.has_value(), "batch traversal");
        return result;
    };
    check(widths(10, 4) == std::vector<std::size_t>{4, 4, 2}, "partial final batch");
    check(widths(4, 2) == std::vector<std::size_t>{2, 2}, "exact division");
    check(widths(3, std::numeric_limits<std::size_t>::max()) == std::vector<std::size_t>{3}, "large batch");
    check(widths(0, 4).empty(), "empty dataset skips callback");
}

void test_errors(const CpuEngine& cpu) {
    const auto x = take(cpu.zeros<float>(shape(2, 4)));
    const auto y = take(cpu.zeros<float>(shape(1, 4)));
    std::size_t calls = 0;
    auto visit = [&](const auto&, const auto&) -> EngineResult<void> {
        if (++calls == 2) {
            return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
        }
        return {};
    };
    const auto zero = for_each_batch(cpu, x, y, 0, visit);
    check(!zero && zero.error().code == EngineErrorCode::invalid_argument, "reject zero batch size");
    const auto short_y = take(cpu.zeros<float>(shape(1, 3)));
    const auto mismatch = for_each_batch(cpu, x, short_y, 2, visit);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "reject missing labels");
    const auto other = take(CpuEngine::create());
    const auto foreign = for_each_batch(cpu, x, take(other.zeros<float>(shape(1, 4))), 2, visit);
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch, "reject foreign labels");
    const auto vector = take(cpu.zeros<float>(take(Shape::create({4}))));
    const auto rank = for_each_batch(cpu, vector, y, 2, visit);
    check(!rank && rank.error().code == EngineErrorCode::layout_error &&
          rank.error().layout == LayoutError::rank_mismatch, "preserve input layout error");
    check(calls == 0, "validate before the first callback");

    const auto failed = for_each_batch(cpu, x, y, 1, visit);
    check(!failed && failed.error().code == EngineErrorCode::empty_reduction && calls == 2,
          "propagate callback error and stop immediately");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_views(cpu);
    test_sizes(cpu);
    test_errors(cpu);
}
