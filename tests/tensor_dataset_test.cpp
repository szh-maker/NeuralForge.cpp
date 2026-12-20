#include <neuralforge/data/tensor_dataset.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <type_traits>
#include <utility>

#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/data/batch.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {
using namespace neuralforge;
using Dataset = TensorDataset<float>;

template<typename D>
concept CanBorrowInputs = requires { std::declval<D>().inputs(); };

template<typename D>
concept CanBorrowTargets = requires { std::declval<D>().targets(); };

static_assert(std::is_same_v<decltype(std::declval<Dataset&>().inputs()), const Tensor<float>&>);
static_assert(std::is_same_v<decltype(std::declval<Dataset&>().targets()), const Tensor<float>&>);
static_assert(!CanBorrowInputs<Dataset&&> && !CanBorrowInputs<const Dataset&&>);
static_assert(!CanBorrowTargets<Dataset&&> && !CanBorrowTargets<const Dataset&&>);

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
    check(cpu.read(tensor, values).has_value(), "read dataset");
    return values;
}

void test_subsets(const CpuEngine& cpu) {
    auto x = take(cpu.from_host<float>(shape(2, 4), std::array{1.f, 2.f, 3.f, 4.f, 11.f, 12.f, 13.f, 14.f}));
    auto y = take(cpu.from_host<float>(shape(1, 4), std::array{21.f, 22.f, 23.f, 24.f}));
    const auto data = take(Dataset::create(cpu, x, y));
    const auto tail = take(data.subset(cpu, 1, 3));
    check(data.size() == 4 && !data.empty() && tail.size() == 3, "size counts sample columns");
    check(tail.inputs().layout().shape() == shape(2, 3) && tail.targets().layout().shape() == shape(1, 3),
          "subsets preserve feature counts");

    std::size_t calls = 0;
    auto result = for_each_batch(cpu, tail, 2, [&](const auto& xb, const auto& yb) -> EngineResult<void> {
        if (++calls == 1) {
            check(read<4>(cpu, xb) == std::array{2.f, 3.f, 12.f, 13.f} &&
                  read<2>(cpu, yb) == std::array{22.f, 23.f}, "batch starts at the subset offset");
        } else {
            check(read<2>(cpu, xb) == std::array{4.f, 14.f} && read<1>(cpu, yb)[0] == 24.f, "subset tail");
        }
        return {};
    });
    check(result && calls == 2, "visit only the selected samples");

    const auto one = take(tail.subset(cpu, 1, 1));
    check(read<2>(cpu, one.inputs()) == std::array{3.f, 13.f} && read<1>(cpu, one.targets())[0] == 23.f,
          "nested indices are relative to the subset");
    check(cpu.zero_inplace(x) && cpu.zero_inplace(y) && read<2>(cpu, one.inputs()) == std::array<float, 2>{} &&
          read<1>(cpu, one.targets())[0] == 0.f, "both views share the original storage");
}

void test_gather(const CpuEngine& cpu) {
    // Each row of the source holds a sample. Transpose and then skip the first sample.
    auto rows = take(cpu.from_host<float>(shape(4, 2), std::array{1.f, 11.f, 2.f, 12.f, 3.f, 13.f, 4.f, 14.f}));
    auto labels = take(cpu.from_host<float>(shape(1, 4), std::array{21.f, 22.f, 23.f, 24.f}));
    const auto data = take(Dataset::create(cpu, take(cpu.transpose_view(rows)), labels));
    const auto tail = take(data.subset(cpu, 1, 3));
    const auto selected = take(tail.gather(cpu, std::array<std::size_t, 4>{2, 0, 2, 1}));
    check(selected.size() == 4 && selected.inputs().layout().is_contiguous() &&
          selected.targets().layout().is_contiguous(), "gather packs both tensors");
    check(cpu.zero_inplace(rows) && cpu.zero_inplace(labels), "clear original samples");
    check(read<8>(cpu, selected.inputs()) == std::array{4.f, 2.f, 4.f, 3.f, 14.f, 12.f, 14.f, 13.f} &&
          read<4>(cpu, selected.targets()) == std::array{24.f, 22.f, 24.f, 23.f},
          "gather keeps independent, aligned copies in subset-relative order");

    const auto empty = take(tail.gather(cpu, {}));
    check(empty.empty() && empty.inputs().layout().shape() == shape(2, 0) &&
          empty.targets().layout().shape() == shape(1, 0), "empty gather preserves both feature counts");
    const auto invalid = tail.gather(cpu, std::array<std::size_t, 1>{3});
    check(!invalid && invalid.error().code == EngineErrorCode::layout_error &&
          invalid.error().layout == LayoutError::index_out_of_bounds, "indices are bounded by the subset");
}

void test_assignment(const CpuEngine& cpu) {
    const auto x = take(cpu.from_host<float>(shape(1, 2), std::array{1.f, 2.f}));
    const auto y = take(cpu.from_host<float>(shape(1, 2), std::array{3.f, 4.f}));
    const auto data = take(Dataset::create(cpu, x, y));
    auto copy = data;
    auto assigned = take(data.subset(cpu, 0, 1));
    assigned = copy;
    check(assigned.size() == 2 && read<2>(cpu, assigned.targets()) == std::array{3.f, 4.f}, "copy assignment");
    auto moved = std::move(copy);
    check(copy.size() == 0 && copy.empty() && moved.size() == 2, "move construction");
    const auto invalid = copy.subset(cpu, 0, 0);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_tensor, "reject a moved-from dataset");
    auto last = take(moved.subset(cpu, 1, 1));
    assigned = std::move(last);
    check(last.empty() && last.size() == 0 && assigned.size() == 1 && read<1>(cpu, assigned.inputs())[0] == 2.f &&
          read<1>(cpu, assigned.targets())[0] == 4.f, "move assignment transfers both tensors");
}

void test_validation(const CpuEngine& cpu) {
    const auto x = take(cpu.zeros<float>(shape(2, 3)));
    const auto y = take(cpu.zeros<float>(shape(1, 3)));
    const auto other = take(CpuEngine::create());
    const auto foreign = take(other.zeros<float>(shape(1, 3)));
    const auto flat = take(cpu.zeros<float>(take(Shape::create({3}))));
    const auto reject = [](const EngineResult<Dataset>& result, EngineErrorCode code, const char* name) {
        check(!result && result.error().code == code, name);
    };
    reject(Dataset::create(cpu, flat, y), EngineErrorCode::layout_error, "reject vector inputs");
    reject(Dataset::create(cpu, x, flat), EngineErrorCode::layout_error, "reject vector targets");
    reject(Dataset::create(cpu, foreign, y), EngineErrorCode::device_mismatch, "reject foreign inputs");
    reject(Dataset::create(cpu, x, foreign), EngineErrorCode::device_mismatch, "reject foreign targets");
    const auto short_y = take(cpu.zeros<float>(shape(1, 2)));
    reject(Dataset::create(cpu, x, short_y), EngineErrorCode::shape_mismatch, "reject unequal sample counts");

    const auto data = take(Dataset::create(cpu, x, y));
    reject(data.subset(other, 0, 1), EngineErrorCode::device_mismatch, "reject foreign subset engine");
    reject(data.gather(other, {}), EngineErrorCode::device_mismatch, "reject foreign gather engine");
    const auto empty = take(data.subset(cpu, data.size(), 0));
    check(empty.empty() && empty.size() == 0 && empty.inputs().layout().shape() == shape(2, 0) &&
          empty.targets().layout().shape() == shape(1, 0), "empty subset at the end");
    const auto rebuilt = take(Dataset::create(cpu, empty.inputs(), empty.targets()));
    const auto status = for_each_batch(cpu, rebuilt, 1, [](const auto&, const auto&) -> EngineResult<void> {
        check(false, "an empty dataset must skip the callback");
        return {};
    });
    check(rebuilt.empty() && status, "traverse an empty dataset");
    const auto out_of_bounds = [&](std::size_t start, std::size_t count) {
        const auto result = data.subset(cpu, start, count);
        reject(result, EngineErrorCode::layout_error, "reject invalid subset range");
        check(result.error().layout == LayoutError::slice_out_of_bounds, "preserve subset bounds error");
    };
    out_of_bounds(4, 0);
    out_of_bounds(2, 2);
    out_of_bounds(1, std::numeric_limits<std::size_t>::max());
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_subsets(cpu);
    test_gather(cpu);
    test_assignment(cpu);
    test_validation(cpu);
}
