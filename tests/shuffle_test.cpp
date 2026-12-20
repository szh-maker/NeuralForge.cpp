#include <neuralforge/data/shuffle.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {
using namespace neuralforge;
using Dataset = TensorDataset<float>;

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

std::vector<float> read(const CpuEngine& cpu, const Tensor<float>& tensor) {
    std::vector<float> values(tensor.layout().shape().numel());
    check(cpu.read(tensor, values).has_value(), "read tensor");
    return values;
}

void test_epochs(const CpuEngine& cpu, const Dataset& data) {
    const auto inputs = read(cpu, data.inputs());
    const auto targets = read(cpu, data.targets());
    std::mt19937_64 rng(42), replay(42), reference(42);
    for (int epoch = 0; epoch < 3; ++epoch) {
        std::vector<std::size_t> expected(data.size());
        std::iota(expected.begin(), expected.end(), std::size_t{0});
        std::shuffle(expected.begin(), expected.end(), reference);
        const auto indices = take(make_shuffled_indices(data.size(), replay));
        check(indices == expected && replay == reference, "one full permutation per epoch");

        std::vector<std::size_t> widths;
        std::size_t seen = 0;
        auto visit = [&](const auto& xb, const auto& yb) -> EngineResult<void> {
            const auto x = read(cpu, xb);
            const auto y = read(cpu, yb);
            const auto n = y.size();
            check(xb.layout().shape() == take(Shape::create({2, n})) &&
                  yb.layout().shape() == take(Shape::create({1, n})) && seen + n <= indices.size(), "batch shapes");
            widths.push_back(n);
            for (std::size_t j = 0; j < n; ++j) {
                const auto i = indices[seen++];
                check(x[j] == inputs[i] && x[n + j] == inputs[data.size() + i] && y[j] == targets[i],
                      "both features and target follow the same permutation");
            }
            // 通过批次的共享句柄写入，轮末验证原始数据未被修改。
            auto batch_x = xb;
            auto batch_y = yb;
            check(cpu.zero_inplace(batch_x) && cpu.zero_inplace(batch_y), "batch copies are contiguous");
            return {};
        };
        check(for_each_shuffled_batch(cpu, data, 4, rng, visit) && rng == replay, "replay the epoch from its seed");
        check(widths == std::vector<std::size_t>{4, 4, 2} && seen == data.size(), "visit every sample once");
        check(read(cpu, data.inputs()) == inputs && read(cpu, data.targets()) == targets, "preserve source data");
    }
}

void test_boundaries(const CpuEngine& cpu, const Dataset& data) {
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    std::mt19937_64 rng(17);
    const auto initial = rng;
    check(take(make_shuffled_indices(0, rng)).empty(), "empty permutation");
    check(take(make_shuffled_indices(1, rng)) == std::vector<std::size_t>{0}, "singleton permutation");
    const auto overflow = make_shuffled_indices(maximum, rng);
    check(!overflow && overflow.error().code == EngineErrorCode::size_overflow, "reject oversized permutation");
    check(rng == initial, "trivial and invalid permutations preserve the random stream");

    for (const auto n : std::array<std::size_t, 3>{0, 1, data.size()}) {
        const auto subset = take(data.subset(cpu, 0, n));
        std::size_t calls = 0;
        auto visit = [&](const auto& x, const auto& y) -> EngineResult<void> {
            ++calls;
            check(x.layout().shape().dimensions()[1] == n && y.layout().shape().dimensions()[1] == n,
                  "a large batch contains the full subset");
            return {};
        };
        check(for_each_shuffled_batch(cpu, subset, maximum, rng, visit) && calls == (n == 0 ? 0u : 1u),
              "maximum batch size");
        check(n > 1 || rng == initial, "zero or one sample consumes no randomness");
    }
}

void test_errors(const CpuEngine& cpu, const Dataset& data) {
    std::mt19937_64 rng(7);
    const auto initial = rng;
    std::size_t calls = 0;
    auto visit = [&](const auto&, const auto&) -> EngineResult<void> {
        if (++calls == 2) {
            return std::unexpected(EngineError{EngineErrorCode::layout_error, LayoutError::invalid_axis});
        }
        return {};
    };
    auto reject = [&](const CpuEngine& engine, const Dataset& source, std::size_t size, EngineErrorCode code) {
        const auto result = for_each_shuffled_batch(engine, source, size, rng, visit);
        check(!result && result.error().code == code && rng == initial && calls == 0, "validate before shuffling");
    };
    reject(cpu, data, 0, EngineErrorCode::invalid_argument);
    auto other = take(CpuEngine::create());
    const auto foreign = std::move(other);
    reject(foreign, data, 2, EngineErrorCode::device_mismatch);
    reject(foreign, take(data.subset(cpu, 0, 0)), 2, EngineErrorCode::device_mismatch);
    reject(other, data, 2, EngineErrorCode::invalid_engine);
    auto copy = data;
    const auto moved = std::move(copy);
    reject(cpu, copy, 2, EngineErrorCode::invalid_tensor);

    const auto failed = for_each_shuffled_batch(cpu, moved, 4, rng, visit);
    check(!failed && failed.error().code == EngineErrorCode::layout_error &&
          failed.error().layout == LayoutError::invalid_axis && calls == 2, "stop and preserve callback error");
    auto replay = initial;
    check(make_shuffled_indices(moved.size(), replay) && rng == replay, "callback failure keeps the epoch permutation consumed");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    std::array<float, 20> inputs{};
    std::array<float, 10> targets{};
    std::iota(inputs.begin(), inputs.end(), 0.f);
    std::iota(targets.begin(), targets.end(), 100.f);
    const auto x = take(cpu.from_host<float>(take(Shape::create({2, 10})), inputs));
    const auto y = take(cpu.from_host<float>(take(Shape::create({1, 10})), targets));
    const auto data = take(Dataset::create(cpu, x, y));
    test_epochs(cpu, data);
    test_boundaries(cpu, data);
    test_errors(cpu, data);
}
