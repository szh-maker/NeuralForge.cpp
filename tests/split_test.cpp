#include <neuralforge/data/split.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/data/batch.h>
#include <neuralforge/data/shuffle.h>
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

template<typename T>
std::vector<T> read(const CpuEngine& cpu, const Tensor<T>& tensor) {
    std::vector<T> values(tensor.layout().shape().numel());
    check(cpu.read(tensor, values).has_value(), "read split");
    return values;
}

void test_split(const CpuEngine& cpu) {
    const std::array<float, 16> inputs{0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17};
    const std::array<float, 8> targets{100, 101, 102, 103, 104, 105, 106, 107};
    auto x = take(cpu.from_host<float>(take(Shape::create({2, 8})), inputs));
    auto y = take(cpu.from_host<float>(take(Shape::create({1, 8})), targets));
    const auto source = take(Dataset::create(cpu, x, y));
    const auto subset = take(source.subset(cpu, 1, 6));
    check(!subset.inputs().layout().is_contiguous(), "strided subset with nonzero offset");

    std::mt19937_64 rng(42), replay(42), reference(42);
    std::vector<std::size_t> order{1, 2, 3, 4, 5, 6};
    std::shuffle(order.begin(), order.end(), reference);
    const auto [train, test] = take(train_test_split(cpu, subset, 2, rng));
    const auto [same_train, same_test] = take(train_test_split(cpu, subset, 2, replay));
    check(train.size() == 4 && test.size() == 2 && rng == replay && rng == reference, "one permutation per split");
    check(std::ranges::equal(read(cpu, x), inputs) && std::ranges::equal(read(cpu, y), targets), "source is unchanged");
    check(cpu.zero_inplace(x) && cpu.zero_inplace(y), "overwrite original storage");
    auto verify = [&](const Dataset& part, const Dataset& repeated, std::size_t start) {
        const auto features = read(cpu, part.inputs());
        const auto labels = read(cpu, part.targets());
        check(part.inputs().layout().is_contiguous() && part.targets().layout().is_contiguous(), "packed split");
        check(features.size() == 2 * part.size() && labels.size() == part.size(), "preserve feature counts");
        check(features == read(cpu, repeated.inputs()) && labels == read(cpu, repeated.targets()), "seed replay");
        for (std::size_t i = 0; i < part.size(); ++i) {
            const auto id = static_cast<float>(order[start + i]);
            check(features[i] == id && features[part.size() + i] == id + 10 && labels[i] == id + 100,
                  "independent copies follow the same permutation for inputs and labels");
        }
    };
    verify(train, same_train, 0);
    verify(test, same_test, train.size());

    const auto expected = read(cpu, train.targets());
    std::vector<float> visited;
    auto visit = [&](const auto&, const auto& labels) -> EngineResult<void> {
        const auto batch = read(cpu, labels);
        visited.insert(visited.end(), batch.begin(), batch.end());
        return {};
    };
    std::mt19937_64 shuffle_rng(17);
    check(for_each_shuffled_batch(cpu, train, 3, shuffle_rng, visit) && std::ranges::is_permutation(visited, expected),
          "the training epoch visits only training samples, exactly once");
    auto train_inputs = train.inputs();
    auto train_targets = train.targets();
    check(cpu.zero_inplace(train_inputs) && cpu.zero_inplace(train_targets), "overwrite training storage");
    verify(test, same_test, train.size());
}

template<typename Index>
void test_index_targets(const CpuEngine& cpu) {
    // 16 777 217 无法用 float 精确表示，能发现标签被意外转换为输入类型。
    constexpr std::array<Index, 6> labels{0, 2, 1, 16777217, 0, 1};
    const auto shape = take(Shape::create({1, labels.size()}));
    const auto x = take(cpu.from_host<float>(shape, std::array{0.f, 1.f, 2.f, 3.f, 4.f, 5.f}));
    const auto y = take(cpu.from_host<Index>(shape, labels));
    const auto source = take(TensorDataset<float, Index>::create(cpu, x, y));
    std::mt19937_64 rng(42);
    const auto [train, test] = take(train_test_split(cpu, take(source.subset(cpu, 1, 5)), 2, rng));
    std::array<bool, labels.size()> seen{};
    const auto visit = [&](const Tensor<float>& inputs, const Tensor<Index>& targets) -> EngineResult<void> {
        const auto ids = read(cpu, inputs);
        const auto classes = read(cpu, targets);
        check(ids.size() == classes.size(), "one integer label per sample");
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto id = static_cast<std::size_t>(ids[i]);
            check(id > 0 && id < labels.size() && !seen[id] && classes[i] == labels[id], "integer label alignment");
            seen[id] = true;
        }
        return {};
    };
    static_assert(BatchCallback<decltype(visit), float, Index>);
    static_assert(!BatchCallback<decltype(visit), float>);
    check(for_each_shuffled_batch(cpu, train, 2, rng, visit) && for_each_batch(cpu, test, 2, visit),
          "mixed-type shuffled and sequential batches");
    check(std::ranges::count(seen, true) == 5, "visit the complete subset including the tail batch");
}

// 模拟训练集和测试输入均已复制，最后一次复制测试标签时分配失败。
struct FailingGather {
    const CpuEngine& cpu;
    mutable int calls = 0;

    auto check_matrix(const Tensor<float>& input) const { return cpu.check_matrix(input); }

    EngineResult<Tensor<float>> gather_columns(const Tensor<float>& input, std::span<const std::size_t> indices) const {
        if (++calls == 4) {
            return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
        }
        return cpu.gather_columns(input, indices);
    }
};

void test_boundaries(const CpuEngine& cpu) {
    const auto x = take(cpu.zeros<float>(take(Shape::create({1, 2}))));
    auto data = take(Dataset::create(cpu, x, x));
    std::mt19937_64 rng(17);
    const auto initial = rng;
    auto reject = [&](const auto& engine, const Dataset& source, std::size_t count, EngineErrorCode code) {
        const auto result = train_test_split(engine, source, count, rng);
        check(!result && result.error().code == code && rng == initial, "failed split preserves random state");
    };
    reject(cpu, data, 0, EngineErrorCode::invalid_argument);
    reject(cpu, data, data.size(), EngineErrorCode::invalid_argument);
    reject(cpu, data, std::numeric_limits<std::size_t>::max(), EngineErrorCode::invalid_argument);
    reject(cpu, take(data.subset(cpu, 0, 0)), 1, EngineErrorCode::invalid_argument);
    reject(cpu, take(data.subset(cpu, 0, 1)), 1, EngineErrorCode::invalid_argument);
    auto other = take(CpuEngine::create());
    const auto foreign = std::move(other);
    reject(foreign, data, 1, EngineErrorCode::device_mismatch);
    reject(other, data, 1, EngineErrorCode::invalid_engine);
    reject(FailingGather{cpu}, data, 1, EngineErrorCode::allocation_failure);
    const auto moved = std::move(data);
    reject(cpu, data, 1, EngineErrorCode::invalid_tensor);
    const auto [train, test] = take(train_test_split(cpu, moved, 1, rng));
    check(train.size() == 1 && test.size() == 1, "smallest valid split");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_split(cpu);
    test_index_targets<int>(cpu);
    test_index_targets<std::int64_t>(cpu);
    test_boundaries(cpu);
}
