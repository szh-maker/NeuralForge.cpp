#include <neuralforge/data/language_model_dataset.h>

#include <array>
#include <cstddef>
#include <expected>
#include <limits>
#include <random>
#include <utility>

#include <neuralforge/data/shuffle.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>

#include "language_model_dataset_checks.h"

namespace {

using namespace neuralforge;
using namespace language_model_dataset_test;

template<typename T>
void reject(const EngineResult<T>& result, EngineErrorCode code = EngineErrorCode::invalid_argument) {
    check(!result && result.error().code == code, "expected dataset error");
}

void test_split(const CpuEngine& cpu) {
    // 在不对齐步长的位置切开，两个分区从各自的第一个 token 重新计数。
    auto data = take(Dataset::create({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 3, 2));
    const auto [train, validation] = take(data.split(6));
    data = take(Dataset::create({9, 9}, 1));
    check(train.token_count() == 7 && train.size() == 2 && validation.token_count() == 6 && validation.size() == 2,
          "drop incomplete windows and windows crossing the split");
    const auto end = take(train.batch(cpu, 1, 1));
    check(read(cpu, end.inputs) == Tokens{2, 3, 4} && read(cpu, end.targets) == Tokens{3, 4, 5}, "last training window");
    const auto held_out = take(validation.gather(cpu, std::array<std::size_t, 2>{1, 0}));
    check(read(cpu, held_out.inputs) == Tokens{9, 10, 11, 7, 8, 9} && read(cpu, held_out.targets) == Tokens{10, 11, 12, 8, 9, 10},
          "validation windows retain the offset after replacing the parent");
}

void test_iteration(const CpuEngine& cpu) {
    const auto data = take(Dataset::create({0, 1, 2, 3, 4, 5, 6}, 2));
    Tokens order, widths;
    const auto visit = [&](const auto& inputs, const auto& targets) -> EngineResult<void> {
        const auto x = read(cpu, inputs);
        const auto y = read(cpu, targets);
        widths.push_back(inputs.layout().shape().dimensions()[0]);
        check(x.size() == 2 * widths.back() && y.size() == x.size(), "one target per input token");
        for (std::size_t i = 0; i < x.size(); i += 2) {
            order.push_back(x[i]);
            check(x[i + 1] == x[i] + 1 && y[i] == x[i + 1] && y[i + 1] == x[i] + 2, "shuffle entire windows");
        }
        return {};
    };
    check(for_each_batch(cpu, data, 2, visit) && order == Tokens{0, 1, 2, 3, 4} && widths == Tokens{2, 2, 1},
          "sequential batches keep their tail");
    std::mt19937_64 rng{17}, reference{17};
    for (int epoch = 0; epoch < 2; ++epoch) {
        order.clear();
        widths.clear();
        const auto expected = take(make_shuffled_indices(data.size(), reference));
        check(for_each_shuffled_batch(cpu, data, 2, rng, visit) && order == expected && widths == Tokens{2, 2, 1} &&
              rng == reference, "shuffle once per epoch and keep the tail");
    }

    auto current = data;
    const auto expected = take(make_shuffled_indices(data.size(), reference));
    order.clear();
    const auto status = for_each_shuffled_batch(cpu, current, 2, rng, [&](const auto& inputs, const auto& targets) {
        if (order.empty()) {
            current = take(Dataset::create({9, 8, 7, 6, 5, 4, 3, 2, 1}, 1));
        }
        return visit(inputs, targets);
    });
    check(status && order == expected && current.size() == 8, "keep the original windows for the entire epoch");
}

void test_errors(const CpuEngine& cpu) {
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    reject(Dataset::create({}, 1));
    reject(Dataset::create({1, 2}, 0));
    reject(Dataset::create({1, 2}, 1, 0));
    reject(Dataset::create({1, 2}, 2));
    reject(Dataset::create({1, 2}, maximum));
    auto source = take(Dataset::create({1, 2, 3}, 1, maximum));
    const auto moved = std::move(source);
    check(moved.size() == 1 && source.size() == 0 && source.token_count() == 0, "move a dataset with maximum stride");
    reject(source.batch(cpu, 0, 1));

    const auto data = take(Dataset::create({1, 2, 3, 4, 5, 6}, 2));
    reject(data.split(2));
    reject(data.split(4));
    reject(data.split(maximum));
    const auto [train, validation] = take(data.split(3));
    check(train.size() == 1 && validation.size() == 1, "one window on either side suffices");
    reject(data.batch(cpu, 0, 0));
    reject(data.batch(cpu, 3, 2));
    reject(data.batch(cpu, maximum, 1));
    reject(data.batch(cpu, 1, maximum));
    reject(data.gather(cpu, {}));
    reject(data.gather(cpu, std::array<std::size_t, 2>{0, data.size()}));

    std::mt19937_64 rng{7};
    const auto initial = rng;
    std::size_t calls = 0;
    const auto stop = [&](const auto&, const auto&) -> EngineResult<void> {
        ++calls;
        return std::unexpected(EngineError{EngineErrorCode::execution_failure});
    };
    reject(for_each_batch(cpu, data, 0, stop));
    reject(for_each_shuffled_batch(cpu, data, 0, rng, stop));
    reject(for_each_shuffled_batch(cpu, source, 1, rng, stop));
    auto other = take(CpuEngine::create());
    const auto valid = std::move(other);
    reject(for_each_shuffled_batch(other, data, 1, rng, stop), EngineErrorCode::invalid_engine);
    check(calls == 0 && rng == initial, "validate arguments before iterating or shuffling");
    reject(for_each_batch(cpu, data, 1, stop), EngineErrorCode::execution_failure);
    reject(for_each_shuffled_batch(valid, data, 1, rng, stop), EngineErrorCode::execution_failure);
    check(calls == 2, "both traversals stop at the first callback failure");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_windows(cpu);
    test_split(cpu);
    test_iteration(cpu);
    test_errors(cpu);
    test_text_training(cpu);
}
