#include <neuralforge/engine/gpu_engine.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <initializer_list>
#include <limits>
#include <random>
#include <source_location>
#include <utility>
#include <vector>

#include <neuralforge/backend/gpu/gpu_allocation.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/data/shuffle.h>
#include <neuralforge/data/split.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {

using namespace neuralforge;
using Code = EngineErrorCode;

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

template<typename Engine, typename T>
std::vector<T> read(const Engine& engine, const Tensor<T>& tensor) {
    std::vector<T> values(tensor.layout().shape().numel());
    check(engine.read(tensor, values).has_value(), "read tensor");
    return values;
}

template<typename T>
void test_bits(const GpuEngine& gpu, std::array<T, 3> values) {
    const auto input = take(gpu.from_host<T>(matrix(1, 3), values));
    const auto output = take(gpu.gather_columns(input, std::array<std::size_t, 4>{2, 0, 2, 1}));
    const std::array expected{values[2], values[0], values[2], values[1]};
    const auto actual = read(gpu, output);
    check(actual.size() == expected.size() && std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(T)) == 0,
          "gather preserves element bits and duplicate indices");
}

void test_views(const CpuEngine& cpu, const GpuEngine& gpu) {
    const auto base = take(gpu.from_host<int>(matrix(4, 3), std::array{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
    const auto transposed = take(gpu.transpose_view(base));
    const auto reversed = take(gpu.slice_view(transposed, 1, 3, 4, -1));
    // 索引占用超过 4 KiB，输出宽度也不对齐线程组。
    std::array<std::size_t, 513> indices{};
    for (std::size_t i = 0; i < indices.size(); ++i) {
        indices[i] = (3 * i + 1) % 4;
    }
    const auto output = take(gpu.gather_columns(reversed, indices));
    const auto expected = take(cpu.gather_columns(take(cpu.copy_from(gpu, reversed)), indices));
    check(output.layout().shape() == matrix(3, indices.size()) && output.layout().is_contiguous() &&
          read(gpu, output) == read(cpu, expected), "select logical columns from a reversed transpose");

    auto identity = take(gpu.gather_columns(base, std::array<std::size_t, 3>{0, 1, 2}));
    const auto original = read(gpu, base);
    check(gpu.zero_inplace(identity) && read(gpu, base) == original, "identity gather owns independent storage");
}

void test_boundaries(const CpuEngine& cpu, const GpuEngine& gpu) {
    const auto input = take(gpu.zeros<float>(matrix(2, 3)));
    const auto empty = take(gpu.gather_columns(input, {}));
    const auto no_rows = take(gpu.transpose_view(empty));
    const auto selected = take(gpu.gather_columns(no_rows, std::array<std::size_t, 3>{1, 0, 1}));
    check(empty.layout().shape() == matrix(2, 0) && selected.layout().shape() == matrix(0, 3), "empty output dimensions");
    const auto invalid = [&](const auto& x, std::size_t index) {
        const auto result = gpu.gather_columns(x, std::array<std::size_t, 2>{0, index});
        check(!result && result.error().code == Code::layout_error && result.error().layout == LayoutError::index_out_of_bounds,
              "reject invalid column before copying");
    };
    invalid(input, std::numeric_limits<std::size_t>::max());
    invalid(no_rows, 2);
    invalid(empty, 0);
    const auto foreign = gpu.gather_columns(take(cpu.zeros<int>(matrix(1, 1))), {});
    const auto rank = gpu.gather_columns(take(gpu.zeros<int>(Shape{})), {});
    check(!foreign && foreign.error().code == Code::device_mismatch, "validate ownership on empty gather");
    check(!rank && rank.error().code == Code::layout_error && rank.error().layout == LayoutError::rank_mismatch, "validate rank");
}

void test_limits(const GpuEngine& gpu) {
    constexpr std::size_t limit = std::numeric_limits<std::int32_t>::max();
    const auto column = take(gpu.from_host<int>(matrix(2, 1), std::array{17, 23}));
    // 源矩阵的逻辑元素数超过 INT32_MAX，但只访问两个物理地址。
    const auto wide = take(gpu.broadcast_view(column, matrix(2, limit)));
    const auto output = take(gpu.gather_columns(wide, std::array<std::size_t, 2>{limit - 1, 0}));
    check(read(gpu, output) == std::vector{17, 17, 23, 23}, "gather a small result from a large broadcast");
    const auto too_wide = take(gpu.broadcast_view(column, matrix(2, limit + 1)));
    const auto rows = take(gpu.transpose_view(too_wide));
    check(gpu.gather_columns(rows, {}).has_value(), "empty gather needs no kernel");
    const auto columns = gpu.gather_columns(too_wide, std::array<std::size_t, 1>{0});
    check(!columns && columns.error().code == Code::size_overflow, "input column count exceeds Metal limit");
    const auto excess = gpu.gather_columns(take(gpu.transpose_view(wide)), std::array<std::size_t, 2>{0, 1});
    check(!excess && excess.error().code == Code::size_overflow, "reject oversized result before allocating");
}

template<typename Engine>
auto dataset_order(const Engine& engine) {
    using Dataset = TensorDataset<float, int>;
    const auto x = take(engine.template from_host<float>(matrix(2, 9), std::array{
        10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 0.f, -1.f, -2.f, -3.f, -4.f, -5.f, -6.f, -7.f, -8.f}));
    const auto y = take(engine.template from_host<int>(matrix(1, 9), std::array{0, 1, 2, 3, 4, 5, 6, 7, 8}));
    const auto source = take(Dataset::create(engine, x, y));
    const auto subset = take(source.subset(engine, 1, 7));
    const auto labels = [&](const auto& inputs, const auto& targets) {
        const auto features = read(engine, inputs);
        auto ids = read(engine, targets);
        check(features.size() == 2 * ids.size(), "two features per sample");
        for (std::size_t i = 0; i < ids.size(); ++i) {
            check(features[i] == 10.f + float(ids[i]) && features[i + ids.size()] == -float(ids[i]), "aligned sample and target");
        }
        return ids;
    };
    const auto batch = take(subset.gather(engine, std::array<std::size_t, 3>{6, 1, 6}));
    check(labels(batch.inputs(), batch.targets()) == std::vector{7, 2, 7}, "dataset indices are relative to the subset");
    std::mt19937_64 rng{42};
    const auto [train, test] = take(train_test_split(engine, subset, 2, rng));
    check(train.size() == 5 && test.size() == 2, "split sizes");
    std::vector<std::vector<int>> order{labels(train.inputs(), train.targets()), labels(test.inputs(), test.targets())};
    const auto visit = [&](const auto& inputs, const auto& targets) -> EngineResult<void> {
        order.push_back(labels(inputs, targets));
        return {};
    };
    check(for_each_shuffled_batch(engine, train, 3, rng, visit).has_value(), "shuffle training data");
    check(order.size() == 4 && order[2].size() == 3 && order[3].size() == 2, "keep the short final batch");
    return order;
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
    test_bits(*gpu, std::array<std::uint8_t, 3>{0x80, 0xff, 0x01});
    test_bits(*gpu, std::array{f16::from_bits(0x7e13), f16::from_bits(0x8000), f16::from_bits(1)});
    test_bits(*gpu, std::array{std::bit_cast<float>(0x7fc01234u), -0.f, 0x1p-149f});
    test_bits(*gpu, std::array{std::bit_cast<double>(0x7ff8000012345678ULL), -0., 0x1p-1074});
#if defined(__SIZEOF_INT128__)
    if constexpr (neuralforge::detail::GpuStorageValue<__uint128_t>) {
        test_bits(*gpu, std::array<__uint128_t, 3>{__uint128_t{1} << 97, 42, ~__uint128_t{0}});
    }
#endif
    test_boundaries(cpu, *gpu);
    test_limits(*gpu);
    check(dataset_order(cpu) == dataset_order(*gpu), "same seed yields identical split and shuffled batches");
    std::puts("Metal gather checks passed");
}
