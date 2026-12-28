#include <neuralforge/engine/cpu_engine.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <source_location>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::EngineErrorCode;
using neuralforge::LayoutError;
using neuralforge::Shape;
using neuralforge::Tensor;
using neuralforge::f16;

void check(bool ok, const char* message, std::source_location where = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s:%u %s\n", where.file_name(), where.line(), message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, std::source_location where = std::source_location::current()) {
    check(result.has_value(), "unexpected operation failure", where);
    return std::move(*result);
}

Shape shape(std::initializer_list<std::size_t> dims) {
    return take(Shape::create(dims));
}

template<typename T>
std::vector<T> read(const CpuEngine& cpu, const Tensor<T>& tensor) {
    std::vector<T> values(tensor.layout().shape().numel());
    check(cpu.read(tensor, values).has_value(), "read CPU tensor");
    return values;
}

void test_attention(const CpuEngine& cpu) {
    // 同一份 [B,T,H,3D] 存储中，每个头交错存放 Q、K、V。切片后直接交换轴。
    constexpr std::size_t batches = 2, tokens = 3, heads = 2, width = 2;
    std::array<float, batches * tokens * heads * 3 * width> data{};
    std::iota(data.begin(), data.end(), 1.f);
    const auto packed = take(cpu.from_host<float>(shape({batches, tokens, heads, 3 * width}), data));
    const auto part = [&](std::size_t index) { return take(cpu.slice_view(packed, 3, index * width, width)); };
    const auto q = take(cpu.permute_view(part(0), {0, 2, 1, 3}));
    const auto kt = take(cpu.permute_view(part(1), {0, 2, 3, 1}));
    const auto v = take(cpu.permute_view(part(2), {0, 2, 1, 3}));
    const auto scores = take(cpu.batched_matmul(q, kt));
    const auto output = take(cpu.batched_matmul(scores, v));
    check(scores.layout().shape() == shape({batches, heads, tokens, tokens}) && scores.layout().is_contiguous(),
          "Q K^T produces contiguous scores per head");
    check(output.layout().shape() == shape({batches, heads, tokens, width}) && output.layout().is_contiguous()
          && cpu.check_disjoint(packed, output), "attention output has independent contiguous storage");

    // 直接按原始打包顺序计算参考值，避免用被测视图的步长验证自身。
    std::vector<float> products, values;
    for (std::size_t b = 0; b < batches; ++b) {
        for (std::size_t h = 0; h < heads; ++h) {
            const auto at = [&](std::size_t t, std::size_t offset) {
                return data[((b * tokens + t) * heads + h) * 3 * width + offset];
            };
            for (std::size_t i = 0; i < tokens; ++i) {
                std::array<float, width> row{};
                for (std::size_t j = 0; j < tokens; ++j) {
                    const float dot = at(i, 0) * at(j, width) + at(i, 1) * at(j, width + 1);
                    products.push_back(dot);
                    for (std::size_t d = 0; d < width; ++d) {
                        row[d] += dot * at(j, 2 * width + d);
                    }
                }
                values.insert(values.end(), row.begin(), row.end());
            }
        }
    }
    check(read(cpu, scores) == products && read(cpu, output) == values, "Q K^T and scores V keep batches and heads separate");
}

void test_views(const CpuEngine& cpu) {
    const auto base = take(cpu.from_host<double>(shape({3, 2, 2}), std::array{1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.}));
    const auto batches = take(cpu.slice_view(base, 0, 2, 2, -1));
    const auto left = take(cpu.slice_view(batches, 1, 1, 2, -1));
    const auto single = take(cpu.slice_view(base, 0, 1, 1));
    const auto implicit = cpu.batched_matmul(left, single);
    check(!implicit && implicit.error().code == EngineErrorCode::shape_mismatch, "reject implicit batch broadcast");
    const auto right = take(cpu.broadcast_view(single, shape({2, 2, 2})));
    const auto product = take(cpu.batched_matmul(left, right));
    check(product.layout().shape() == shape({2, 2, 2}) && cpu.check_disjoint(base, product)
          && read(cpu, product) == std::vector<double>{139, 162, 115, 134, 91, 106, 67, 78},
          "aliased reversed batches and rows multiply an explicitly broadcast offset view");
}

void test_permutation(const CpuEngine& cpu) {
    auto base = take(cpu.zeros<int>(shape({1, 2, 3})));
    const std::array<std::size_t, 3> axes{1, 2, 0};
    const auto view = take(cpu.permute_view(base, axes));
    check(cpu.write(base, std::array{1, 2, 3, 4, 5, 6}).has_value() && view.layout().shape() == shape({2, 3, 1})
          && read(cpu, view) == std::vector<int>{1, 2, 3, 4, 5, 6}, "permutation shares the original storage");
    const auto duplicate = cpu.permute_view(base, {0, 1, 1});
    const auto missing = cpu.permute_view(base, {1, 0});
    const auto invalid = cpu.permute_view(base, {0, 1, 3});
    check(!duplicate && duplicate.error().layout == LayoutError::invalid_permutation
          && !missing && missing.error().layout == LayoutError::rank_mismatch
          && !invalid && invalid.error().layout == LayoutError::invalid_axis, "preserve layout errors for invalid axes");
}

void test_shapes(const CpuEngine& cpu) {
    const auto zeros = [&](std::initializer_list<std::size_t> dims) { return take(cpu.zeros<float>(shape(dims))); };
    const auto empty = take(cpu.batched_matmul(zeros({0, 2, 3}), zeros({0, 3, 4})));
    check(empty.layout().shape() == shape({0, 2, 4}), "preserve an empty batch");
    const auto zero = take(cpu.batched_matmul(zeros({2, 3, 4, 0}), zeros({2, 3, 0, 5})));
    check(zero.layout().shape() == shape({2, 3, 4, 5}) && read(cpu, zero) == std::vector<float>(120, 0.f),
          "zero inner dimension fills every head with zeros");
    const auto oversized = cpu.batched_matmul(zeros({2, std::numeric_limits<std::size_t>::max(), 0}), zeros({2, 0, 1}));
    check(!oversized && oversized.error().code == EngineErrorCode::size_overflow, "check output size before zero filling");
    const auto reject_rank = [&](const auto& left, const auto& right) {
        const auto result = cpu.batched_matmul(left, right);
        check(!result && result.error().code == EngineErrorCode::layout_error && result.error().layout == LayoutError::rank_mismatch,
              "require matching ranks of three or four");
    };
    reject_rank(zeros({2, 2}), zeros({2, 2}));
    reject_rank(zeros({1, 1, 1, 2, 2}), zeros({1, 1, 1, 2, 2}));
    reject_rank(zeros({1, 2, 2}), zeros({1, 1, 2, 2}));
    const auto a = zeros({2, 3, 4, 5});
    for (const auto& b : {zeros({3, 2, 5, 6}), zeros({2, 1, 5, 6}), zeros({2, 3, 4, 6})}) {
        const auto result = cpu.batched_matmul(a, b);
        check(!result && result.error().code == EngineErrorCode::shape_mismatch, "match every prefix dimension and inner size");
    }
    const auto other = take(CpuEngine::create());
    const auto foreign = cpu.batched_matmul(a, take(other.zeros<float>(shape({2, 3, 5, 6}))));
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch, "reject a foreign right operand");
}

void test_precision(const CpuEngine& cpu) {
    // 第一批合法，第二批分别在乘法和中间和溢出，后续抵消也不能忽略。
    constexpr int max = std::numeric_limits<int>::max();
    const auto x = take(cpu.from_host<int>(shape({2, 1, 3}), std::array{1, 2, 3, max, 1, -1}));
    for (const int factor : {2, 1}) {
        const auto y = take(cpu.from_host<int>(shape({2, 3, 1}), std::array{1, 1, 1, factor, 1, 1}));
        const auto result = cpu.batched_matmul(x, y);
        check(!result && result.error().code == EngineErrorCode::arithmetic_overflow, "check each integer product and partial sum");
    }
    const auto a = take(cpu.from_host<f16>(shape({2, 1, 3}), std::array<f16, 6>{2048.f, 1.f, -2048.f, 256.f, -256.f, 0.f}));
    const auto b = take(cpu.from_host<f16>(shape({2, 3, 1}), std::array<f16, 6>{1.f, 1.f, 1.f, 256.f, 256.f, 0.f}));
    check(read(cpu, take(cpu.batched_matmul(a, b))) == std::vector<f16>{1.f, 0.f}, "multiply and accumulate f16 in float");

    const auto v = take(cpu.from_host<f16>(shape({1, 2, 1}), std::array<f16, 2>{256.f, 1.f}));
    const auto vt = take(cpu.permute_view(v, {0, 2, 1}));
    const auto scores = take(cpu.batched_matmul_as<float>(vt, v));
    check(read(cpu, scores) == std::vector<float>{65537.f}, "retain a dot product beyond the f16 range");
    const auto scale = take(cpu.from_host<f16>(shape({1, 1, 1}), std::array<f16, 1>{0.5f}));
    check(read(cpu, take(cpu.batched_matmul_as<f16>(scores, scale))) == std::vector<f16>{32768.f},
          "round only after the mixed product");
    const auto other = take(CpuEngine::create());
    const auto foreign = take(other.zeros<f16>(shape({1, 1, 1})));
    const auto invalid = cpu.batched_weighted_sum(scores, foreign);
    check(!invalid && invalid.error().code == EngineErrorCode::device_mismatch, "check ownership of mixed inputs");
}

template<typename T>
void test_parallel_matvec(const CpuEngine& cpu) {
    // 单列按矩阵分配任务。逻辑乘加次数超过并行阈值，K 的尾元素用于区分每个头。
    constexpr std::size_t rows = 513, inner = 1025;
    std::size_t row = 0;
    const auto base = take(cpu.generate<T>(shape({1, 1, rows, 1}), [&] { return T{static_cast<float>(++row % 7)}; }));
    const auto left = take(cpu.broadcast_view(base, shape({2, 4, rows, inner})));
    std::vector<T> vectors(8 * inner, T{1.f});
    for (std::size_t i = 1; i <= 8; ++i) {
        vectors[i * inner - 1] = T{static_cast<float>(i)};
    }
    const auto right = take(cpu.from_host<T>(shape({2, 4, inner, 1}), vectors));
    const auto values = read(cpu, take(cpu.batched_matmul(left, right)));
    check(values.size() == 8 * rows, "one column per head");
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto expected = ((i % rows + 1) % 7) * (inner + i / rows);
        check(values[i] == T{static_cast<float>(expected)}, "parallel matvec preserves each head and the K tail");
    }
}

void test_parallel(const CpuEngine& serial) {
    // 每批超过 4 Mi 次乘加，三个矩阵维度都留有尾块。
    const auto parallel = take(CpuEngine::create(4));
    test_parallel_matvec<float>(parallel);
    test_parallel_matvec<f16>(parallel);
    std::size_t i = 0;
    const auto value = [&] { return static_cast<float>(static_cast<int>(i++ % 23) - 11); };
    const auto a = take(parallel.generate<float>(shape({2, 129, 257}), value));
    const auto b = take(parallel.generate<float>(shape({2, 131, 257}), value));
    const auto bt = take(parallel.permute_view(b, {0, 2, 1}));
    const auto expected = take(serial.batched_matmul(take(serial.copy_from(parallel, a)), take(serial.copy_from(parallel, bt))));
    const auto product = take(parallel.batched_matmul(a, bt));
    check(product.layout().shape() == shape({2, 129, 131}) && read(parallel, product) == read(serial, expected),
          "parallel batched product matches single-threaded contiguous operands");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create(1));
    test_attention(cpu);
    test_views(cpu);
    test_permutation(cpu);
    test_shapes(cpu);
    test_precision(cpu);
    test_parallel(cpu);
}
