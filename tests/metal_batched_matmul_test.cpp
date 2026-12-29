#include <neuralforge/engine/gpu_engine.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <optional>
#include <random>
#include <source_location>
#include <utility>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::EngineErrorCode;
using neuralforge::EngineResult;
using neuralforge::GpuEngine;
using neuralforge::Shape;
using neuralforge::Tensor;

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

Tensor<float> input(const GpuEngine& gpu, const Shape& dims, unsigned seed) {
    // 数值是 1/16 的整数倍，连续两次乘法的所有部分和也能由 float 精确表示。
    std::minstd_rand rng(seed);
    return take(gpu.generate<float>(dims, [&] { return static_cast<float>(static_cast<int>(rng() % 17) - 8) / 16.f; }));
}

template<typename Engine>
std::vector<float> read(const Engine& engine, const Tensor<float>& tensor) {
    std::vector<float> values(tensor.layout().shape().numel());
    check(engine.read(tensor, values).has_value(), "read product");
    return values;
}

void check_product(const CpuEngine& cpu, const GpuEngine& gpu, const Tensor<float>& left, const Tensor<float>& right) {
    // 按逻辑顺序复制到连续存储，使参考结果独立于设备内核的批次和矩阵步长。
    const auto expected = take(cpu.batched_matmul(take(cpu.copy_from(gpu, left)), take(cpu.copy_from(gpu, right))));
    const auto actual = take(gpu.batched_matmul(left, right));
    check(actual.layout().shape() == expected.layout().shape() && actual.layout().is_contiguous(), "contiguous product shape");
    if (left.layout().is_contiguous() && right.layout().is_contiguous()) {
        check(gpu.check_disjoint(actual, left) && gpu.check_disjoint(actual, right), "independent product storage");
    }
    check(read(gpu, actual) == read(cpu, expected), "every batch and head matches CPU");
}

void test_batches(const CpuEngine& cpu, const GpuEngine& gpu) {
    const auto base = input(gpu, shape({4, 3, 5}), 1);
    const auto reversed = take(gpu.slice_view(base, 0, 3, 3, -1));
    const auto rows = take(gpu.slice_view(reversed, 1, 2, 3, -1));
    check_product(cpu, gpu, rows, input(gpu, shape({3, 5, 2}), 2));

    // 每个矩阵有 9 个输出块，覆盖寄存器分块及 M、K、N 三个方向的尾块。
    const auto left = input(gpu, shape({3, 65, 17}), 3);
    const auto right = input(gpu, shape({3, 17, 67}), 4);
    check_product(cpu, gpu, left, right);

    // 每矩阵 9 块，6 个头合计 54 块。支持 SIMD-group 时同时覆盖整块直写和边缘写回。
    const auto queries = input(gpu, shape({2, 3, 65, 17}), 5);
    const auto heads = take(gpu.slice_view(queries, 1, 2, 3, -1));
    const auto keys = input(gpu, shape({2, 1, 67, 17}), 6);
    const auto shared_keys = take(gpu.broadcast_view(keys, shape({2, 3, 67, 17})));
    check_product(cpu, gpu, heads, take(gpu.permute_view(shared_keys, {0, 1, 3, 2})));
}

void test_interleaved_heads(const CpuEngine& cpu, const GpuEngine& gpu) {
    // 同一分配中的 Q、K、V 具有不同偏移。交换轴后头之间的间距小于单个矩阵的跨度。
    constexpr std::size_t batches = 2, tokens = 19, heads = 3, width = 17;
    const auto packed = input(gpu, shape({batches, tokens, heads, 3 * width}), 7);
    const auto part = [&](std::size_t index) { return take(gpu.slice_view(packed, 3, index * width, width)); };
    const auto q = take(gpu.permute_view(part(0), {0, 2, 1, 3}));
    const auto kt = take(gpu.permute_view(part(1), {0, 2, 3, 1}));
    const auto v = take(gpu.permute_view(part(2), {0, 2, 1, 3}));
    const auto scores = take(cpu.batched_matmul(take(cpu.copy_from(gpu, q)), take(cpu.copy_from(gpu, kt))));
    const auto expected = take(cpu.batched_matmul(scores, take(cpu.copy_from(gpu, v))));

    std::optional<Tensor<float>> output;
    const auto status = gpu.with_command_batch([&]() -> EngineResult<void> {
        const auto product = take(gpu.batched_matmul(q, kt));
        output.emplace(take(gpu.batched_matmul(product, v)));
        return {};
    });
    check(status && output && output->layout().shape() == shape({batches, heads, tokens, width})
          && output->layout().is_contiguous() && gpu.check_disjoint(*output, packed), "batched Q K^T and scores V");
    check(read(gpu, *output) == read(cpu, expected), "reuse shared-input product within one command batch");
}

void test_packed_products(const CpuEngine& cpu, const GpuEngine& gpu) {
    // 8 个矩阵各有 2 × 2 个输出块，正好达到 SIMD-group 阈值，M、N、K 均有尾块。
    constexpr std::size_t batches = 2, heads = 4, tokens = 35, width = 37;
    const auto packed = input(gpu, shape({batches, tokens, heads, 3 * width}), 8);
    const auto view = take(gpu.permute_view(packed, {0, 2, 1, 3}));
    const auto part = [&](std::size_t offset) { return take(gpu.slice_view(view, 3, offset, width)); };
    const auto transpose = [&](const Tensor<float>& x) { return take(gpu.permute_view(x, {0, 1, 3, 2})); };
    const auto q = part(0);
    const auto k = part(width);
    const auto v = part(2 * width);
    const auto ds = input(gpu, shape({batches, heads, tokens, tokens}), 9);
    const auto dy = input(gpu, shape({batches, heads, tokens, width}), 10);

    // Q 和 K 共享输入。用单位矩阵作概率，检查加权写回能逐元素还原带间隔的 V。
    check_product(cpu, gpu, q, transpose(k));
    std::size_t index = 0;
    const auto p = take(gpu.generate<float>(ds.layout().shape(), [&] {
        const auto offset = index++ % (tokens * tokens);
        return offset / tokens == offset % tokens ? 1.f : 0.f;
    }));
    const auto output = take(gpu.batched_weighted_sum(p, v));
    check(read(gpu, output) == read(gpu, v), "identity weights preserve interleaved value rows");

    // 反向的 dK、dP 和 dQ 分别转置左侧、转置右侧和不转置。
    check_product(cpu, gpu, transpose(ds), q);
    check_product(cpu, gpu, dy, transpose(v));
    check_product(cpu, gpu, ds, k);
}

void test_boundaries(const GpuEngine& gpu) {
    const auto zeros = [&](std::initializer_list<std::size_t> dims) { return take(gpu.zeros<float>(shape(dims))); };
    const auto empty = take(gpu.batched_matmul(zeros({0, 2, 3}), zeros({0, 3, 4})));
    check(empty.layout().shape() == shape({0, 2, 4}) && read(gpu, empty).empty(), "preserve an empty batch");
    const auto zero = take(gpu.batched_matmul(zeros({2, 3, 4, 0}), zeros({2, 3, 0, 5})));
    check(zero.layout().shape() == shape({2, 3, 4, 5}) && read(gpu, zero) == std::vector<float>(120, 0.f),
          "zero inner dimension fills every head");

    // 单个矩阵可以寻址，但所有批次和头的输出合计超过 Metal 索引上限。
    const auto scalar = zeros({1, 1, 1, 1});
    const auto left = take(gpu.broadcast_view(scalar, shape({2, 2, 32768, 1})));
    const auto right = take(gpu.broadcast_view(scalar, shape({2, 2, 1, 16384})));
    const auto oversized = gpu.batched_matmul(left, right);
    check(!oversized && oversized.error().code == EngineErrorCode::size_overflow, "check total output before allocation");
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    const auto cpu = take(CpuEngine::create());
    test_batches(cpu, *gpu);
    test_interleaved_heads(cpu, *gpu);
    test_packed_products(cpu, *gpu);
    test_boundaries(*gpu);
}
