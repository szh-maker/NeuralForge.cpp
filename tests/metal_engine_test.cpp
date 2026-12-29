#include <neuralforge/engine/gpu_engine.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <limits>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/optim/sgd.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::EngineErrorCode;
using neuralforge::EngineResult;
using neuralforge::GpuEngine;
using neuralforge::Shape;
using neuralforge::Tensor;
using neuralforge::f16;

constexpr neuralforge::DeviceInfo metal{neuralforge::BackendKind::metal, 0};

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T>
void check_error(const EngineResult<T>& result, EngineErrorCode expected, const char* message) {
    check(!result && result.error().code == expected, message);
}

void test_transfers(const GpuEngine& gpu, const GpuEngine& other) {
    const auto shape = Shape::create({3, 2});
    check(shape.has_value(), "create matrix shape");
    auto matrix = gpu.zeros<float>(*shape);
    std::array<float, 6> out{1, 2, 3, 4, 5, 6};
    check(matrix && matrix->device() == metal && gpu.read(*matrix, out) && out == std::array<float, 6>{},
          "zeros returns a readable zero-filled Metal tensor");

    constexpr std::array values{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    auto middle = gpu.slice_view(*matrix, 0, 1, 1);
    check(middle && gpu.write(*matrix, values) && gpu.zero_inplace(*middle) && gpu.read(*matrix, out)
          && out == std::array{1.f, 2.f, 0.f, 0.f, 5.f, 6.f}, "clear only the middle row");
    check(gpu.write(*middle, std::array{3.f, 4.f}) && gpu.read(*matrix, out) && out == values,
          "write through a contiguous offset view");

    auto transposed = gpu.transpose_view(*matrix);
    auto repeated = gpu.broadcast_view(*middle, *shape);
    check(transposed && repeated, "create non-contiguous views");
    check_error(gpu.write(*transposed, values), EngineErrorCode::unsupported_layout, "reject transposed writes");
    check_error(gpu.write(*repeated, values), EngineErrorCode::overlapping_write, "reject broadcast writes");
    check_error(gpu.write(*middle, values), EngineErrorCode::element_count_mismatch, "reject oversized row writes");
    check_error(other.zero_inplace(*matrix), EngineErrorCode::device_mismatch, "reject foreign clear");
    check(gpu.read(*matrix, out) && out == values, "failed writes preserve all elements");

    out.fill(-1.f);
    const auto unchanged = out;
    check_error(gpu.read(*middle, out), EngineErrorCode::element_count_mismatch, "reject oversized read");
    check_error(other.read(*matrix, out), EngineErrorCode::device_mismatch, "reject foreign read");
    auto shared = gpu;
    const auto moved = std::move(shared);
    check_error(shared.read(*matrix, out), EngineErrorCode::invalid_engine, "reject moved-from engine");
    check(out == unchanged && moved.read(*matrix, out) && out == values, "copied and moved engines retain access");
}

void test_write_many(const GpuEngine& gpu, const GpuEngine& other) {
    const auto shape = Shape::create({3, 2});
    check(shape.has_value(), "create batch write shape");
    const auto matrix = gpu.zeros<f16>(*shape);
    const auto scalar = gpu.zeros<f16>(Shape{});
    const auto foreign = other.zeros<f16>(*shape);
    check(matrix && scalar && foreign, "create batch write targets");
    const auto head = gpu.slice_view(*matrix, 0, 0, 2);
    const auto tail = gpu.slice_view(*matrix, 0, 1, 2);
    const auto empty = gpu.slice_view(*matrix, 0, 3, 0);
    const auto transposed = gpu.transpose_view(*matrix);
    check(head && tail && empty && transposed, "create batch write views");
    std::array targets{*scalar, *tail, *empty, *head};
    check(gpu.write_many<f16>({}, {}) && gpu.write_many<f16>({&targets[2], 1}, {}), "empty batch writes");

    // 两个切片以相反顺序写入，中间一行重叠，NaN 和负零均须逐位相同。
    const auto nan = f16::from_bits(0x7e13);
    std::array<f16, 9> values{9, nan, -0.f, 5, 6, 1, 2, nan, -0.f};
    const auto verify = [&] {
        std::array<f16, 1> one{};
        std::array<f16, 6> out{};
        check(gpu.read(*scalar, one) && one[0] == f16{9} && gpu.read(*matrix, out) &&
              out[0] == f16{1} && out[1] == f16{2} && out[2].bits() == nan.bits() &&
              out[3].bits() == 0x8000 && out[4] == f16{5} && out[5] == f16{6}, "preserve all batch write targets");
    };
    check(gpu.write_many<f16>(targets, values).has_value(), "matching partial overlaps");
    verify();
    values[0] = values[4] = f16{10};
    values.back() = f16{0.f};
    check_error(gpu.write_many<f16>(targets, values), EngineErrorCode::overlapping_write, "opposite signed zeros conflict");
    verify();
    values.back() = f16{-0.f};
    values[7] = f16::from_bits(0x7e14);
    check_error(gpu.write_many<f16>(targets, values), EngineErrorCode::overlapping_write, "different NaN payloads conflict");
    verify();

    const auto reject = [&](const Tensor<f16>& last, EngineErrorCode code) {
        std::array outputs{*scalar, last};
        check_error(gpu.write_many<f16>(outputs, std::array<f16, 7>{}), code, "reject invalid final target");
        verify();
    };
    reject(*foreign, EngineErrorCode::device_mismatch);
    reject(*transposed, EngineErrorCode::unsupported_layout);
}

template<typename Source, typename Destination>
void test_copies(const Source& source, const Destination& destination) {
    const auto shape = Shape::create({2, 3});
    check(shape.has_value(), "create copy shape");
    std::array host{1, 2, 3, 4, 5, 6};
    auto matrix = source.template from_host<int>(*shape, host);
    check(matrix.has_value(), "import source matrix");
    host.fill(-1);

    auto transposed = source.transpose_view(*matrix);
    auto reversed = source.slice_view(*matrix, 1, 2, 3, -1);
    auto column = source.slice_view(*matrix, 1, 1, 1);
    check(transposed && reversed && column, "create transpose, reverse and offset column");
    auto repeated = source.broadcast_view(*column, *shape);
    check(repeated.has_value(), "broadcast a nonzero-offset column");

    std::array<int, 6> out{};
    check(source.read(*transposed, out) && out == std::array{1, 4, 2, 5, 3, 6}, "read in logical order");
    const auto local = source.clone(*reversed);
    const auto a = destination.copy_from(source, *transposed);
    const auto b = destination.copy_from(source, *reversed);
    const auto c = destination.copy_from(source, *repeated);
    check(local && a && b && c && a->device() == destination.device()
          && a->layout().shape() == transposed->layout().shape() && a->layout().is_contiguous()
          && b->layout().is_contiguous() && c->layout().is_contiguous(), "copies have independent contiguous layouts");
    check(source.zero_inplace(*matrix).has_value(), "clear the original storage");

    check(source.read(*local, out) && out == std::array{3, 2, 1, 6, 5, 4}, "clone preserves a reversed snapshot");
    check(destination.read(*a, out) && out == std::array{1, 4, 2, 5, 3, 6}, "copy preserves transposed order");
    check(destination.read(*b, out) && out == std::array{3, 2, 1, 6, 5, 4}, "copy preserves negative strides");
    check(destination.read(*c, out) && out == std::array{2, 2, 2, 5, 5, 5}, "copy expands the broadcast");
    check_error(source.read(*a, out), EngineErrorCode::device_mismatch, "only the destination owns the copy");
    check_error(destination.copy_from(source, *a), EngineErrorCode::device_mismatch, "validate the copy source");
}

void test_scalar_and_empty(const CpuEngine& cpu, const GpuEngine& gpu, const GpuEngine& other) {
    for (const auto value : std::array{f16::from_bits(0x7e13), f16::from_bits(0x8000)}) {
        const auto scalar = cpu.from_host<f16>(Shape{}, std::array{value});
        check(scalar.has_value(), "create f16 scalar");
        const auto device = gpu.copy_from(cpu, *scalar);
        std::array<f16, 1> out{};
        check(device && device->layout().shape().is_scalar() && gpu.read(*device, out)
              && out[0].bits() == value.bits(), "upload preserves f16 scalar bits");
        const auto host = cpu.copy_from(gpu, *device);
        out = {};
        check(host && cpu.read(*host, out) && out[0].bits() == value.bits(), "download preserves f16 scalar bits");
    }

    const auto empty_shape = Shape::create({2, 0, 3});
    check(empty_shape.has_value(), "create empty shape");
    auto empty = gpu.from_host<float>(*empty_shape, {});
    check(empty && gpu.read(*empty, {}) && gpu.write(*empty, {}) && gpu.zero_inplace(*empty), "empty transfers succeed");
    check_error(cpu.copy_from(other, *empty), EngineErrorCode::device_mismatch, "empty copy validates source ownership");
    const auto host = cpu.copy_from(gpu, *empty);
    check(host && host->layout().shape() == *empty_shape, "download preserves the empty shape");
    const auto back = gpu.copy_from(cpu, *host);
    check(back && back->device() == metal && back->layout().shape() == *empty_shape, "upload preserves the empty shape");
}

Tensor<float> run_matmul(const GpuEngine& gpu, const Tensor<float>& left, const Tensor<float>& right) {
    auto result = gpu.matmul(left, right);
    if (!result) {
        const auto code = result.error().code;
        check(code != EngineErrorCode::initialization_failure, "Metal matmul shader or pipeline initialization failed");
        check(code != EngineErrorCode::execution_failure, "Metal matmul command failed");
        std::fprintf(stderr, "FAIL: unexpected matmul error %d\n", static_cast<int>(code));
        std::exit(EXIT_FAILURE);
    }
    return std::move(*result);
}

template<std::size_t Count>
void check_close(const std::array<float, Count>& actual, const std::array<float, Count>& expected, std::size_t cols, const char* operation) {
    for (std::size_t i = 0; i < Count; ++i) {
        const auto tolerance = 1e-5f + 1e-5f * std::abs(expected[i]);
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) || std::abs(actual[i] - expected[i]) > tolerance) {
            std::fprintf(stderr, "FAIL: %s[%zu, %zu] Metal %.9g, CPU %.9g\n",
                         operation, i / cols, i % cols, actual[i], expected[i]);
            std::exit(EXIT_FAILURE);
        }
    }
}

void test_matmul_and_columns(const CpuEngine& cpu, const GpuEngine& gpu) {
    constexpr std::size_t rows = 37, inner = 19, cols = 35;
    const auto lhs_shape = Shape::create({rows, inner});
    const auto rhs_shape = Shape::create({inner, cols});
    const auto output_shape = Shape::create({rows, cols});
    check(lhs_shape && rhs_shape && output_shape, "create rectangular matmul shapes");
    std::array<float, rows * inner> lhs{};
    std::array<float, inner * cols> rhs{};
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        lhs[i] = static_cast<float>(i % 23) / 11.f - 1.f;
    }
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        rhs[i] = static_cast<float>(i % 29) / 14.f - 1.f;
    }

    const auto a = cpu.from_host<float>(*lhs_shape, lhs);
    const auto b = cpu.from_host<float>(*rhs_shape, rhs);
    check(a && b, "create CPU matmul inputs");
    const auto reference = cpu.matmul(*a, *b);
    const auto left = gpu.copy_from(cpu, *a);
    const auto right = gpu.copy_from(cpu, *b);
    check(reference && left && right, "compute reference and upload operands");
    const auto product = run_matmul(gpu, *left, *right);
    check(product.device() == metal && product.layout().is_contiguous()
          && product.layout().shape() == *output_shape, "matmul returns a contiguous Metal matrix");
    std::array<float, rows * cols> expected{}, actual{};
    check(cpu.read(*reference, expected) && gpu.read(product, actual), "read CPU and Metal products");
    check_close(actual, expected, cols, "matmul");
    check_error(gpu.matmul(*left, *left), EngineErrorCode::shape_mismatch, "reject incompatible inner dimensions");
    check_error(gpu.matmul(*left, *b), EngineErrorCode::device_mismatch, "reject a CPU operand");

    // 固定两端加偏置的输入，避免矩阵乘法的舍入差异累积到列求和。
    const auto host_product = cpu.from_host<float>(*output_shape, actual);
    const auto host_bias = cpu.slice_view(*a, 1, 1, 1);
    check(host_product && host_bias, "prepare CPU column operands");
    const auto bias = gpu.copy_from(cpu, *host_bias);
    check(bias.has_value(), "upload an independent bias column");
    const auto host_shifted = cpu.add_column_bias(*host_product, *host_bias);
    const auto shifted = gpu.add_column_bias(product, *bias);
    check(host_shifted && shifted && shifted->layout().shape() == *output_shape && shifted->layout().is_contiguous()
          && cpu.read(*host_shifted, expected) && gpu.read(*shifted, actual), "add a column bias to the Metal product");
    check_close(actual, expected, cols, "add_column_bias");

    const auto host_sums = cpu.sum_columns(*host_shifted);
    const auto sums = gpu.sum_columns(*shifted);
    std::array<float, rows> expected_sums{}, actual_sums{};
    check(host_sums && sums && sums->layout().shape() == bias->layout().shape() && sums->layout().is_contiguous()
          && cpu.read(*host_sums, expected_sums) && gpu.read(*sums, actual_sums), "sum the shifted product into a column");
    check_close(actual_sums, expected_sums, 1, "sum_columns");
}

void test_training_matmul(const CpuEngine& cpu, const GpuEngine& gpu) {
    std::mt19937_64 rng{42};
    const auto matrix = [&](std::size_t rows, std::size_t cols) {
        const auto shape = Shape::create({rows, cols});
        check(shape.has_value(), "create training matrix shape");
        // 取 1/16 的整数倍，784 项以内的乘积和可在 float 中精确表示。
        auto tensor = gpu.generate<float>(*shape, [&] { return (static_cast<float>(rng() % 33) - 16.f) / 16.f; });
        check(tensor.has_value(), "generate training matrix");
        return std::move(*tensor);
    };
    const auto compare = [&](const Tensor<float>& left, const Tensor<float>& right, const char* operation) {
        const auto a = cpu.copy_from(gpu, left);
        const auto b = cpu.copy_from(gpu, right);
        check(a && b, "copy logical operands to CPU");
        const auto reference = cpu.matmul(*a, *b);
        const auto result = run_matmul(gpu, left, right);
        check(reference && result.layout().shape() == reference->layout().shape() && result.layout().is_contiguous(), operation);
        std::vector<float> expected(result.layout().shape().numel()), actual(expected.size());
        check(cpu.read(*reference, expected) && gpu.read(result, actual) && actual == expected, operation);

        // 选取带偏移的偏置列，对照 CPU 分步计算，覆盖分块、尾块和共享输入。
        const auto rows = result.layout().shape().dimensions()[0];
        const auto bias = gpu.slice_view(matrix(rows, 2), 1, 1, 1);
        check(bias.has_value(), "select strided bias");
        const auto host_bias = cpu.copy_from(gpu, *bias);
        check(host_bias.has_value(), "copy reference bias");
        const auto shifted = cpu.add_column_bias(*reference, *host_bias);
        const auto fused = gpu.matmul_bias(left, right, *bias);
        check(shifted && fused && fused->layout().is_contiguous() && fused->layout().shape() == result.layout().shape()
              && cpu.read(*shifted, expected) && gpu.read(*fused, actual) && actual == expected, "W * X + b");
        const auto positive = cpu.where_positive(*shifted, *shifted);
        const auto activated = gpu.matmul_bias_positive(left, right, *bias);
        check(positive && activated && activated->layout().is_contiguous() && activated->layout().shape() == result.layout().shape()
              && cpu.read(*positive, expected) && gpu.read(*activated, actual) && actual == expected, "ReLU(W * X + b)");
    };

    const auto weights = matrix(128, 784);
    const auto input = matrix(784, 16);
    const auto dy = matrix(128, 16);
    const auto wt = gpu.transpose_view(weights);
    const auto xt = gpu.transpose_view(input);
    check(wt && xt, "transpose MNIST operands");
    compare(weights, input, "MNIST forward W * X");
    compare(*wt, dy, "MNIST input gradient W^T * dY");
    compare(dy, *xt, "MNIST weight gradient dY * X^T");
    compare(matrix(10, 64), matrix(64, 16), "ten-class output layer");

    // 关闭基准时也要检查自动调度、分块尾部和同形状的融合乘法。
    compare(matrix(65, 17), matrix(17, 65), "automatic register tile with partial outputs");
    compare(matrix(128, 17), matrix(17, 256), "automatic selection at 32 output tiles");
    compare(matrix(257, 17), matrix(17, 257), "large product with tails on all three axes");

    // [17, 65] × [65, 17] 的三个轴均剩一项。分别使用共享存储和独立存储。
    const auto base = matrix(130, 17);
    const auto reversed = gpu.slice_view(base, 0, 129, 65, -2);
    check(reversed.has_value(), "create a negative row stride");
    const auto transposed = gpu.transpose_view(*reversed);
    check(transposed.has_value(), "transpose a strided operand");
    const auto separate = gpu.clone(*transposed);
    check(separate.has_value(), "clone a strided operand");
    compare(*transposed, *reversed, "shared matrix product with reversed strides");
    compare(*separate, *reversed, "independent matrix product with partial tiles");
}

void test_matmul_views(const GpuEngine& gpu) {
    const auto shape = Shape::create({3, 2});
    check(shape.has_value(), "create matmul view shape");
    const auto input = gpu.from_host<float>(*shape, std::array{1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    check(input.has_value(), "create shared matmul input");
    const auto transposed = gpu.transpose_view(*input);
    const auto reversed = gpu.slice_view(*input, 1, 1, 2, -1);
    check(transposed && reversed, "create transposed and reversed operands");
    const auto product = run_matmul(gpu, *transposed, *reversed);
    std::array<float, 4> out{};
    check(gpu.read(product, out) && out == std::array{44.f, 35.f, 56.f, 44.f},
          "matmul respects transpose and negative stride on shared storage");

    const auto column = gpu.slice_view(product, 1, 1, 1);
    check(column.has_value(), "select the second column of the product");
    const auto identity = gpu.from_host<float>(product.layout().shape(), std::array{1.f, 0.f, 0.f, 1.f});
    check(identity.has_value(), "create identity for aliased bias");
    const auto left_bias = gpu.matmul_bias(product, *identity, *column);
    const auto right_bias = gpu.matmul_bias_positive(*identity, product, *column);
    constexpr std::array shifted{79.f, 70.f, 100.f, 88.f};
    check(left_bias && right_bias && gpu.read(*left_bias, out) && out == shifted && gpu.read(*right_bias, out) && out == shifted,
          "bias may share either matrix allocation");
    const auto repeated = gpu.broadcast_view(*column, product.layout().shape());
    check(repeated.has_value(), "broadcast the column with nonzero offset");
    const auto next = run_matmul(gpu, *input, *repeated);
    std::array<float, 6> values{};
    check(gpu.read(next, values) && values == std::array{123.f, 123.f, 281.f, 281.f, 439.f, 439.f},
          "reuse a broadcast view of a Metal product in the next matmul");
}

void test_empty_matmul(const GpuEngine& gpu, const GpuEngine& other) {
    const auto lhs_shape = Shape::create({2, 0});
    const auto rhs_shape = Shape::create({0, 2});
    const auto square = Shape::create({2, 2});
    check(lhs_shape && rhs_shape && square, "create empty matmul shapes");
    const auto left = gpu.zeros<float>(*lhs_shape);
    const auto right = gpu.zeros<float>(*rhs_shape);
    const auto foreign = other.zeros<float>(*rhs_shape);
    const auto scalar = gpu.zeros<float>(Shape{});
    check(left && right && foreign && scalar, "create empty matmul and invalid operands");
    check_error(gpu.matmul(*left, *foreign), EngineErrorCode::device_mismatch, "check the context even for empty inputs");
    check_error(gpu.matmul(*scalar, *right), EngineErrorCode::layout_error, "reject a scalar matmul input");

    const auto product = gpu.matmul(*left, *right);
    std::array<float, 4> out{1, 2, 3, 4};
    check(product && product->layout().shape() == *square && gpu.read(*product, out) && out == std::array<float, 4>{},
          "zero inner dimension produces a zero-filled nonempty output");
    const auto no_rows = gpu.matmul(*right, *product);
    const auto no_cols = gpu.matmul(*product, *left);
    check(no_rows && no_rows->layout().shape() == *rhs_shape && gpu.read(*no_rows, {}), "preserve zero rows");
    check(no_cols && no_cols->layout().shape() == *lhs_shape && gpu.read(*no_cols, {}), "preserve zero columns");

    const auto column = Shape::create({2, 1});
    check(column.has_value(), "create bias shape");
    const auto bias = gpu.from_host<float>(*column, std::array{-2.f, 1.f});
    const auto foreign_bias = other.zeros<float>(*column);
    const auto empty_bias = gpu.slice_view(*right, 1, 0, 1);
    check(bias && foreign_bias && empty_bias, "create bias operands");
    const auto shifted = gpu.matmul_bias(*left, *right, *bias);
    const auto positive = gpu.matmul_bias_positive(*left, *right, *bias);
    check(shifted && gpu.read(*shifted, out) && out == std::array{-2.f, -2.f, 1.f, 1.f}, "empty dot product retains bias");
    check(positive && gpu.read(*positive, out) && out == std::array{0.f, 0.f, 1.f, 1.f}, "apply ReLU to bias");
    const auto rows = gpu.matmul_bias(*right, *product, *empty_bias);
    const auto cols = gpu.matmul_bias_positive(*product, *left, *bias);
    check(rows && cols && rows->layout().shape() == *rhs_shape && cols->layout().shape() == *lhs_shape, "empty fused results");
    check_error(gpu.matmul_bias(*left, *foreign, *bias), EngineErrorCode::device_mismatch, "reject foreign input");
    check_error(gpu.matmul_bias_positive(*product, *left, *foreign_bias), EngineErrorCode::device_mismatch, "reject foreign bias");
    check_error(gpu.matmul_bias(*left, *product, *bias), EngineErrorCode::shape_mismatch, "reject wrong inner dimension");
    check_error(gpu.matmul_bias_positive(*left, *right, *product), EngineErrorCode::shape_mismatch, "require a column bias");
    check_error(gpu.matmul_bias(*product, *product, *scalar), EngineErrorCode::layout_error, "reject scalar bias");
}

void test_nonfinite_matmul_bias(const GpuEngine& gpu, std::size_t rows, std::size_t inner, std::size_t cols) {
    const auto lhs = Shape::create({rows, inner});
    const auto rhs = Shape::create({inner, cols});
    const auto column = Shape::create({rows, 1});
    check(lhs && rhs && column && rows > 0 && inner > 0 && cols >= 4, "create nonfinite product shapes");
    constexpr float inf = std::numeric_limits<float>::infinity();
    // 非有限值只放在 K 轴最后一项。权重全为 1，避免零乘无穷掩盖尾块错误。
    std::vector<float> input(inner * cols, 0.f);
    input[(inner - 1) * cols] = std::numeric_limits<float>::quiet_NaN();
    input[(inner - 1) * cols + 1] = inf;
    input.back() = -inf;
    const auto w = gpu.generate<float>(*lhs, [] { return 1.f; });
    const auto x = gpu.from_host<float>(*rhs, input);
    const auto b = gpu.generate<float>(*column, [] { return -1.f; });
    check(w && x && b, "upload nonfinite operands");
    const auto shifted = gpu.matmul_bias(*w, *x, *b);
    const auto activated = gpu.matmul_bias_positive(*w, *x, *b);
    std::vector<float> out(rows * cols);
    const auto last = (rows - 1) * cols;
    check(shifted && gpu.read(*shifted, out) && std::isnan(out[last]) && out[last + 1] == inf
          && out[last + 2] == -1.f && out.back() == -inf, "fused bias preserves NaN and infinities");
    check(activated && gpu.read(*activated, out) && std::isnan(out[last]) && out[last + 1] == inf
          && out[last + 2] == 0.f && out.back() == 0.f && !std::signbit(out.back()),
          "fused ReLU propagates NaN and masks negative infinity with positive zero");
}

void test_column_views(const GpuEngine& gpu) {
    const auto shape = Shape::create({2, 3});
    check(shape.has_value(), "create column view shape");
    constexpr std::array values{1.f, 2.f, 4.f, 8.f, 16.f, 32.f};
    const auto source = gpu.from_host<float>(*shape, values);
    check(source.has_value(), "create shared column data");
    const auto matrix = gpu.transpose_view(*source);
    check(matrix.has_value(), "transpose the column data");
    const auto input = gpu.slice_view(*matrix, 1, 1, 2, -1);
    const auto column = gpu.slice_view(*matrix, 1, 1, 1);
    check(input && column, "reverse columns and select an offset bias");
    const auto bias = gpu.slice_view(*column, 0, 2, 3, -1);
    check(bias.has_value(), "reverse bias rows on the shared allocation");

    const auto shifted = gpu.add_column_bias(*input, *bias);
    std::array<float, 6> out{};
    check(shifted && gpu.read(*shifted, out) && out == std::array{40.f, 33.f, 32.f, 18.f, 40.f, 12.f},
          "add overlapping views using both offsets and negative strides");
    const auto sums = gpu.sum_columns(*input);
    std::array<float, 3> totals{};
    check(sums && gpu.read(*sums, totals) && totals == std::array{9.f, 18.f, 36.f}, "sum a reversed transpose");
    const auto repeated = gpu.broadcast_view(*bias, input->layout().shape());
    check(repeated.has_value(), "broadcast a reversed bias");
    const auto repeated_shifted = gpu.add_column_bias(*repeated, *column);
    check(repeated_shifted && gpu.read(*repeated_shifted, out) && out == std::array{40.f, 40.f, 32.f, 32.f, 40.f, 40.f},
          "add a bias to a broadcast input without expanding its storage");
    const auto repeated_sums = gpu.sum_columns(*repeated);
    check(repeated_sums && gpu.read(*repeated_sums, totals) && totals == std::array{64.f, 32.f, 16.f},
          "sum every logical column of a broadcast");
    check(gpu.read(*source, out) && out == values, "column operations preserve shared inputs");
}

void test_column_boundaries(const GpuEngine& gpu, const GpuEngine& other) {
    const auto batch_shape = Shape::create({2, 0});
    const auto bias_shape = Shape::create({2, 1});
    const auto empty_shape = Shape::create({0, 1});
    check(batch_shape && bias_shape && empty_shape, "create empty column shapes");
    const auto batch = gpu.zeros<float>(*batch_shape);
    const auto bias = gpu.zeros<float>(*bias_shape);
    const auto foreign = other.zeros<float>(*bias_shape);
    const auto scalar = gpu.zeros<float>(Shape{});
    check(batch && bias && foreign && scalar, "create column boundary operands");
    const auto shifted = gpu.add_column_bias(*batch, *bias);
    const auto sums = gpu.sum_columns(*batch);
    std::array<float, 2> zeros{1.f, 2.f};
    check(shifted && shifted->layout().shape() == *batch_shape && gpu.read(*shifted, {}), "preserve empty batch");
    check(sums && sums->layout().shape() == *bias_shape && gpu.read(*sums, zeros) && zeros == std::array<float, 2>{},
          "each empty row sums to zero");
    const auto no_rows = gpu.transpose_view(*batch);
    const auto no_bias = gpu.zeros<float>(*empty_shape);
    check(no_rows && no_bias, "create zero-row matrix and bias");
    const auto empty = gpu.add_column_bias(*no_rows, *no_bias);
    const auto empty_sums = gpu.sum_columns(*no_rows);
    check(empty && empty->layout().shape() == no_rows->layout().shape() && empty_sums
          && empty_sums->layout().shape() == *empty_shape, "preserve zero rows in both operations");

    check_error(gpu.add_column_bias(*batch, *batch), EngineErrorCode::shape_mismatch, "require exactly one bias column");
    check_error(gpu.add_column_bias(*batch, *no_bias), EngineErrorCode::shape_mismatch, "require matching bias rows");
    check_error(gpu.add_column_bias(*batch, *foreign), EngineErrorCode::device_mismatch, "reject a foreign bias");
    check_error(other.sum_columns(*batch), EngineErrorCode::device_mismatch, "reject foreign reduction input");
    check_error(gpu.add_column_bias(*batch, *scalar), EngineErrorCode::layout_error, "reject scalar bias");
    check_error(gpu.sum_columns(*scalar), EngineErrorCode::layout_error, "reject scalar reduction");
}

void test_linear(const GpuEngine& gpu) {
    const auto w = Shape::create({2, 3});
    const auto b = Shape::create({2, 1});
    const auto x = Shape::create({3, 2});
    const auto y = Shape::create({2, 2});
    check(w && b && x && y, "create linear shapes");
    const auto weight = gpu.from_host<float>(*w, std::array{1.f, 2.f, 0.f, -1.f, 0.f, 3.f});
    const auto bias = gpu.from_host<float>(*b, std::array{1.f, -2.f});
    const auto input = gpu.from_host<float>(*x, std::array{1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    const auto dy = gpu.from_host<float>(*y, std::array{1.f, 2.f, 3.f, 4.f});
    check(weight && bias && input && dy, "upload linear operands");
    const auto layer = neuralforge::Linear<float>::create(gpu, *weight, *bias);
    check(layer.has_value(), "create linear layer from Metal tensors");
    const auto output = layer->forward(gpu, *input);
    const auto gradients = layer->backward(gpu, *input, *dy);
    std::array<float, 4> values{};
    std::array<float, 6> dx{}, dw{};
    std::array<float, 2> db{};
    check(output && output->layout().shape() == *y && gpu.read(*output, values)
          && values == std::array{8.f, 11.f, 12.f, 14.f}, "Metal Linear forward");
    check(gradients && gpu.read(gradients->dx, dx) && dx == std::array{-2.f, -2.f, 2.f, 4.f, 9.f, 12.f},
          "Metal Linear input gradient");
    check(gpu.read(gradients->dw, dw) && dw == std::array{5.f, 11.f, 17.f, 11.f, 25.f, 39.f},
          "Metal Linear weight gradient");
    check(gpu.read(gradients->db, db) && db == std::array{3.f, 7.f}, "Metal Linear bias gradient");
}

void test_generate(const GpuEngine& gpu) {
    const auto shape = Shape::create({2, 1, 2});
    const auto huge = Shape::create({std::numeric_limits<std::size_t>::max() / sizeof(int) + 1});
    check(shape && huge, "create generator shapes");
    auto next = [value = 0]() mutable { return ++value; };
    const auto generated = gpu.generate<int>(*shape, next);
    std::array<int, 4> values{};
    check(generated && generated->device() == metal && generated->layout().shape() == *shape
          && gpu.read(*generated, values) && values == std::array{1, 2, 3, 4}, "generate in logical row-major order");
    check_error(gpu.generate<int>(*huge, next), EngineErrorCode::size_overflow, "reject oversized generation");
    check(next() == 5, "advance the original generator only for allocated elements");
    auto scalar = gpu.generate<float>(Shape{}, [] { return 3.f; });
    std::array<float, 1> value{};
    check(scalar && gpu.add_inplace(*scalar, *scalar) && gpu.read(*scalar, value) && value[0] == 6.f,
          "generate and double a scalar in place");
}

void test_inplace(const GpuEngine& gpu, const GpuEngine& other) {
    const auto shape = Shape::create({4, 2});
    check(shape.has_value(), "create in-place shape");
    constexpr std::array values{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    auto base = gpu.from_host<float>(*shape, values);
    const auto separate = gpu.from_host<float>(*shape, values);
    check(base && separate, "create independent in-place operands");
    auto dst = gpu.slice_view(*base, 0, 1, 2);
    const auto shifted = gpu.slice_view(*base, 0, 0, 2);
    const auto row = gpu.slice_view(*base, 0, 1, 1);
    auto reversed = gpu.slice_view(*separate, 0, 2, 2, -1);
    check(dst && shifted && row && reversed, "create offset, overlapping and reversed views");
    const auto repeated = gpu.broadcast_view(*row, dst->layout().shape());
    std::array<float, 8> out{};
    check(gpu.add_inplace(*dst, *shifted) && gpu.read(*base, out)
          && out == std::array{1.f, 2.f, 4.f, 6.f, 8.f, 10.f, 7.f, 8.f}, "snapshot shifted aliases");
    check(repeated && gpu.add_scaled_inplace(*dst, *repeated, -0.5f) && gpu.read(*base, out)
          && out == std::array{1.f, 2.f, 2.f, 3.f, 6.f, 7.f, 7.f, 8.f}, "snapshot an overlapping broadcast");
    check(gpu.add_scaled_inplace(*dst, *reversed, -2.f) && gpu.read(*base, out)
          && out == std::array{1.f, 2.f, -8.f, -9.f, 0.f, -1.f, 7.f, 8.f}, "read a reversed source on another buffer");

    const auto unchanged = out;
    check_error(gpu.add_inplace(*dst, *row), EngineErrorCode::shape_mismatch, "reject implicit broadcasting");
    check_error(gpu.add_scaled_inplace(*reversed, *dst, 1.f), EngineErrorCode::unsupported_layout, "reject strided target");
    check_error(other.add_inplace(*dst, *shifted), EngineErrorCode::device_mismatch, "reject foreign updates");
    check(gpu.read(*base, out) && out == unchanged && gpu.read(*separate, out) && out == values,
          "failed updates and source reads preserve storage");
    check(gpu.add_scaled_inplace(*dst, *dst, -1.f) && gpu.read(*base, out)
          && out == std::array{1.f, 2.f, 0.f, 0.f, 0.f, 0.f, 7.f, 8.f}, "subtract the same offset view");
    const auto tail = gpu.slice_view(*separate, 0, 2, 2);
    check(tail && gpu.add_inplace(*dst, *tail) && gpu.read(*base, out)
          && out == std::array{1.f, 2.f, 5.f, 6.f, 7.f, 8.f, 7.f, 8.f}, "honor distinct source and destination offsets");
    auto end = gpu.slice_view(*base, 0, 2, 2);
    check(end && gpu.add_scaled_inplace(*end, *shifted, 2.f) && gpu.read(*base, out)
          && out == std::array{1.f, 2.f, 5.f, 6.f, 9.f, 12.f, 17.f, 20.f}, "update disjoint ranges of one buffer");
    const auto bias = gpu.slice_view(*separate, 0, 2, 1);
    check(bias.has_value(), "slice a row of an independent buffer");
    const auto broadcast = gpu.broadcast_view(*bias, dst->layout().shape());
    check(broadcast && gpu.add_scaled_inplace(*dst, *broadcast, -2.f) && gpu.read(*base, out)
          && out == std::array{1.f, 2.f, -5.f, -6.f, -1.f, 0.f, 17.f, 20.f}, "repeat an independent offset row");

    const auto empty_shape = Shape::create({2, 0, 3});
    check(empty_shape.has_value(), "create empty update shape");
    int calls = 0;
    auto empty = gpu.generate<float>(*empty_shape, [&] { ++calls; return 1.f; });
    const auto foreign = other.zeros<float>(*empty_shape);
    check(empty && foreign && calls == 0 && gpu.add_inplace(*empty, *empty)
          && gpu.add_scaled_inplace(*empty, *empty, 2.f), "skip generation and updates for empty tensors");
    check_error(gpu.add_scaled_inplace(*empty, *foreign, 1.f), EngineErrorCode::device_mismatch, "validate empty source");
}

void test_command_batch(const GpuEngine& gpu, const GpuEngine& other) {
    const auto shape = Shape::create({2, 2});
    const auto row = Shape::create({1, 2});
    check(shape && row, "create batch shapes");
    constexpr std::array values{1.f, 2.f, 3.f, 4.f};
    const auto input = gpu.from_host<float>(*shape, values);
    const auto invalid = gpu.from_host<int>(*row, std::array{0, 2});
    auto dst = gpu.zeros<float>(*shape);
    auto independent = other.from_host<float>(*shape, values);
    check(input && invalid && dst && independent, "create command batch operands");
    const auto shared = gpu;
    std::array<float, 4> out{};
    const auto completed = gpu.with_command_batch([&]() -> EngineResult<void> {
        bool called = false;
        const auto nested = shared.with_command_batch([&]() -> EngineResult<void> {
            called = true;
            return {};
        });
        check_error(nested, EngineErrorCode::invalid_argument, "reject nested batch on a copied engine");
        check(!called, "never invoke a rejected callback");
        {
            // 索引和中间张量都在读回结果前离开作用域。
            std::array<std::size_t, 2> order{1, 0};
            const auto swapped = gpu.gather_columns(*input, order);
            order.fill(0);
            check(swapped.has_value(), "enqueue column gather");
            const auto product = run_matmul(shared, *input, *swapped);
            check(gpu.add_inplace(*dst, product).has_value(), "consume temporary product");
        }
        check(other.add_inplace(*independent, *independent) && other.read(*independent, out)
              && out == std::array{2.f, 4.f, 6.f, 8.f}, "independent context remains synchronous");
        check(shared.read(*dst, out) && out == std::array{10.f, 7.f, 22.f, 15.f}, "read waits for preceding commands");
        check(shared.add_inplace(*dst, *input) && gpu.write(*dst, values), "host write follows pending update");
        return shared.add_inplace(*dst, *input);
    });
    check(completed && gpu.read(*dst, out) && out == std::array{2.f, 4.f, 6.f, 8.f}, "finish remaining work at batch exit");

    const auto rejected = gpu.with_command_batch([&]() -> EngineResult<void> {
        const auto labels = gpu.gather_columns(*invalid, std::array<std::size_t, 2>{1, 0});
        check(labels.has_value(), "enqueue invalid labels");
        const auto gradient = shared.normalized_exp_difference(*dst, *labels);
        check_error(gradient, EngineErrorCode::invalid_argument, "validate labels before returning a gradient");
        return std::unexpected(gradient.error());
    });
    check_error(rejected, EngineErrorCode::invalid_argument, "propagate invalid labels");
    const auto failed = gpu.with_command_batch([&]() -> EngineResult<void> {
        check(gpu.add_inplace(*dst, *input).has_value(), "enqueue update before callback error");
        return std::unexpected(neuralforge::EngineError{EngineErrorCode::io_error});
    });
    check_error(failed, EngineErrorCode::io_error, "propagate callback error");
    check(gpu.read(*dst, out) && out == std::array{3.f, 6.f, 9.f, 12.f}, "a failed callback does not roll back work");

    struct Stop {};
    try {
        static_cast<void>(gpu.with_command_batch([&]() -> EngineResult<void> {
            check(shared.add_inplace(*dst, *input).has_value(), "enqueue update before exception");
            throw Stop{};
        }));
        check(false, "propagate callback exception");
    } catch (const Stop&) {
        check(gpu.read(*dst, out) && out == std::array{4.f, 8.f, 12.f, 16.f}, "complete pending work before rethrowing");
    }
    const auto resumed = shared.with_command_batch([&] { return gpu.add_inplace(*dst, *input); });
    check(resumed && gpu.read(*dst, out) && out == std::array{5.f, 10.f, 15.f, 20.f}, "run another batch after an exception");

    const auto zero = gpu.zeros<float>(*shape);
    check(zero.has_value(), "create reference zeros");
    std::optional<Tensor<float>> retained;
    const auto kept = gpu.with_command_batch([&]() -> EngineResult<void> {
        // 第一次同步后只剩切片持有乘积，等长输出不能复用它的缓冲区。
        const auto slice = gpu.slice_view(run_matmul(gpu, *input, *input), 0, 1, 1);
        std::array<float, 2> saved{};
        check(slice && shared.read(*slice, saved) && saved == std::array{15.f, 22.f}, "read a view of a temporary product");
        const auto replacement = run_matmul(shared, *input, *zero);
        check(gpu.read(replacement, out) && out == std::array<float, 4>{}, "compute a second product after synchronization");
        check(gpu.read(*slice, saved) && saved == std::array{15.f, 22.f}, "preserve storage retained by a live view");
        retained = *slice;
        return {};
    });
    check(kept.has_value(), "retain a view across command boundaries");
    const auto next = shared.with_command_batch([&]() -> EngineResult<void> {
        const auto replacement = run_matmul(gpu, *input, *zero);
        check(gpu.read(replacement, out) && out == std::array<float, 4>{}, "write an equal-sized result in the next batch");
        std::array<float, 2> saved{};
        check(retained && gpu.read(*retained, saved) && saved == std::array{15.f, 22.f}, "keep an escaped slice across batches");
        return {};
    });
    check(next.has_value(), "share the buffer pool between engine copies");

    // 临时张量在提交前销毁。连续批次反复申请相同大小的缓冲区，结果应只依赖本轮输入。
    for (const int steps : {7, 4, 7}) {
        check(gpu.zero_inplace(*dst).has_value(), "clear accumulated products");
        const auto status = gpu.with_command_batch([&]() -> EngineResult<void> {
            for (int i = 1; i <= steps; ++i) {
                const auto temporary = gpu.scaled_difference(*input, *zero, static_cast<float>(i));
                check(temporary && gpu.add_inplace(*dst, *temporary), "consume each temporary before releasing it");
            }
            return {};
        });
        const auto sum = static_cast<float>(steps * (steps + 1) / 2);
        check(status && gpu.read(*dst, out) && out == std::array{sum, 2 * sum, 3 * sum, 4 * sum}, "reuse storage across batches");
    }
}

template<typename Engine>
auto run_sgd_step(const Engine& engine) {
    std::mt19937_64 rng(1234);
    const auto layer = neuralforge::Linear<float>::create(engine, 2, 2, rng);
    const auto optimizer = neuralforge::SGD<float>::create(0.0625f);
    const auto shape = Shape::create({2, 2});
    check(layer && optimizer && shape, "initialize a seeded linear layer and optimizer");
    auto parameters = layer->make_parameters(engine);
    const auto input = engine.template from_host<float>(*shape, std::array{1.f, -1.f, 0.f, 1.f});
    check(parameters && input, "bind training parameters and input");
    const auto y = layer->forward(engine, *input);
    std::array<float, 4> before{}, after{};
    check(y && engine.read(*y, before), "read initial predictions");
    // L = sum(y²) / 2，故 dy = y。重复累加两次相同的梯度，再执行一次更新。
    const auto grad = layer->backward(engine, *input, *y);
    check(grad.has_value(), "compute linear gradients");
    auto& [weight, bias] = *parameters;
    for (int i = 0; i < 2; ++i) {
        check(weight.accumulate_grad(engine, grad->dw) && bias.accumulate_grad(engine, grad->db),
              "accumulate both parameter gradients");
    }
    check(optimizer->step(engine, weight) && optimizer->step(engine, bias), "apply SGD to both parameters");
    const auto updated = layer->forward(engine, *input);
    check(updated && engine.read(*updated, after) && before != after, "the layer observes the parameter updates");
    return std::pair{before, after};
}

void test_index_limit(const GpuEngine& gpu) {
    // 广播让内积长度超出 Metal 内核的索引范围，输入和输出都只需要一个元素。
    constexpr auto inner = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1;
    const auto unit = Shape::create({1, 1});
    const auto row = Shape::create({1, inner});
    const auto col = Shape::create({inner, 1});
    check(unit && row && col, "create oversized logical matmul shapes");
    const auto input = gpu.zeros<float>(*unit);
    check(input.has_value(), "create single-element backing storage");
    const auto left = gpu.broadcast_view(*input, *row);
    const auto right = gpu.broadcast_view(*input, *col);
    check(left && right, "broadcast operands beyond the kernel index range");
    check_error(gpu.matmul(*left, *right), EngineErrorCode::size_overflow, "reject oversized inner dimension");
    check_error(gpu.sum_columns(*left), EngineErrorCode::size_overflow, "reject oversized column count");
    check_error(gpu.add_column_bias(*left, *input), EngineErrorCode::size_overflow, "reject oversized bias output");
    check_error(gpu.sum_columns(*right), EngineErrorCode::size_overflow, "reject oversized reduction output");

    // 两侧均为空，偏置只占一个元素。输出各维可索引，但总元素数超限。
    constexpr auto extent = std::size_t{1} << 28;
    const auto lhs_shape = Shape::create({extent, 0});
    const auto rhs_shape = Shape::create({0, extent});
    const auto bias_shape = Shape::create({extent, 1});
    check(lhs_shape && rhs_shape && bias_shape, "create shapes for an oversized empty dot product");
    const auto lhs = gpu.zeros<float>(*lhs_shape);
    const auto rhs = gpu.zeros<float>(*rhs_shape);
    const auto bias = gpu.broadcast_view(*input, *bias_shape);
    check(lhs && rhs && bias, "create empty operands and a broadcast bias");
    check_error(gpu.matmul(*lhs, *rhs), EngineErrorCode::size_overflow, "reject oversized zero-filled output");
    check_error(gpu.matmul_bias(*lhs, *rhs, *bias), EngineErrorCode::size_overflow, "reject oversized bias fallback");
    check_error(gpu.matmul_bias_positive(*lhs, *rhs, *bias), EngineErrorCode::size_overflow, "reject oversized ReLU fallback");
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create(metal);
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu && gpu->valid() && gpu->device() == metal, "create the Metal engine");
    const auto cpu = CpuEngine::create();
    const auto other = GpuEngine::create(metal);
    check(cpu && other, "create CPU and independent Metal engines");
    test_transfers(*gpu, *other);
    test_write_many(*gpu, *other);
    test_copies(*gpu, *other);
    test_copies(*cpu, *gpu);
    test_copies(*gpu, *cpu);
    test_scalar_and_empty(*cpu, *gpu, *other);
    test_matmul_and_columns(*cpu, *gpu);
    test_training_matmul(*cpu, *gpu);
    test_matmul_views(*gpu);
    test_empty_matmul(*gpu, *other);
    test_nonfinite_matmul_bias(*gpu, 1, 1, 4);
    test_nonfinite_matmul_bias(*gpu, 17, 17, 17);
    test_column_views(*gpu);
    test_column_boundaries(*gpu, *other);
    test_linear(*gpu);
    test_generate(*gpu);
    test_inplace(*gpu, *other);
    test_command_batch(*gpu, *other);
    const auto [expected_before, expected_after] = run_sgd_step(*cpu);
    const auto [before, after] = run_sgd_step(*gpu);
    check_close(before, expected_before, 2, "seeded Linear forward");
    check_close(after, expected_after, 2, "Linear after SGD");
    test_index_limit(*gpu);
    std::puts("Metal engine checks passed");
}
