#include <neuralforge/engine/cpu_engine.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

namespace {

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_host_transfers(const neuralforge::CpuEngine& cpu, const neuralforge::CpuEngine& other) {
    using neuralforge::EngineErrorCode;
    auto shape = neuralforge::Shape::create({2, 3});
    check(shape.has_value(), "create transfer shape");
    std::array<float, 6> host{1, 2, 3, 4, 5, 6};
    const auto initial = host;
    auto tensor = cpu.from_host<float>(*shape, host);
    check(tensor && tensor->layout().is_contiguous() && tensor->layout().shape() == *shape,
          "import contiguous 2x3 tensor");
    host.fill(-1);
    std::array<float, 6> result{};
    check(cpu.read(*tensor, result) && result == initial, "tensor owns the imported values");

    auto alias = *tensor;
    check(cpu.write(alias, host) && cpu.read(*tensor, result) && result == host,
          "write through a tensor copy updates the original");

    const std::array<float, 2> short_input{8, 9};
    auto short_import = cpu.from_host<float>(*shape, short_input);
    check(!short_import && short_import.error().code == EngineErrorCode::element_count_mismatch,
          "import requires the exact element count");
    auto short_write = cpu.write(alias, short_input);
    check(!short_write && short_write.error().code == EngineErrorCode::element_count_mismatch,
          "reject a partial overwrite");
    auto foreign_write = other.write(alias, initial);
    check(!foreign_write && foreign_write.error().code == EngineErrorCode::device_mismatch,
          "reject writes from a different context");
    check(cpu.read(*tensor, result) && result == host, "failed writes preserve every element");
}

void test_scalar_and_empty_transfers(const neuralforge::CpuEngine& cpu) {
    using neuralforge::f16;
    const std::array<f16, 1> value{f16::from_bits(0x7e13)};
    auto scalar = cpu.from_host<f16>(neuralforge::Shape{}, value);
    std::array<f16, 1> result{};
    check(scalar && scalar->layout().shape().is_scalar() && cpu.read(*scalar, result)
          && result[0].bits() == value[0].bits(), "scalar import preserves f16 bits");

    auto shape = neuralforge::Shape::create({2, 0, 3});
    check(shape.has_value(), "create empty shape");
    auto empty = cpu.from_host<float>(*shape, {});
    check(empty && empty->valid() && empty->layout().shape() == *shape, "import preserves empty shape");
    check(cpu.write(*empty, {}) && cpu.read(*empty, {}), "empty transfers accept an empty span");

    auto moved = std::move(*empty);
    auto read = cpu.read(*empty, {});
    auto view = cpu.transpose_view(*empty);
    check(moved.valid() && !read && read.error().code == neuralforge::EngineErrorCode::invalid_tensor,
          "empty transfers still reject a moved-from tensor");
    check(!view && view.error().code == neuralforge::EngineErrorCode::invalid_tensor,
          "view creation validates the tensor before transforming its layout");
}

void test_generate(const neuralforge::CpuEngine& cpu) {
    using neuralforge::Shape;
    struct Counter {
        Counter() = default;
        Counter(const Counter&) = delete;
        int calls{};
        int operator()() & { return ++calls; }
    };

    const auto matrix = Shape::create({2, 3});
    const auto empty = Shape::create({2, 0, 3});
    const auto huge = Shape::create({std::numeric_limits<std::size_t>::max() / sizeof(double) + 1});
    check(matrix && empty && huge, "create generator shapes");

    Counter next;
    const auto tensor = cpu.generate<double>(*matrix, next);
    std::array<double, 6> values{};
    check(tensor && tensor->layout().shape() == *matrix && tensor->layout().is_contiguous()
          && cpu.read(*tensor, values) && values == std::array{1., 2., 3., 4., 5., 6.} && next.calls == 6,
          "generate in row-major order without copying the generator");

    const auto zero = cpu.generate<double>(*empty, next);
    check(zero && zero->layout().shape() == *empty && next.calls == 6, "skip generation for empty tensors");
    const auto overflow = cpu.generate<double>(*huge, next);
    check(!overflow && overflow.error().code == neuralforge::EngineErrorCode::size_overflow && next.calls == 6,
          "reject byte overflow before calling the generator");

    const auto scalar = cpu.generate<int>(Shape{}, Counter{});
    std::array<int, 1> value{};
    check(scalar && scalar->layout().shape().is_scalar() && cpu.read(*scalar, value) && value[0] == 1,
          "generate a scalar from a temporary generator");
}

void test_views(const neuralforge::CpuEngine& cpu, const neuralforge::CpuEngine& other) {
    using neuralforge::EngineErrorCode;
    using neuralforge::Shape;
    const auto rows = Shape::create({2, 3});
    const auto pairs = Shape::create({3, 2});
    const auto rank_three = Shape::create({3, 1, 2});
    check(rows && pairs && rank_three, "create view shapes");

    const std::array<int, 6> initial{1, 2, 3, 4, 5, 6};
    const std::array<int, 6> transposed{1, 4, 2, 5, 3, 6};
    auto input = cpu.from_host<int>(*rows, initial);
    check(input.has_value(), "create view input");
    auto view = cpu.transpose_view(*input);
    auto reshape = cpu.reshape_view(*input, *pairs);
    check(view && reshape && view->layout().shape() == *pairs && reshape->layout().shape() == *pairs
          && input->layout().shape() == *rows, "views own their shape");
    std::array<int, 6> out{};
    check(cpu.read(*reshape, out) && out == initial, "reshape preserves logical order");
    check(cpu.read(*view, out) && out == transposed, "transpose reads in logical row-major order");

    auto nested = cpu.reshape_view(*view, *rank_three);
    auto restored = cpu.transpose_view(*view);
    check(nested && cpu.read(*nested, out) && out == transposed, "read a rank-three strided view");
    check(restored && cpu.read(*restored, out) && out == initial, "two transposes restore row order");

    std::array<int, 2> short_buffer{9, 8};
    auto short_read = cpu.read(*view, short_buffer);
    check(!short_read && short_read.error().code == EngineErrorCode::element_count_mismatch
          && short_buffer == std::array<int, 2>{9, 8}, "failed read preserves the destination");
    auto foreign = other.transpose_view(*input);
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch, "reject a foreign view");

    const std::array<int, 6> update{10, 20, 30, 40, 50, 60};
    auto rejected = cpu.write(*view, update);
    check(!rejected && rejected.error().code == EngineErrorCode::unsupported_layout
          && cpu.read(*input, out) && out == initial, "strided write preserves shared storage");
    check(cpu.write(*reshape, update) && cpu.read(*view, out)
          && out == std::array<int, 6>{10, 40, 20, 50, 30, 60}, "views observe writes to shared storage");

    auto bad_rank = cpu.transpose_view(*nested);
    check(!bad_rank && bad_rank.error().code == EngineErrorCode::layout_error
          && bad_rank.error().layout == neuralforge::LayoutError::rank_mismatch, "transpose requires rank two");
}

void test_degenerate_transpose(const neuralforge::CpuEngine& cpu) {
    const auto row_shape = neuralforge::Shape::create({1, 3});
    const auto empty_shape = neuralforge::Shape::create({2, 0});
    const auto empty_transposed_shape = neuralforge::Shape::create({0, 2});
    check(row_shape && empty_shape && empty_transposed_shape, "create degenerate matrix shapes");
    auto row = cpu.zeros<int>(*row_shape);
    auto empty = cpu.zeros<int>(*empty_shape);
    check(row && empty, "create single-row and empty tensors");
    auto column = cpu.transpose_view(*row);
    const std::array<int, 3> values{1, 2, 3};
    std::array<int, 3> out{};
    check(column && cpu.write(*column, values) && cpu.read(*row, out) && out == values,
          "a contiguous transposed column is writable");
    auto empty_view = cpu.transpose_view(*empty);
    check(empty_view && empty_view->layout().shape() == *empty_transposed_shape
          && cpu.read(*empty_view, {}) && cpu.write(*empty_view, {}), "empty transposed matrix transfers");
}

void test_slice_view(const neuralforge::CpuEngine& cpu) {
    const auto shape = neuralforge::Shape::create({3, 2});
    check(shape.has_value(), "create slice input shape");
    const std::array<int, 6> initial{1, 2, 3, 4, 5, 6};
    auto input = cpu.from_host<int>(*shape, initial);
    check(input.has_value(), "create slice input");

    auto reversed = cpu.slice_view(*input, 0, 2, 3, -1);
    std::array<int, 6> out{};
    check(reversed && cpu.read(*reversed, out) && out == std::array<int, 6>{5, 6, 3, 4, 1, 2},
          "negative row stride reverses row order and preserves columns");

    auto middle_row = cpu.slice_view(*input, 0, 1, 1);
    const std::array<int, 2> update{30, 40};
    check(middle_row && cpu.write(*middle_row, update), "write a contiguous slice at a nonzero offset");
    check(cpu.read(*input, out) && out == std::array<int, 6>{1, 2, 30, 40, 5, 6},
          "writing the middle row preserves both neighboring rows");
}

void test_broadcast_view(const neuralforge::CpuEngine& cpu) {
    const auto column = neuralforge::Shape::create({2, 1});
    const auto matrix = neuralforge::Shape::create({2, 3});
    check(column && matrix, "create broadcast shapes");
    const std::array<int, 2> initial{10, 20};
    auto input = cpu.from_host<int>(*column, initial);
    check(input.has_value(), "create broadcast input");
    auto expanded = cpu.broadcast_view(*input, *matrix);
    std::array<int, 6> out{};
    check(expanded && cpu.read(*expanded, out) && out == std::array<int, 6>{10, 10, 10, 20, 20, 20},
          "zero column stride repeats each input value");
    auto sums = cpu.sum_columns(*expanded);
    std::array<int, 2> totals{};
    check(sums && cpu.read(*sums, totals) && totals == std::array{30, 60},
          "sum_columns counts each logical column of a broadcast");

    const std::array<int, 6> attempted{1, 2, 3, 4, 5, 6};
    const auto status = cpu.write(*expanded, attempted);
    check(!status && status.error().code == neuralforge::EngineErrorCode::overlapping_write,
          "broadcast write reports overlapping addresses");
    std::array<int, 2> original{};
    check(cpu.read(*input, original) && original == initial, "rejected broadcast write preserves both values");
}

void test_matmul(const neuralforge::CpuEngine& cpu) {
    const auto input_shape = neuralforge::Shape::create({3, 2});
    const auto gram_shape = neuralforge::Shape::create({2, 2});
    check(input_shape && gram_shape, "create Gram matrix shapes");
    auto input = cpu.from_host<float>(*input_shape, std::array<float, 6>{1, 2, 3, 4, 5, 6});
    check(input.has_value(), "create Gram matrix input");
    auto transposed = cpu.transpose_view(*input);
    check(transposed.has_value(), "transpose Gram matrix input");

    auto gram = cpu.matmul(*transposed, *input);
    std::array<float, 4> values{};
    check(gram && gram->layout().shape() == *gram_shape && gram->layout().is_contiguous(),
          "Gram matrix is a contiguous 2x2 tensor");
    check(cpu.read(*gram, values) && values == std::array<float, 4>{35, 44, 44, 56},
          "matmul computes all four dot products from a transposed view");
}

void test_empty_matmul(const neuralforge::CpuEngine& cpu) {
    using neuralforge::Shape;
    const auto two_by_zero = Shape::create({2, 0});
    const auto zero_by_three = Shape::create({0, 3});
    const auto two_by_three = Shape::create({2, 3});
    check(two_by_zero && zero_by_three && two_by_three, "create zero-inner-dimension shapes");
    auto left = cpu.zeros<float>(*two_by_zero);
    auto right = cpu.zeros<float>(*zero_by_three);
    check(left && right, "create zero-inner-dimension inputs");
    auto zeros = cpu.matmul(*left, *right);
    std::array<float, 6> values{1, 2, 3, 4, 5, 6};
    check(zeros && zeros->layout().shape() == *two_by_three && cpu.read(*zeros, values)
          && values == std::array<float, 6>{}, "zero inner dimension produces six zeros");

    // A broadcast can represent this input, but packing it into a Matrix would overflow its byte count.
    constexpr auto k = std::numeric_limits<std::size_t>::max() / sizeof(double) + 1;
    const auto zero_by_k = Shape::create({0, k});
    const auto k_by_one = Shape::create({k, 1});
    const auto zero_by_one = Shape::create({0, 1});
    check(zero_by_k && k_by_one && zero_by_one, "create zero-row product shapes");
    auto no_rows = cpu.zeros<double>(*zero_by_k);
    auto scalar = cpu.zeros<double>(Shape{});
    check(no_rows && scalar, "create empty left operand and scalar backing storage");
    auto broadcast = cpu.broadcast_view(*scalar, *k_by_one);
    check(broadcast.has_value(), "create a large logical right operand");
    auto empty = cpu.matmul(*no_rows, *broadcast);
    check(empty && empty->layout().shape() == *zero_by_one && cpu.read(*empty, {}),
          "zero-row output preserves shape and skips packing the inputs");
}

void test_add_column_bias(const neuralforge::CpuEngine& cpu) {
    const auto matrix = neuralforge::Shape::create({3, 2});
    const auto column = neuralforge::Shape::create({3, 1});
    check(matrix && column, "create column bias shapes");
    const std::array input_values{5, 11, 3, 5, 2, 6};
    const std::array bias_values{3, -5, 10};
    auto input = cpu.from_host<int>(*matrix, input_values);
    auto bias = cpu.from_host<int>(*column, bias_values);
    check(input && bias, "create column bias operands");
    auto reversed = cpu.slice_view(*bias, 0, 2, 3, -1);
    check(reversed.has_value(), "reverse the bias to obtain logical values 10, -5, 3");

    auto result = cpu.add_column_bias(*input, *reversed);
    std::array<int, 6> out{};
    check(result && result->layout().shape() == *matrix && result->layout().is_contiguous()
          && cpu.read(*result, out) && out == std::array{15, 21, -2, 0, 5, 9},
          "each sample receives the bias in logical row order");
    auto flipped = cpu.slice_view(*input, 1, 1, 2, -1);
    check(flipped.has_value(), "reverse the input columns");
    auto shifted = cpu.add_column_bias(*flipped, *reversed);
    check(shifted && cpu.read(*shifted, out) && out == std::array{21, 15, 0, -2, 9, 5},
          "column bias addition respects both operands' offsets and strides");
    check(cpu.read(*input, out) && out == input_values, "column bias addition preserves the input");
    std::array<int, 3> bias_after{};
    check(cpu.read(*bias, bias_after) && bias_after == bias_values, "column bias addition preserves bias storage");

    const auto empty_shape = neuralforge::Shape::create({3, 0});
    check(empty_shape.has_value(), "create empty batch shape");
    auto empty = cpu.zeros<int>(*empty_shape);
    check(empty.has_value(), "create empty batch");
    auto empty_result = cpu.add_column_bias(*empty, *reversed);
    check(empty_result && empty_result->layout().shape() == *empty_shape && cpu.read(*empty_result, {}),
          "column bias addition preserves the empty batch shape");
    auto invalid = cpu.add_column_bias(*empty, *input);
    check(!invalid && invalid.error().code == neuralforge::EngineErrorCode::shape_mismatch,
          "empty batches still require a bias with one column");
}

void test_sum_columns(const neuralforge::CpuEngine& cpu, const neuralforge::CpuEngine& other) {
    using neuralforge::EngineErrorCode;
    using neuralforge::Shape;
    using neuralforge::f16;
    const auto matrix = Shape::create({3, 2});
    const auto column = Shape::create({3, 1});
    check(matrix && column, "create column reduction shapes");
    auto input = cpu.from_host<int>(*matrix, std::array{1, 2, 3, 4, 5, 6});
    check(input.has_value(), "create column reduction input");
    auto sums = cpu.sum_columns(*input);
    std::array<int, 3> totals{};
    check(sums && sums->layout().shape() == *column && sums->layout().is_contiguous()
          && cpu.read(*sums, totals) && totals == std::array{3, 7, 11},
          "sum_columns reduces each row to one element");

    auto transposed = cpu.transpose_view(*input);
    check(transposed.has_value(), "transpose column reduction input");
    auto reversed = cpu.slice_view(*transposed, 0, 1, 2, -1);
    check(reversed.has_value(), "reverse transposed rows");
    auto strided_sums = cpu.sum_columns(*reversed);
    std::array<int, 2> strided_totals{};
    check(strided_sums && cpu.read(*strided_sums, strided_totals) && strided_totals == std::array{12, 9},
          "sum_columns follows negative row stride and non-unit column stride");

    const auto empty_shape = Shape::create({3, 0});
    check(empty_shape.has_value(), "create empty reduction shape");
    auto empty = cpu.zeros<int>(*empty_shape);
    check(empty.has_value(), "create empty reduction input");
    auto zeros = cpu.sum_columns(*empty);
    check(zeros && zeros->layout().shape() == *column && cpu.read(*zeros, totals)
          && totals == std::array{0, 0, 0}, "empty rows each sum to zero");

    constexpr auto rows = std::numeric_limits<std::size_t>::max() / sizeof(double) + 1;
    const auto huge_shape = Shape::create({rows, 0});
    check(huge_shape.has_value(), "create large empty reduction shape");
    auto huge = cpu.zeros<double>(*huge_shape);
    check(huge.has_value(), "large empty input needs no element storage");
    auto overflow = cpu.sum_columns(*huge);
    check(!overflow && overflow.error().code == EngineErrorCode::size_overflow,
          "an empty input can still require an oversized output column");

    const auto row = Shape::create({1, 3});
    check(row.has_value(), "create half precision row shape");
    auto half = cpu.from_host<f16>(*row, std::array<f16, 3>{2048.f, 1.f, -2048.f});
    check(half.has_value(), "create half precision input");
    auto half_sum = cpu.sum_columns(*half);
    std::array<f16, 1> value{};
    check(half_sum && cpu.read(*half_sum, value) && value[0] == f16(1.f),
          "sum_columns accumulates in float before rounding to f16");

    auto foreign = other.sum_columns(*input);
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch,
          "sum_columns rejects a foreign tensor");
    auto scalar = cpu.zeros<int>(Shape{});
    check(scalar.has_value(), "create scalar reduction input");
    auto invalid = cpu.sum_columns(*scalar);
    check(!invalid && invalid.error().code == EngineErrorCode::layout_error
          && invalid.error().layout == neuralforge::LayoutError::rank_mismatch,
          "sum_columns requires a rank-two tensor");
}

void test_matrix_differences(const neuralforge::CpuEngine& cpu) {
    using neuralforge::Shape;
    using neuralforge::f16;
    const auto matrix = Shape::create({2, 3});
    const auto column = Shape::create({2, 1});
    check(matrix && column, "create difference shapes");
    auto input = cpu.from_host<double>(*matrix, std::array{1., 2., 3., 4., 5., 6.});
    auto offsets = cpu.from_host<double>(*column, std::array{5., 1.});
    check(input && offsets, "create difference operands");
    auto reversed = cpu.slice_view(*input, 0, 1, 2, -1);
    auto repeated = cpu.broadcast_view(*offsets, *matrix);
    check(reversed && repeated, "create difference views");

    auto distance = cpu.squared_distance(*reversed, *repeated);
    auto normalized = cpu.squared_distance(*reversed, *repeated, 2);
    auto scaled = cpu.scaled_difference(*reversed, *repeated, -0.5);
    std::array<double, 6> values{};
    check(distance && *distance == 7., "sum squared differences using negative and zero strides");
    check(normalized && *normalized == 3.5, "divide the squared distance by the specified divisor");
    check(scaled && scaled->layout().shape() == *matrix && scaled->layout().is_contiguous()
          && cpu.read(*scaled, values) && values == std::array{0.5, 0., -0.5, 0., -0.5, -1.},
          "scale signed differences in logical row order");

    // The difference exceeds the f16 range, but its scaled value fits.
    const auto one = Shape::create({1, 1});
    check(one.has_value(), "create half precision difference shape");
    auto a = cpu.from_host<f16>(*one, std::array<f16, 1>{40000});
    auto b = cpu.from_host<f16>(*one, std::array<f16, 1>{-40000});
    check(a && b, "create half precision operands");
    auto sum = cpu.squared_distance(*a, *b);
    auto half = cpu.scaled_difference(*a, *b, 0.5f);
    std::array<f16, 1> value{};
    check(sum && *sum == 6.4e9f && half && cpu.read(*half, value) && value[0] == f16{40000},
          "promote both operands before subtraction");
    check(cpu.zero_inplace(*half) && cpu.read(*a, value) && value[0] == f16{40000}
          && cpu.read(*b, value) && value[0] == f16{-40000}, "scaled output owns independent storage");
}

template<neuralforge::TrainingValue T>
void test_where_positive(const neuralforge::CpuEngine& cpu) {
    using neuralforge::Shape;
    const auto matrix = Shape::create({2, 4});
    const auto row = Shape::create({1, 4});
    check(matrix && row, "create selection shapes");
    const T nan = std::numeric_limits<float>::quiet_NaN();
    const T inf = std::numeric_limits<float>::infinity();
    auto base = cpu.from_host<T>(*matrix, std::array<T, 8>{nan, -0.f, 3, 4, 1, 2, -1, 0});
    auto source = cpu.from_host<T>(*row, std::array<T, 4>{-2, -0.f, nan, inf});
    check(base && source, "create selection operands");
    auto condition = cpu.slice_view(*base, 0, 1, 2, -1);
    auto values = cpu.broadcast_view(*source, *matrix);
    check(condition && values, "reverse condition rows and broadcast values");

    auto selected = cpu.where_positive(*condition, *values);
    std::array<T, 8> out{};
    check(selected && selected->layout().shape() == *matrix && selected->layout().is_contiguous()
          && cpu.read(*selected, out), "pack selected values in logical order");
    const auto positive_zero = [](T x) { return x == T{} && !std::signbit(static_cast<float>(x)); };
    check(out[0] == T{-2} && out[1] == T{} && std::signbit(static_cast<float>(out[1]))
          && std::isnan(static_cast<float>(out[6])) && out[7] == inf, "preserve values at positive conditions");
    check(positive_zero(out[2]) && positive_zero(out[3]) && positive_zero(out[5]),
          "nonpositive conditions mask NaN, infinity and negative zero to positive zero");
    check(std::isnan(static_cast<float>(out[4])), "propagate a NaN condition");

    auto same = cpu.where_positive(*base, *base);
    check(same && cpu.read(*same, out) && positive_zero(out[1]) && out[2] == T{3} && positive_zero(out[6]),
          "allow the same tensor as condition and values");
    std::array<T, 4> original{};
    check(cpu.zero_inplace(*same) && cpu.zero_inplace(*selected) && cpu.read(*base, out) && out[2] == T{3}
          && out[6] == T{-1} && cpu.read(*source, original) && original[0] == T{-2}, "independent selection storage");
}

void test_matrix_pair_inputs(const neuralforge::CpuEngine& cpu, const neuralforge::CpuEngine& other) {
    using neuralforge::EngineErrorCode;
    using neuralforge::Shape;
    const auto shape = Shape::create({2, 0});
    check(shape.has_value(), "create empty difference shape");
    auto empty = cpu.zeros<float>(*shape);
    auto foreign = other.zeros<float>(*shape);
    auto scalar = cpu.zeros<float>(Shape{});
    check(empty && foreign && scalar, "create difference validation operands");
    auto distance = cpu.squared_distance(*empty, *empty);
    auto scaled = cpu.scaled_difference(*empty, *empty, 1.f);
    check(distance && *distance == 0.f && scaled && scaled->layout().shape() == *shape,
          "empty differences have a zero sum and preserve shape");
    auto selected = cpu.where_positive(*empty, *empty);
    check(selected && selected->layout().shape() == *shape, "empty selection preserves shape");
    const auto invalid_mean = cpu.squared_distance(*empty, *empty, 0);
    check(!invalid_mean && invalid_mean.error().code == EngineErrorCode::empty_reduction,
          "reject a zero divisor even for an empty sum");

    const auto reject = [&](const auto& a, const auto& b, EngineErrorCode code) {
        auto sum = cpu.squared_distance(a, b);
        auto diff = cpu.scaled_difference(a, b, 1.f);
        check(!sum && sum.error().code == code && !diff && diff.error().code == code,
              "difference operations validate operands before returning an empty result");
        auto selection = cpu.where_positive(a, b);
        check(!selection && selection.error().code == code, "validate both inputs before an empty selection");
    };
    auto transposed = cpu.transpose_view(*empty);
    check(transposed.has_value(), "transpose empty difference input");
    reject(*empty, *transposed, EngineErrorCode::shape_mismatch);
    reject(*empty, *foreign, EngineErrorCode::device_mismatch);
    reject(*empty, *scalar, EngineErrorCode::layout_error);
    auto moved = std::move(*empty);
    reject(*empty, moved, EngineErrorCode::invalid_tensor);
}

void test_inplace_views(const neuralforge::CpuEngine& cpu) {
    using neuralforge::EngineErrorCode;
    using neuralforge::Shape;

    auto rows = Shape::create({3, 2});
    auto square = Shape::create({2, 2});
    check(rows && square, "create in-place shapes");
    auto base = cpu.from_host<float>(*rows, std::array{1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    auto dst = cpu.from_host<float>(*square, std::array{1.f, 2.f, 3.f, 4.f});
    check(base && dst, "create in-place tensors");
    auto first = cpu.slice_view(*base, 0, 0, 2);
    auto last = cpu.slice_view(*base, 0, 1, 2);
    check(first && last, "create overlapping row slices");

    std::array<float, 4> result{};
    check(cpu.add_inplace(*dst, *last) && cpu.read(*dst, result)
          && result == std::array{4.f, 6.f, 8.f, 10.f}, "read a contiguous source at a nonzero offset");
    std::array<float, 6> values{};
    check(cpu.add_inplace(*last, *first) && cpu.read(*base, values)
          && values == std::array{1.f, 2.f, 4.f, 6.f, 8.f, 10.f}, "use original values for shifted overlap");

    auto transpose = cpu.transpose_view(*last);
    check(transpose.has_value(), "transpose a slice");
    auto add = cpu.add_inplace(*transpose, *dst);
    auto zero = cpu.zero_inplace(*transpose);
    check(!add && add.error().code == EngineErrorCode::unsupported_layout &&
          !zero && zero.error().code == EngineErrorCode::unsupported_layout,
          "reject non-contiguous in-place targets");
    check(cpu.read(*base, values) && values == std::array{1.f, 2.f, 4.f, 6.f, 8.f, 10.f},
          "failed writes leave the backing storage unchanged");
    check(cpu.zero_inplace(*last) && cpu.read(*base, values)
          && values == std::array{1.f, 2.f, 0.f, 0.f, 0.f, 0.f}, "zero only the selected rows");
}

void test_scaled_inplace_views(const neuralforge::CpuEngine& cpu) {
    using neuralforge::EngineErrorCode;
    const auto shape = neuralforge::Shape::create({4});
    check(shape.has_value(), "create scaled addition shape");
    auto base = cpu.from_host<float>(*shape, std::array{1.f, 2.f, 3.f, 4.f});
    check(base.has_value(), "create scaled addition input");
    auto first = cpu.slice_view(*base, 0, 0, 3);
    auto last = cpu.slice_view(*base, 0, 1, 3);
    auto reversed = cpu.slice_view(*base, 0, 3, 4, -1);
    check(first && last && reversed, "create scaled addition views");

    std::array<float, 4> values{};
    auto rejected = cpu.add_scaled_inplace(*reversed, *base, 2.f);
    check(!rejected && rejected.error().code == EngineErrorCode::unsupported_layout &&
          cpu.read(*base, values) && values == std::array{1.f, 2.f, 3.f, 4.f},
          "reject a strided destination before writing");
    check(cpu.add_scaled_inplace(*last, *first, -2.f) && cpu.read(*base, values)
          && values == std::array{1.f, 0.f, -1.f, -2.f}, "scale the original values of a shifted alias");
    check(cpu.add_scaled_inplace(*base, *reversed, 2.f) && cpu.read(*base, values)
          && values == std::array{-3.f, -2.f, -1.f, 0.f}, "scale a reversed alias in logical order");
    check(cpu.add_scaled_inplace(*base, *base, -1.f) && cpu.read(*base, values)
          && values == std::array<float, 4>{}, "subtract a tensor from itself");
}

void test_scaled_inplace_precision(const neuralforge::CpuEngine& cpu) {
    using neuralforge::Shape;
    using neuralforge::f16;

    auto half = cpu.from_host<f16>(Shape{}, std::array<f16, 1>{1});
    auto direction = cpu.from_host<f16>(Shape{}, std::array<f16, 1>{3});
    std::array<f16, 1> result{};
    // 1 - 3 * (5461 / 16384) = 2^-14. Rounding the product to f16 first would give zero.
    check(half && direction && cpu.add_scaled_inplace(*half, *direction, -5461.f / 16384.f)
          && cpu.read(*half, result) && result[0] == f16(0x1p-14f), "round to f16 only after addition");

    auto value = cpu.from_host<double>(Shape{}, std::array{1.0});
    std::array<double, 1> precise{};
    check(value && cpu.add_scaled_inplace(*value, *value, -1.0 + 0x1p-35)
          && cpu.read(*value, precise) && precise[0] == 0x1p-35, "preserve double scale precision");
}

void test_tensor_copies(const neuralforge::CpuEngine& source, const neuralforge::CpuEngine& target) {
    const auto shape = neuralforge::Shape::create({2, 3});
    check(shape.has_value(), "create copy input shape");
    auto input = source.from_host<int>(*shape, std::array{1, 2, 3, 4, 5, 6});
    check(input.has_value(), "create copy input");
    auto view = source.transpose_view(*input);
    check(view.has_value(), "create strided copy input");
    auto local = source.clone(*view);
    auto remote = target.copy_from(source, *view);
    check(local && remote && local->layout().shape() == view->layout().shape()
          && remote->layout().shape() == view->layout().shape()
          && local->layout().is_contiguous() && remote->layout().is_contiguous(),
          "copies pack a transposed view into contiguous tensors of the same shape");

    const std::array update{7, 8, 9, 10, 11, 12};
    const std::array snapshot{1, 4, 2, 5, 3, 6};
    std::array<int, 6> values{};
    check(source.write(*input, update).has_value(), "overwrite original storage");
    check(source.read(*local, values) && values == snapshot, "clone preserves the source snapshot");
    check(source.write(*local, update).has_value(), "overwrite clone storage");
    check(target.read(*remote, values) && values == snapshot, "cross-context copy retains an independent snapshot");
    auto rejected = source.read(*remote, values);
    check(!rejected && rejected.error().code == neuralforge::EngineErrorCode::device_mismatch,
          "only the target context can read its copy");
}

} // namespace

int main() {
    using neuralforge::CpuEngine;
    using neuralforge::EngineErrorCode;
    using neuralforge::LayoutError;
    using neuralforge::Shape;

    auto cpu = CpuEngine::create();
    auto shape = Shape::create({2, 3});
    check(cpu && cpu->valid() && shape, "create engine and shape");
    const auto tensor = cpu->zeros<float>(*shape);
    check(tensor && tensor->valid() && tensor->layout().shape() == *shape, "create 2x3 tensor");

    std::array<float, 6> values{1, 2, 3, 4, 5, 6};
    const auto original = values;
    auto other = CpuEngine::create();
    check(other.has_value(), "create a second context");
    auto rejected = other->read(*tensor, values);
    check(!rejected && rejected.error().code == EngineErrorCode::device_mismatch && values == original,
          "foreign context cannot read or modify the destination");

    const CpuEngine shared = *cpu;
    auto moved = std::move(*cpu);
    check(moved.valid() && !cpu->valid(), "move transfers the context");
    auto invalid_read = cpu->read(*tensor, values);
    check(!invalid_read && invalid_read.error().code == EngineErrorCode::invalid_engine && values == original,
          "a moved-from engine cannot read a tensor or modify the destination");
    check(shared.read(*tensor, values).has_value(), "read const tensor through shared context");
    check(values == std::array<float, 6>{}, "read overwrites all six values with zero");

    test_host_transfers(shared, *other);
    test_scalar_and_empty_transfers(shared);
    test_generate(shared);
    test_views(shared, *other);
    test_degenerate_transpose(shared);
    test_slice_view(shared);
    test_broadcast_view(shared);
    test_matmul(shared);
    test_empty_matmul(shared);
    test_add_column_bias(shared);
    test_sum_columns(shared, *other);
    test_matrix_differences(shared);
    test_where_positive<float>(shared);
    test_where_positive<double>(shared);
    test_where_positive<neuralforge::f16>(shared);
    test_matrix_pair_inputs(shared, *other);
    test_inplace_views(shared);
    test_scaled_inplace_views(shared);
    test_scaled_inplace_precision(shared);
    test_tensor_copies(shared, *other);
    auto invalid_import = cpu->from_host<float>(*shape, {});
    check(!invalid_import && invalid_import.error().code == EngineErrorCode::invalid_engine,
          "import rejects a moved-from engine before checking the element count");

    // A byte per element lets this shape exceed the layout address range without byte overflow.
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    auto too_large = Shape::create({limit + 2});
    check(too_large.has_value(), "shape is representable as an element count");
    auto overflow = moved.zeros<unsigned char>(*too_large);
    check(!overflow && overflow.error().code == EngineErrorCode::layout_error &&
          overflow.error().layout == LayoutError::address_overflow, "preserve layout error detail");
}
