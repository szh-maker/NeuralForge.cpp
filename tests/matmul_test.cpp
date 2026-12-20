#include <neuralforge/ops/matrix_ops.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/matrix.h>

namespace {

using neuralforge::Matrix;
using neuralforge::MatrixError;
using neuralforge::f16;
using neuralforge::ops::matmul;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T>
void test_shapes_and_values() {
    Matrix<T> a(2, 3);
    Matrix<T> b(3, 2);
    constexpr T values[] = {1, 2, 3, 4, 5, 6};
    for (std::size_t i = 0; i < a.size(); ++i) {
        a.span()[i] = values[i];
        b.span()[i] = values[i];
    }
    auto result = matmul(a, b);
    check(result.has_value(), "rectangular multiplication succeeds");
    check(result->rows() == 2 && result->cols() == 2, "rectangular output shape");
    constexpr T expected[] = {22, 28, 49, 64};
    for (std::size_t i = 0; i < result->size(); ++i) {
        check(result->span()[i] == expected[i], "rectangular product values");
    }

    auto mismatch = matmul(a, a);
    check(!mismatch && mismatch.error() == MatrixError::shape_mismatch,
          "incompatible inner dimensions return shape_mismatch");

    auto zero_inner = matmul(Matrix<T>(2, 0), Matrix<T>(0, 3));
    check(zero_inner.has_value() && zero_inner->rows() == 2 && zero_inner->cols() == 3,
          "zero inner dimension preserves nonempty output shape");
    for (const auto value : zero_inner->span()) {
        check(value == T{}, "zero inner dimension produces zeros");
    }

    auto zero_rows = matmul(Matrix<T>(0, 3), b);
    check(zero_rows.has_value() && zero_rows->rows() == 0 && zero_rows->cols() == 2,
          "zero-row output preserves shape");
    auto zero_cols = matmul(a, Matrix<T>(3, 0));
    check(zero_cols.has_value() && zero_cols->rows() == 2 && zero_cols->cols() == 0,
          "zero-column output preserves shape");

    // Empty inputs permit exercising output overflow without large allocations.
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    auto count_overflow = matmul(Matrix<T>(maximum, 0), Matrix<T>(0, 2));
    check(!count_overflow && count_overflow.error() == MatrixError::size_overflow,
          "output element count overflow is rejected");
    auto byte_overflow = matmul(Matrix<T>(maximum / sizeof(T) + 1, 0), Matrix<T>(0, 1));
    check(!byte_overflow && byte_overflow.error() == MatrixError::size_overflow,
          "output byte count overflow is rejected");
}

void test_f16_accumulation() {
    Matrix<f16> a(1, 3);
    a(0, 0) = 2048.0f;
    a(0, 1) = 1.0f;
    a(0, 2) = -2048.0f;
    auto sum = matmul(a, Matrix<f16>(3, 1, f16{1.0f}));
    check(sum.has_value() && static_cast<float>((*sum)(0, 0)) == 1.0f,
          "F16 dot product accumulates in F32 without losing the small term");

    Matrix<f16> x(1, 2);
    x(0, 0) = 256.0f;
    x(0, 1) = -256.0f;
    auto cancellation = matmul(x, Matrix<f16>(2, 1, f16{256.0f}));
    check(cancellation.has_value() && static_cast<float>((*cancellation)(0, 0)) == 0.0f,
          "operands are promoted before multiplication to avoid F16 overflow");

    x(0, 0) = 1.0f;
    x(0, 1) = 0x1p-11f;
    auto rounded = matmul(x, Matrix<f16>(2, 1, f16{1.0f}));
    check(rounded.has_value() && (*rounded)(0, 0).bits() == 0x3C00,
          "completed dot product is rounded back to F16 with ties to even");
}

void test_double_precision() {
    Matrix<double> a(1, 3);
    a(0, 0) = 16777216.0;
    a(0, 1) = 1.0;
    a(0, 2) = -16777216.0;
    auto result = matmul(a, Matrix<double>(3, 1, 1.0));
    check(result.has_value() && (*result)(0, 0) == 1.0,
          "double accumulation is not narrowed to float");
}

} // namespace

int main() {
    test_shapes_and_values<float>();
    test_shapes_and_values<double>();
    test_shapes_and_values<int>();
    test_shapes_and_values<f16>();
    test_f16_accumulation();
    test_double_precision();
    std::puts("Matrix multiplication checks passed");
}
