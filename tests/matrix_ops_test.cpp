#include <neuralforge/ops/matrix_ops.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/matrix.h>

namespace {

using neuralforge::Matrix;
using neuralforge::MatrixError;
using neuralforge::f16;
using namespace neuralforge::ops;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T>
void check_zeros(const Matrix<T>& input) {
    for (const auto& value : input.span()) {
        check(value == T{}, "empty sum is zero");
    }
}

template<typename T>
void test_values() {
    Matrix<T> input(2, 3);
    constexpr T values[] = {1, -2, 3, 4, 5, -6};
    for (std::size_t i = 0; i < input.size(); ++i) {
        input.span()[i] = values[i];
    }
    Matrix<T> bias(2, 1);
    bias(0, 0) = T{10};
    bias(1, 0) = T{-2};
    auto output = add_column_bias(input, bias);
    check(output && output->rows() == 2 && output->cols() == 3, "broadcast shape");
    constexpr T expected[] = {11, 8, 13, 2, 3, -8};
    for (std::size_t i = 0; i < input.size(); ++i) {
        check(output->span()[i] == expected[i], "broadcast values");
        check(input.span()[i] == values[i], "broadcast preserves input");
    }
    check(bias(0, 0) == T{10} && bias(1, 0) == T{-2}, "broadcast preserves bias");
    (*output)(0, 0) = T{};
    check(input(0, 0) == T{1}, "broadcast returns independent storage");

    auto columns = sum_columns(input);
    check(columns && columns->rows() == 2 && columns->cols() == 1, "axis 1 shape");
    check((*columns)(0, 0) == T{2} && (*columns)(1, 0) == T{3}, "axis 1 values");
    auto rows = sum_rows(input);
    check(rows && rows->rows() == 1 && rows->cols() == 3, "axis 0 shape");
    check((*rows)(0, 0) == T{5} && (*rows)(0, 1) == T{3} && (*rows)(0, 2) == T{-3},
          "axis 0 values");
    (*columns)(0, 0) = T{};
    (*rows)(0, 0) = T{};
    check(input(0, 0) == T{1}, "reductions return independent storage");

    // One-column inputs may also be the bias itself, without any writes to it.
    auto doubled = add_column_bias(bias, bias);
    check(doubled && (*doubled)(0, 0) == T{20} && (*doubled)(1, 0) == T{-4},
          "shared input and bias are safe");
    auto singleton = sum_rows(Matrix<T>(1, 1, T{7}));
    auto singleton_columns = sum_columns(Matrix<T>(1, 1, T{7}));
    check(singleton && singleton_columns && (*singleton)(0, 0) == T{7}
          && (*singleton_columns)(0, 0) == T{7}, "singleton reductions");
}

template<typename T>
void test_empty(std::size_t rows, std::size_t cols) {
    Matrix<T> input(rows, cols);
    auto broadcast = add_column_bias(input, Matrix<T>(rows, 1));
    check(broadcast && broadcast->rows() == rows && broadcast->cols() == cols,
          "empty broadcast preserves shape");
    auto columns = sum_columns(input);
    check(columns && columns->rows() == rows && columns->cols() == 1,
          "empty axis 1 result shape");
    check_zeros(*columns);
    auto row_sum = sum_rows(input);
    check(row_sum && row_sum->rows() == 1 && row_sum->cols() == cols,
          "empty axis 0 result shape");
    check_zeros(*row_sum);
}

void test_empty_transpose() {
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    auto transposed = transpose(Matrix<float>(maximum, 0));
    check(transposed.rows() == 0 && transposed.cols() == maximum && transposed.empty(),
          "transpose swaps huge empty dimensions without iterating over empty rows");
    auto restored = transpose(transposed);
    check(restored.rows() == maximum && restored.cols() == 0 && restored.empty(),
          "transposing twice restores the zero-column shape");
}

template<typename T>
void test_errors() {
    Matrix<T> input(2, 3, T{7});
    for (const auto& bias : {Matrix<T>(1, 3), Matrix<T>(2, 3), Matrix<T>(3, 1),
                             Matrix<T>(1, 1), Matrix<T>(2, 0)}) {
        auto result = add_column_bias(input, bias);
        check(!result && result.error() == MatrixError::shape_mismatch,
              "only a matching column vector can be broadcast");
    }
    check(input(0, 0) == T{7}, "invalid broadcast preserves input");
    auto empty_mismatch = add_column_bias(Matrix<T>(2, 0), Matrix<T>(2, 0));
    check(!empty_mismatch && empty_mismatch.error() == MatrixError::shape_mismatch,
          "empty broadcast still validates bias shape");

    constexpr auto too_many = std::numeric_limits<std::size_t>::max() / sizeof(T) + 1;
    auto columns = sum_columns(Matrix<T>(too_many, 0));
    auto rows = sum_rows(Matrix<T>(0, too_many));
    check(!columns && columns.error() == MatrixError::size_overflow,
          "axis 1 output byte overflow is rejected before allocation");
    check(!rows && rows.error() == MatrixError::size_overflow,
          "axis 0 output byte overflow is rejected before allocation");
    // Empty outputs must return immediately even if the other dimension is huge.
    auto empty_columns = sum_columns(Matrix<T>(0, too_many));
    auto empty_rows = sum_rows(Matrix<T>(too_many, 0));
    check(empty_columns && empty_columns->empty() && empty_rows && empty_rows->empty(),
          "huge empty input dimensions do not require iteration");
}

template<typename T>
void test_precision(T large) {
    Matrix<T> input(2, 3);
    for (std::size_t r = 0; r < input.rows(); ++r) {
        input(r, 0) = large;
        input(r, 1) = T{1};
        input(r, 2) = -large;
    }
    auto columns = sum_columns(input);
    auto rows = sum_rows(transpose(input));
    check(columns && rows, "precision reductions succeed");
    check((*columns)(0, 0) == T{1} && (*columns)(1, 0) == T{1}
          && (*rows)(0, 0) == T{1} && (*rows)(0, 1) == T{1},
          "both axes preserve small terms in the accumulator type");
}

// Verify the planned Linear formulas together with a scalar objective L = sum(Y * G).
double objective(const Matrix<double>& w, const Matrix<double>& x, const Matrix<double>& b, const Matrix<double>& g) {
    auto product = matmul(w, x);
    check(product.has_value(), "affine product");
    auto y = add_column_bias(*product, b);
    check(y.has_value(), "affine bias");
    double loss = 0;
    for (std::size_t i = 0; i < y->size(); ++i) {
        loss += y->span()[i] * g.span()[i];
    }
    return loss;
}

void test_affine_gradients() {
    Matrix<double> w(2, 3), x(3, 4), b(2, 1), g(2, 4);
    for (auto* matrix : {&w, &x, &b, &g}) {
        for (std::size_t i = 0; i < matrix->size(); ++i) {
            matrix->span()[i] = (static_cast<double>(i) - 2.5) / 4.0;
        }
    }
    auto dw = matmul(g, transpose(x));
    auto dx = matmul(transpose(w), g);
    auto db = sum_columns(g);
    check(dw && dx && db, "affine backward formulas succeed");
    auto verify = [&](Matrix<double>& parameter, const Matrix<double>& gradient) {
        check(parameter.rows() == gradient.rows() && parameter.cols() == gradient.cols(),
              "affine gradient shape");
        constexpr double step = 1e-5;
        for (std::size_t i = 0; i < parameter.size(); ++i) {
            const double original = parameter.span()[i];
            parameter.span()[i] = original + step;
            const double positive = objective(w, x, b, g);
            parameter.span()[i] = original - step;
            const double negative = objective(w, x, b, g);
            parameter.span()[i] = original;
            const double numeric = (positive - negative) / (2 * step);
            const double analytic = gradient.span()[i];
            check(std::abs(numeric - analytic) <= 1e-8 + 1e-8 * std::abs(analytic),
                  "multi-sample affine gradient matches finite differences");
        }
    };
    verify(w, *dw);
    verify(x, *dx);
    verify(b, *db);
}

template<typename T>
void test_type() {
    test_values<T>();
    test_empty<T>(0, 0);
    test_empty<T>(0, 3);
    test_empty<T>(2, 0);
    test_errors<T>();
}

} // namespace

int main() {
    test_type<float>();
    test_type<double>();
    test_type<int>();
    test_type<f16>();
    test_empty_transpose();
    test_precision<f16>(f16{2048.0f});
    test_precision<double>(16777216.0);
    Matrix<f16> tie(1, 2);
    tie(0, 0) = 1.0f;
    tie(0, 1) = 0x1p-11f;
    auto rounded = sum_columns(tie);
    auto rounded_rows = sum_rows(transpose(tie));
    check(rounded && rounded_rows && (*rounded)(0, 0).bits() == 0x3C00
          && (*rounded_rows)(0, 0).bits() == 0x3C00, "F16 sums round ties to even");
    test_affine_gradients();
    std::puts("Matrix broadcast and reduction checks passed");
}
