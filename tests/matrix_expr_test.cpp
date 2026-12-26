#include <neuralforge/ops/matrix_expr.h>

#include <concepts>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <utility>

namespace {

using neuralforge::Matrix;
using neuralforge::MatrixError;

// Both operands are expression nodes. Operators and evaluation rely on ADL.
static_assert(requires(const Matrix<int>& a, const Matrix<int>& b) {
    { eval((a + b) * (a - b) + (a * b)) } -> std::same_as<std::expected<Matrix<int>, MatrixError>>;
});

void check(bool condition, const char* message)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T>
void check_filled(const Matrix<T>& matrix, T value, const char* message)
{
    for (const auto& element : matrix.span()) {
        check(element == value, message);
    }
}

template<typename T>
void test_binary_operations(std::size_t rows, std::size_t cols)
{
    Matrix<T> a(rows, cols);
    Matrix<T> b(rows, cols);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a.span()[i] = static_cast<T>(i + 1);
        b.span()[i] = static_cast<T>(2 * i + 1);
    }
    const T* a_storage = a.span().data();
    const T* b_storage = b.span().data();

    auto sum_expression = a + b;
    auto difference_expression = a - b;
    auto product_expression = a * b;

    check(a.rows() == rows && a.cols() == cols && a.span().data() == a_storage,
          "building expressions preserves left operand storage and shape");
    check(b.rows() == rows && b.cols() == cols && b.span().data() == b_storage,
          "building expressions preserves right operand storage and shape");

    auto sum = eval(sum_expression);
    auto difference = eval(difference_expression);
    auto product = eval(product_expression);
    check(sum.has_value() && difference.has_value() && product.has_value(),
          "all binary expressions can be evaluated");
    check(sum->rows() == rows && sum->cols() == cols, "sum preserves rectangular shape");
    check(difference->rows() == rows && difference->cols() == cols,
          "difference preserves rectangular shape");
    check(product->rows() == rows && product->cols() == cols,
          "elementwise product preserves rectangular shape");

    for (std::size_t i = 0; i < a.size(); ++i) {
        const T lhs = static_cast<T>(i + 1);
        const T rhs = static_cast<T>(2 * i + 1);
        check(a.span()[i] == lhs && b.span()[i] == rhs, "input values remain unchanged");
        check(sum->span()[i] == lhs + rhs, "addition values");
        check(difference->span()[i] == lhs - rhs, "subtraction values");
        check(product->span()[i] == lhs * rhs, "elementwise multiplication values");
    }

    auto nested = eval((a + b) * (b - a));
    check(nested.has_value(), "nested expressions satisfy the expression interface");
    check(nested->rows() == rows && nested->cols() == cols, "nested expression shape");
    for (std::size_t i = 0; i < a.size(); ++i) {
        const T lhs = static_cast<T>(i + 1);
        const T rhs = static_cast<T>(2 * i + 1);
        check(nested->span()[i] == (lhs + rhs) * (rhs - lhs), "nested expression values");
    }
}

// The local node, including its owned temporary Matrix, must survive by value.
template<typename T>
auto compose(const Matrix<T>& a, const Matrix<T>& b)
{
    auto local = a + Matrix<T>(a.rows(), a.cols(), T{4});
    return local + b;
}

template<typename T>
void test_lifetimes()
{
    Matrix<T> a(2, 3, T{1});
    Matrix<T> b(2, 3, T{2});
    auto expression = compose(a, b);

    // Borrowed matrices are read at evaluation time, not snapshotted.
    a.fill(T{3});
    auto result = eval(expression);
    check(result.has_value(), "returned expression retains local nodes and temporary matrices");
    check_filled(*result, T{9}, "delayed evaluation observes updated borrowed inputs");

    auto left_temporary = Matrix<T>(2, 3, T{5}) - a;
    auto left_result = eval(left_temporary);
    check(left_result.has_value(), "left temporary survives its construction statement");
    check_filled(*left_result, T{2}, "left temporary values");

    Matrix<T> movable(2, 3, T{7});
    auto moved_expression = std::move(movable) + b;
    check(movable.empty(), "explicitly moved matrix transfers ownership");
    auto moved_result = eval(moved_expression);
    check(moved_result.has_value(), "explicitly moved matrix can be evaluated");
    check_filled(*moved_result, T{9}, "moved matrix values");
}

template<typename T>
void test_assignment_and_aliases()
{
    Matrix<T> a(2, 3, T{1});
    Matrix<T> b(2, 3, T{2});
    Matrix<T> output(2, 3, T{9});
    auto expression = a + b;

    check(expression.aliases(a) && expression.aliases(b), "expression identifies both input aliases");
    check(!expression.aliases(output), "unrelated output is not an alias");
    auto nested = (a + b) * b;
    check(nested.aliases(a) && nested.aliases(b) && !nested.aliases(output),
          "nested alias detection follows all operands");

    const T* output_storage = output.span().data();
    auto status = assign(output, expression);
    check(status.has_value(), "assignment to existing output succeeds");
    check(output.span().data() == output_storage, "assignment reuses output storage");
    check_filled(output, T{3}, "assigned values");

    const T* a_storage = a.span().data();
    status = assign(a, a + b);
    check(status.has_value() && a.span().data() == a_storage, "in-place addition preserves storage");
    check_filled(a, T{3}, "in-place addition values");
    check_filled(b, T{2}, "in-place assignment preserves the other input");

    status = assign(a, a + a);
    check(status.has_value(), "repeated input is safe for in-place elementwise evaluation");
    check_filled(a, T{6}, "repeated input values");
}

template<typename T>
void test_shape_errors()
{
    Matrix<T> a(2, 3, T{1});
    Matrix<T> b(2, 3, T{2});
    Matrix<T> wrong(3, 2, T{3});
    Matrix<T> output(2, 3, T{9});
    const T* output_storage = output.span().data();

    // The root sees matching 2x3 shapes; only recursive validation catches this.
    auto invalid = a + (b + wrong);
    auto result = eval(invalid);
    check(!result && result.error() == MatrixError::shape_mismatch,
          "nested shape mismatch returns the correct error");
    auto status = assign(output, invalid);
    check(!status && status.error() == MatrixError::shape_mismatch,
          "assignment rejects invalid nested expressions");
    check(output.rows() == 2 && output.cols() == 3 && output.span().data() == output_storage,
          "failed assignment preserves output shape and storage");
    check_filled(output, T{9}, "failed assignment leaves all output values unchanged");

    status = assign(wrong, a + b);
    check(!status && status.error() == MatrixError::shape_mismatch,
          "assignment rejects mismatched destination shape despite equal element counts");
    check(wrong.rows() == 3 && wrong.cols() == 2, "failed assignment does not reshape output");
    check_filled(wrong, T{3}, "wrong-shaped destination remains unchanged");

    auto pending = a + b;
    check(b.reshape(3, 2).has_value(), "reshape setup");
    auto reshaped = eval(pending);
    check(!reshaped && reshaped.error() == MatrixError::shape_mismatch,
          "evaluation revalidates shapes after input reshape");
}

template<typename T>
void test_empty(std::size_t rows, std::size_t cols)
{
    Matrix<T> a(rows, cols);
    Matrix<T> b(rows, cols);
    auto result = eval(a + b);
    check(result.has_value(), "empty expression evaluation succeeds");
    check(result->empty() && result->rows() == rows && result->cols() == cols,
          "empty expression preserves its exact shape");
    check(assign(a, a + b).has_value(), "empty in-place assignment succeeds");
}

template<typename T>
void test_expressions()
{
    test_binary_operations<T>(2, 3);
    test_binary_operations<T>(3, 2);
    test_lifetimes<T>();
    test_assignment_and_aliases<T>();
    test_shape_errors<T>();
    test_empty<T>(0, 0);
    test_empty<T>(0, 3);
    test_empty<T>(3, 0);

    Matrix<T> zero_rows(0, 3);
    Matrix<T> zero_cols(3, 0);
    auto result = eval(zero_rows + zero_cols);
    check(!result && result.error() == MatrixError::shape_mismatch,
          "empty matrices with different shapes cannot be added");
}

} // namespace

int main()
{
    test_expressions<float>();
    test_expressions<double>();
    test_expressions<int>();
    std::puts("Matrix expression checks passed");
}
