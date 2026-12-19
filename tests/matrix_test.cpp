#include <neuralforge/core/matrix.h>

#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <utility>

namespace {

template<typename M>
concept CanBorrowSpan = requires { std::declval<M>().span(); };

template<typename M>
concept CanBorrowRow = requires { std::declval<M>().row(0); };

template<typename M>
concept CanBorrowElement = requires { std::declval<M>()(0, 0); };

template<typename M>
concept CanTryAt = requires { std::declval<M>().try_at(0, 0); };

void check(bool condition, const char* message)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T>
void test_matrix()
{
    using Matrix = neuralforge::Matrix<T>;
    static_assert(std::is_nothrow_default_constructible_v<Matrix>);
    static_assert(std::is_nothrow_move_constructible_v<Matrix>);
    static_assert(std::is_nothrow_move_assignable_v<Matrix>);
    static_assert(std::is_same_v<decltype(std::declval<Matrix&>()(0, 0)), T&>);
    static_assert(std::is_same_v<decltype(std::declval<const Matrix&>()(0, 0)), const T&>);
    static_assert(CanBorrowSpan<Matrix&> && CanBorrowSpan<const Matrix&>);
    static_assert(CanBorrowRow<Matrix&> && CanBorrowRow<const Matrix&>);
    static_assert(CanTryAt<Matrix&> && CanTryAt<const Matrix&>);
    static_assert(!CanBorrowSpan<Matrix&&> && !CanBorrowSpan<const Matrix&&>);
    static_assert(!CanBorrowRow<Matrix&&> && !CanBorrowRow<const Matrix&&>);
    static_assert(!CanBorrowElement<Matrix&&> && !CanBorrowElement<const Matrix&&>);
    static_assert(!CanTryAt<Matrix&&> && !CanTryAt<const Matrix&&>);

    Matrix empty;
    check(empty.rows() == 0 && empty.cols() == 0 && empty.size() == 0 && empty.empty(),
          "default construction");

    Matrix source(2, 3);
    check(source.rows() == 2 && source.cols() == 3 && source.size() == 6 && !source.empty(),
          "nonempty shape");
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            check(source(r, c) == T{}, "zero initialization");
            source(r, c) = static_cast<T>(r * 3 + c + 1);
        }
    }
    const Matrix& readable = source;
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            check(readable(r, c) == static_cast<T>(r * 3 + c + 1), "element indexing");
    check(&source(1, 0) == &source(0, 0) + 3, "contiguous row-major layout");

    Matrix filled(2, 3, T{7});
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            check(filled(r, c) == T{7}, "value initialization");

    Matrix copied(source);
    check(copied.rows() == 2 && copied.cols() == 3 && copied(1, 2) == T{6}, "copy construction");
    copied(1, 2) = T{9};
    check(source(1, 2) == T{6}, "copy construction owns independent storage");

    Matrix assigned(1, 1, T{8});
    check(&(assigned = source) == &assigned, "copy assignment returns destination");
    check(assigned.rows() == 2 && assigned.cols() == 3 && assigned(1, 2) == T{6}, "copy assignment");
    assigned(0, 0) = T{9};
    check(source(0, 0) == T{1}, "copy assignment owns independent storage");

    auto* alias = &source;
    source = *alias;
    check(source.size() == 6 && source(1, 2) == T{6}, "self copy assignment");
    source = std::move(*alias);
    check(source.size() == 6 && source(1, 2) == T{6}, "self move assignment");

    const T* storage = &source(0, 0);
    Matrix moved(std::move(source));
    check(&moved(0, 0) == storage && moved(1, 2) == T{6}, "move construction transfers storage");
    check(source.rows() == 0 && source.cols() == 0 && source.empty(), "move constructor resets source");
    check(&(assigned = std::move(moved)) == &assigned, "move assignment returns destination");
    check(&assigned(0, 0) == storage && assigned.size() == 6, "move assignment transfers storage");
    check(moved.rows() == 0 && moved.cols() == 0 && moved.empty(), "move assignment resets source");
    source = assigned;
    check(source.size() == 6 && source(1, 2) == T{6}, "moved-from object can be reassigned");

    Matrix zero_rows(0, 5);
    Matrix zero_cols(3, 0);
    check(zero_rows.empty() && zero_rows.rows() == 0 && zero_rows.cols() == 5, "zero-row shape");
    check(zero_cols.empty() && zero_cols.rows() == 3 && zero_cols.cols() == 0, "zero-column shape");
    Matrix empty_copy(zero_rows);
    check(empty_copy.rows() == 0 && empty_copy.cols() == 5, "copy empty shape");
    empty_copy = zero_cols;
    check(empty_copy.rows() == 3 && empty_copy.cols() == 0, "assign different empty shapes");
    Matrix empty_move(std::move(empty_copy));
    check(empty_move.rows() == 3 && empty_move.cols() == 0 && empty_copy.cols() == 0 && empty_copy.rows() == 0,
          "move empty shape");
    assigned = zero_rows;
    check(assigned.empty() && assigned.cols() == 5, "assign empty to nonempty");
}

} // namespace

int main()
{
    test_matrix<float>();
    test_matrix<double>();
    test_matrix<int>();
    std::puts("Matrix checks passed");
}
