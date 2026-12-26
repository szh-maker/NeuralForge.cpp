#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace neuralforge {

enum class MatrixError {
    size_overflow,
    element_count_mismatch,
    shape_mismatch
};

namespace detail {

// 算子在构造输出前报告尺寸错误。空输入的乘积或归约仍可能有非空输出。
template<typename T>
[[nodiscard]] constexpr std::expected<void, MatrixError> check_matrix_output_size(std::size_t rows, std::size_t cols) noexcept {
    constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(T);
    if (cols != 0 && rows > max_elements / cols) {
        return std::unexpected(MatrixError::size_overflow);
    }
    return {};
}

} // namespace detail

// T 需要可默认构造、可复制赋值，且析构不抛异常。
template<typename T>
class Matrix {
public:
    using value_type = T;

    Matrix() noexcept = default;
    Matrix(std::size_t rows, std::size_t cols);
    Matrix(std::size_t rows, std::size_t cols, T value);
    Matrix(const Matrix& other);
    Matrix& operator=(const Matrix& other);
    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix&& other) noexcept;

    [[nodiscard]] std::size_t rows() const noexcept;
    [[nodiscard]] std::size_t cols() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept;

    // 要求 row < rows() 且 col < cols()，调试构建检查边界。
    [[nodiscard]] T& operator()(std::size_t row, std::size_t col) & noexcept;
    [[nodiscard]] const T& operator()(std::size_t row, std::size_t col) const & noexcept;
    const T& operator()(std::size_t, std::size_t) const && = delete;

    [[nodiscard]] std::span<T> span() & noexcept;
    [[nodiscard]] std::span<const T> span() const & noexcept;
    std::span<const T> span() const && = delete;

    void fill(const T& value);
    void swap(Matrix& other) noexcept;

    [[nodiscard]] std::expected<void, MatrixError> reshape(std::size_t rows, std::size_t cols) noexcept;

    [[nodiscard]] std::optional<std::reference_wrapper<T>> try_at(std::size_t row, std::size_t col) & noexcept;
    [[nodiscard]] std::optional<std::reference_wrapper<const T>> try_at(std::size_t row, std::size_t col) const & noexcept;
    std::optional<std::reference_wrapper<const T>> try_at(std::size_t, std::size_t) const && = delete;

    [[nodiscard]] std::span<T> row(std::size_t index) & noexcept;
    [[nodiscard]] std::span<const T> row(std::size_t index) const & noexcept;
    std::span<const T> row(std::size_t) const && = delete;

private:
    std::unique_ptr<T[]> data_ = nullptr;
    std::size_t rows_{0};
    std::size_t cols_{0};
};

template<typename T>
Matrix<T>::Matrix(std::size_t rows, std::size_t cols) : Matrix(rows, cols, T{}) {}

template<typename T>
Matrix<T>::Matrix(std::size_t rows, std::size_t cols, T value) : rows_(rows), cols_(cols) {
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    // 在乘法之前检查，防止元素数量回绕
    if (cols != 0 && rows > max_size / cols) {
        throw std::length_error("Matrix element count overflow");
    }

    const auto count = rows * cols;

    if (count > max_size / sizeof(T)) {
        throw std::length_error("Matrix storage size overflow");
    }

    // 空矩阵保留形状，不分配内存
    if (count == 0) {
        return;
    }

    data_ = std::make_unique_for_overwrite<T[]>(count);
    std::fill_n(data_.get(), count, value);
}

template<typename T>
Matrix<T>::Matrix(const Matrix& other) : Matrix(other.rows_, other.cols_) {
    const auto count = rows_ * cols_;
    if (count != 0) {
        std::copy_n(other.data_.get(), count, data_.get());
    }
}

template<typename T>
Matrix<T>& Matrix<T>::operator=(const Matrix& other) {
    if (this == &other) {
        return *this;
    }

    Matrix temp(other);
    *this = std::move(temp);

    return *this;
}

template<typename T>
Matrix<T>::Matrix(Matrix&& other) noexcept
    : data_(std::move(other.data_)),
      rows_(std::exchange(other.rows_, 0)),
      cols_(std::exchange(other.cols_, 0)) {}

template<typename T>
Matrix<T>& Matrix<T>::operator=(Matrix<T>&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    data_ = std::move(other.data_);
    rows_ = std::exchange(other.rows_, 0);
    cols_ = std::exchange(other.cols_, 0);
    return *this;
}

template<typename T>
[[nodiscard]] std::size_t Matrix<T>::rows() const noexcept {
    return rows_;
}

template<typename T>
[[nodiscard]] std::size_t Matrix<T>::cols() const noexcept {
    return cols_;
}

template<typename T>
[[nodiscard]] std::size_t Matrix<T>::size() const noexcept {
    return rows_ * cols_;
}

template<typename T>
[[nodiscard]] bool Matrix<T>::empty() const noexcept {
    return rows_ == 0 || cols_ == 0;
}

template<typename T>
T& Matrix<T>::operator()(std::size_t row, std::size_t col) & noexcept {
    assert(row < rows_ && col < cols_);
    return data_[row * cols_ + col];
}

template<typename T>
const T& Matrix<T>::operator()(std::size_t row, std::size_t col) const & noexcept {
    assert(row < rows_ && col < cols_);
    return data_[row * cols_ + col];
}

template<typename T>
std::span<T> Matrix<T>::span() & noexcept {
    return {data_.get(), size()};
}

template<typename T>
std::span<const T> Matrix<T>::span() const & noexcept {
    return {data_.get(), size()};
}

template<typename T>
void Matrix<T>::fill(const T& value) {
    if (empty()) {
        return;
    }
    std::fill_n(data_.get(), size(), value);
}

template<typename T>
void Matrix<T>::swap(Matrix<T>& other) noexcept {
    data_.swap(other.data_);
    std::swap(rows_, other.rows_);
    std::swap(cols_, other.cols_);
}

template<typename T>
[[nodiscard]] std::expected<void, MatrixError> Matrix<T>::reshape(std::size_t rows, std::size_t cols) noexcept {
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    if (cols != 0 && rows > max_size / cols) {
        return std::unexpected(MatrixError::size_overflow);
    }
    if (rows * cols != size()) {
        return std::unexpected(MatrixError::element_count_mismatch);
    }

    rows_ = rows;
    cols_ = cols;

    return {};
}

template<typename T>
std::optional<std::reference_wrapper<T>> Matrix<T>::try_at(std::size_t row, std::size_t col) & noexcept {
    if (row >= rows_ || col >= cols_) {
        return std::nullopt;
    }
    return std::ref(data_[row * cols_ + col]);
}

template<typename T>
std::optional<std::reference_wrapper<const T>> Matrix<T>::try_at(std::size_t row, std::size_t col) const & noexcept {
    if (row >= rows_ || col >= cols_) {
        return std::nullopt;
    }
    return std::cref(data_[row * cols_ + col]);
}

template<typename T>
std::span<T> Matrix<T>::row(std::size_t index) & noexcept {
    assert(index < rows_);
    return span().subspan(index * cols_, cols_);
}

template<typename T>
std::span<const T> Matrix<T>::row(std::size_t index) const & noexcept {
    assert(index < rows_);
    return span().subspan(index * cols_, cols_);
}

} // namespace neuralforge
