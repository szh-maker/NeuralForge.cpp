#pragma once

#include <cstddef>
#include <expected>

#include "neuralforge/core/matrix.h"
#include "neuralforge/core/precision.h"

namespace neuralforge::ops {

// 转置：(M, N) -> (N, M)
template<typename T>
[[nodiscard]] Matrix<T> transpose(const Matrix<T>& input) {
    Matrix<T> result(input.cols(), input.rows());
    if (result.empty()) {
        return result;
    }

    for(std::size_t r = 0; r < input.rows(); ++r) {
        for(std::size_t c = 0; c < input.cols(); ++c) {
            result(c, r) = input(r, c);
        }
    }

    return result;
}

// 逐元素相加：result(i, j) = a(i, j) + b(i, j)
template<typename T>
[[nodiscard]] std::expected<Matrix<T>, MatrixError> add(const Matrix<T>& a, const Matrix<T>& b) {
    if(a.rows() != b.rows() || a.cols() != b.cols()) {
        return std::unexpected(MatrixError::shape_mismatch);
    }
    Matrix<T> result(a.rows(), a.cols());

    const auto lhs = a.span();
    const auto rhs = b.span();
    auto output = result.span();

    for(std::size_t i = 0; i < output.size(); ++i) {
        output[i] = lhs[i] + rhs[i];
    }

    return result;
}

// 逐元素相减：result(i, j) = a(i, j) - b(i, j)
template<typename T>
[[nodiscard]] std::expected<Matrix<T>, MatrixError> subtract(const Matrix<T>& a, const Matrix<T>& b) {
    if(a.rows() != b.rows() || a.cols() != b.cols()) {
        return std::unexpected(MatrixError::shape_mismatch);
    }

    Matrix<T> result(a.rows(), a.cols());
    const auto lhs = a.span();
    const auto rhs = b.span();
    auto output = result.span();

    for(std::size_t i = 0; i < output.size(); ++i) {
        output[i] = lhs[i] - rhs[i];
    }

    return result;
}

// 显式列向量广播：(M, N) + (M, 1) -> (M, N)。
// 返回独立存储；包括 N == 0 时，bias 也必须是 (M, 1)。
template<typename T>
[[nodiscard]] std::expected<Matrix<T>, MatrixError> add_column_bias(
    const Matrix<T>& input, const Matrix<T>& bias) {
    if (bias.rows() != input.rows() || bias.cols() != 1) {
        return std::unexpected(MatrixError::shape_mismatch);
    }

    Matrix<T> result(input.rows(), input.cols());
    if (result.empty()) {
        return result;
    }
    for (std::size_t r = 0; r < input.rows(); ++r) {
        for (std::size_t c = 0; c < input.cols(); ++c) {
            result(r, c) = input(r, c) + bias(r, 0);
        }
    }
    return result;
}

// 沿列轴求和（axis=1，保留维度）：(M, N) -> (M, 1)。
// 空和为零；在 accumulator_t<T> 中累加，最后转换回 T。
template<typename T>
[[nodiscard]] std::expected<Matrix<T>, MatrixError> sum_columns(const Matrix<T>& input) {
    if (auto status = detail::check_matrix_output_size<T>(input.rows(), 1); !status) {
        return std::unexpected(status.error());
    }
    Matrix<T> result(input.rows(), 1);
    if (input.empty()) {
        return result;
    }
    using Acc = accumulator_t<T>;
    for (std::size_t r = 0; r < input.rows(); ++r) {
        Acc sum{};
        for (const auto& value : input.row(r)) {
            sum += static_cast<Acc>(value);
        }
        result(r, 0) = static_cast<T>(sum);
    }
    return result;
}

// 沿行轴求和（axis=0，保留维度）：(M, N) -> (1, N)。
// 返回独立存储；空和、累加精度与 sum_columns 相同。
template<typename T>
[[nodiscard]] std::expected<Matrix<T>, MatrixError> sum_rows(const Matrix<T>& input) {
    if (auto status = detail::check_matrix_output_size<T>(1, input.cols()); !status) {
        return std::unexpected(status.error());
    }
    Matrix<T> result(1, input.cols());
    if (input.empty()) {
        return result;
    }
    using Acc = accumulator_t<T>;
    for (std::size_t c = 0; c < input.cols(); ++c) {
        Acc sum{};
        for (std::size_t r = 0; r < input.rows(); ++r) {
            sum += static_cast<Acc>(input(r, c));
        }
        result(0, c) = static_cast<T>(sum);
    }
    return result;
}

// 矩阵乘法：(M, K) × (K, N) -> (M, N)
template<typename T>
[[nodiscard]] std::expected<Matrix<T>, MatrixError> matmul(const Matrix<T>& a, const Matrix<T>& b) {
    if(a.cols() != b.rows()) {
        return std::unexpected(MatrixError::shape_mismatch);
    }

    using Acc = accumulator_t<T>;

    const auto m = a.rows();
    const auto k = a.cols();
    const auto n = b.cols();

    if (auto status = detail::check_matrix_output_size<T>(m, n); !status) {
        return std::unexpected(status.error());
    }

    // 归约维度为零时，输出保持全零。
    Matrix<T> result(m, n, T{});
    if(result.empty() || k == 0) {
        return result;
    }

    for(std::size_t i = 0; i < m; ++i) {
        auto output_row = result.row(i);
        const auto lhs_row = a.row(i);

        for(std::size_t j = 0; j < n; ++j) {
            Acc sum{};

            for(std::size_t p = 0; p < k; ++p) {
                // 先转换再相乘，避免 F16 中间乘积溢出或提前舍入。
                const Acc lhs = static_cast<Acc>(lhs_row[p]);
                const Acc rhs = static_cast<Acc>(b(p, j));
                sum += lhs * rhs;
            }

            // 完成整个点积后，才转换回元素存储类型。
            output_row[j] = static_cast<T>(sum);
        }
    }

    return result;
}

} // namespace neuralforge::ops
