#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <span>

#include <neuralforge/core/precision.h>

namespace neuralforge::detail {

inline constexpr std::size_t matmul_tile_depth = 64;

template<typename T>
inline constexpr std::size_t matmul_tile_cols = sizeof(T) <= 4 ? 16 : 8;

// 单列没有相邻输出列可复用。分段读取右向量，各行用连续的小块计算点积。
template<std::floating_point T, typename Read>
    requires std::same_as<T, accumulator_t<T>>
void tiled_matvec(const Read& left, const Read& right, std::span<T> output, std::size_t inner) {
    T a[matmul_tile_depth], b[matmul_tile_depth];
    for (std::size_t start = 0; start < inner; start += matmul_tile_depth) {
        const auto depth = std::min(inner - start, matmul_tile_depth);
        for (std::size_t k = 0; k < depth; ++k) {
            b[k] = right(start + k, 0);
        }
        for (std::size_t row = 0; row < output.size(); ++row) {
            for (std::size_t k = 0; k < depth; ++k) {
                a[k] = left(row, start + k);
            }
            T sum = start == 0 ? T{} : output[row];
            for (std::size_t k = 0; k < depth; ++k) {
                sum += a[k] * b[k];
            }
            output[row] = sum;
        }
    }
}

// 输出和累加器同精度，跨深度块保留部分和。只并行计算独立的列，保持每个点积的 k 顺序。
template<std::floating_point T, typename Read>
    requires std::same_as<T, accumulator_t<T>>
void tiled_matmul_columns(
    const Read& left, const Read& right, std::span<T> output,
    std::size_t rows, std::size_t inner, std::size_t cols, std::size_t begin, std::size_t end) {
    // [begin, end) 独占输出列，起点按列块对齐，只有最后一段可以包含尾列。
    constexpr std::size_t tile_rows = 4;
    constexpr std::size_t tile_cols = matmul_tile_cols<T>;
    const auto full_rows = rows - rows % tile_rows;
    const auto full_cols = full_rows == 0 ? begin : end - end % tile_cols;

    // 右侧可能是转置或切片视图。把一小块按行连续存放，供左侧各行复用。
    T packed[matmul_tile_depth][tile_cols];
    for (std::size_t col = begin; col < full_cols; col += tile_cols) {
        for (std::size_t start = 0; start < inner; start += matmul_tile_depth) {
            const auto depth = std::min(inner - start, matmul_tile_depth);
            for (std::size_t k = 0; k < depth; ++k) {
                for (std::size_t c = 0; c < tile_cols; ++c) {
                    packed[k][c] = right(start + k, col + c);
                }
            }
            for (std::size_t row = 0; row < full_rows; row += tile_rows) {
                T sums[tile_rows][tile_cols]{};
                if (start != 0) {
                    for (std::size_t r = 0; r < tile_rows; ++r) {
                        std::copy_n(output.data() + (row + r) * cols + col, tile_cols, sums[r]);
                    }
                }
                for (std::size_t k = 0; k < depth; ++k) {
                    for (std::size_t r = 0; r < tile_rows; ++r) {
                        const T a = left(row + r, start + k);
                        for (std::size_t c = 0; c < tile_cols; ++c) {
                            sums[r][c] += a * packed[k][c];
                        }
                    }
                }
                for (std::size_t r = 0; r < tile_rows; ++r) {
                    std::copy_n(sums[r], tile_cols, output.data() + (row + r) * cols + col);
                }
            }
        }
    }

    // 每行只补本段剩余的列。底部不满一块的行从本段起点开始。
    for (std::size_t row = 0; row < rows; ++row) {
        const auto first = row < full_rows ? full_cols : begin;
        if (first == end) {
            continue;
        }
        auto* result = output.data() + row * cols;
        std::fill(result + first, result + end, T{});
        for (std::size_t k = 0; k < inner; ++k) {
            const T a = left(row, k);
            for (std::size_t col = first; col < end; ++col) {
                result[col] += a * right(k, col);
            }
        }
    }
}

// f16 先转换为 float，完整点积只在写回时舍入一次。
template<typename T, typename Left, typename Right>
void scalar_matmul(
    const Left& left, const Right& right, std::span<T> output,
    std::size_t rows, std::size_t inner, std::size_t cols) {
    using Acc = accumulator_t<T>;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            Acc sum{};
            for (std::size_t k = 0; k < inner; ++k) {
                const auto a = static_cast<Acc>(left(row, k));
                const auto b = static_cast<Acc>(right(k, col));
                sum += a * b;
            }
            output[row * cols + col] = static_cast<T>(sum);
        }
    }
}

} // namespace neuralforge::detail
