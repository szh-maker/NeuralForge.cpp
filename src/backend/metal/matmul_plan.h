#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <optional>

#include "matrix_params.h"

namespace neuralforge::detail::metal {

enum class MatmulKernel { naive, shared, tiled, register_tiled, register_tiled_4x4, simdgroup };
enum class MatmulEpilogue { none, bias, bias_relu };

// 线程限制属于具体的计算管线。同一台设备的不同内核可以有不同上限。
struct MatmulCapabilities {
    std::size_t execution_width;
    std::size_t max_threads;
};

struct MatmulPlan {
    MatmulKernel kernel;
    MatmulEpilogue epilogue;
    std::size_t tile_rows;
    std::size_t tile_cols;
    std::size_t threads_x;
    std::size_t threads_y;
    std::size_t groups_x;
    std::size_t groups_y;
    std::size_t groups_z;
};

inline constexpr std::size_t matmul_tile = 16; // 与 matmul.metal 的 matmul_tile 一致。

// 只在形状校验后调用。按 32 × 32 输出块估计并行度，与实际派发的线程组数分开。
[[nodiscard]] constexpr MatmulKernel preferred_matmul_kernel(const MatrixPair& inputs, MatmulEpilogue epilogue, bool shared_input, std::size_t matrices) noexcept {
    if (shared_input) {
        return MatmulKernel::shared;
    }
    const auto rows = static_cast<std::size_t>(inputs.left.rows);
    const auto cols = static_cast<std::size_t>(inputs.right.cols);
    const auto depth = static_cast<std::size_t>(inputs.left.cols);
    if (rows < matmul_tile || cols < matmul_tile || depth < matmul_tile) {
        return MatmulKernel::naive;
    }

    // 偏移不影响稠密布局。只识别行主序矩阵和它的直接转置，排除填充、切片间隔和广播。
    const auto contiguous = [](const MatrixLayout& layout) {
        return layout.col_stride == 1 && layout.row_stride == layout.cols;
    };
    const auto transposed = [](const MatrixLayout& layout) {
        return layout.row_stride == 1 && layout.col_stride == layout.rows;
    };
    const bool left_contiguous = contiguous(inputs.left);
    const bool right_contiguous = contiguous(inputs.right);
    // 同一次派发的所有批次和头都可并行。参数校验已限制 matrices × rows × cols。
    const auto groups = ((rows - 1) / 32 + 1) * ((cols - 1) / 32 + 1) * matrices;
    constexpr std::size_t simdgroup_threshold = 32;
    if (!left_contiguous || !right_contiguous) {
        // Linear 的梯度和注意力的 Q × Kᵀ 都只转置一侧。
        const bool single_transpose = (left_contiguous && transposed(inputs.right))
                                   || (transposed(inputs.left) && right_contiguous);
        return single_transpose && epilogue == MatmulEpilogue::none && groups >= simdgroup_threshold
            ? MatmulKernel::simdgroup : MatmulKernel::tiled;
    }

    // 128 × 784 × 64 对应 8 个输出块。实测仅加偏置时寄存器分块更快，带 ReLU 时 tiled 更快。
    const std::size_t register_threshold = epilogue == MatmulEpilogue::bias ? 8 : 9;
    if (groups < register_threshold) {
        return MatmulKernel::tiled;
    }
    return groups < simdgroup_threshold ? MatmulKernel::register_tiled : MatmulKernel::simdgroup;
}

// EngineBase 已处理空矩阵和融合操作的别名，这些情况没有可派发的计划。
// 自动选择只在编码前回退。显式指定内核时只查询对应管线，避免基准误报。
template<typename Query>
    requires requires(Query& query, MatmulKernel kernel, MatmulEpilogue epilogue) {
        { query(kernel, epilogue) } -> std::same_as<std::optional<MatmulCapabilities>>;
    }
[[nodiscard]] constexpr std::optional<MatmulPlan> select_matmul_plan(
    const MatrixPair& inputs, Query&& query, MatmulEpilogue epilogue, bool shared_input,
    std::optional<MatmulKernel> requested = std::nullopt, std::size_t matrices = 1
) {
    if (matrices == 0 || inputs.left.rows <= 0 || inputs.right.cols <= 0 || inputs.left.cols <= 0 || inputs.left.cols != inputs.right.rows
        || (shared_input && epilogue != MatmulEpilogue::none)) {
        return std::nullopt;
    }
    const auto rows = static_cast<std::size_t>(inputs.left.rows);
    const auto cols = static_cast<std::size_t>(inputs.right.cols);
    // 组数由每组覆盖的输出尺寸决定，线程数仅描述执行几何。
    const auto plan = [&](
        MatmulKernel kernel, std::size_t tile_rows, std::size_t tile_cols, std::size_t threads_x, std::size_t threads_y
    ) {
        return MatmulPlan{kernel, epilogue, tile_rows, tile_cols, threads_x, threads_y,
                          (cols - 1) / tile_cols + 1, (rows - 1) / tile_rows + 1, matrices};
    };

    auto kernel = requested ? *requested : preferred_matmul_kernel(inputs, epilogue, shared_input, matrices);
    if (shared_input != (kernel == MatmulKernel::shared)) {
        return std::nullopt;
    }

    if (kernel == MatmulKernel::simdgroup) {
        const auto caps = query(kernel, epilogue);
        if (caps && caps->execution_width == 32 && caps->max_threads >= 128) {
            return plan(kernel, 32, 32, 128, 1);
        }
        if (requested) {
            return std::nullopt;
        }
        // 输出较窄时优先保留更多并行线程组。
        kernel = rows >= 256 && cols >= 256 ? MatmulKernel::register_tiled_4x4 : MatmulKernel::register_tiled;
    }

    constexpr auto tile = matmul_tile;
    while (kernel == MatmulKernel::register_tiled_4x4 || kernel == MatmulKernel::register_tiled) {
        const auto caps = query(kernel, epilogue);
        if (caps && caps->max_threads >= tile * tile) {
            const auto span = kernel == MatmulKernel::register_tiled ? 2 * tile : 4 * tile;
            return plan(kernel, span, span, tile, tile);
        }
        if (requested) {
            return std::nullopt;
        }
        kernel = kernel == MatmulKernel::register_tiled_4x4 ? MatmulKernel::register_tiled : MatmulKernel::tiled;
    }

    if (kernel == MatmulKernel::tiled) {
        const auto caps = query(kernel, epilogue);
        if (!caps) {
            return std::nullopt;
        }
        if (caps->max_threads >= tile * tile) {
            return plan(kernel, tile, tile, tile, tile);
        }
        if (requested) {
            return std::nullopt;
        }
        kernel = MatmulKernel::naive;
    }

    const auto caps = query(kernel, epilogue);
    if (!caps || caps->execution_width == 0 || caps->max_threads < caps->execution_width) {
        return std::nullopt;
    }
    const auto width = caps->execution_width;
    const auto height = std::min(rows, caps->max_threads / width);
    return plan(kernel, height, width, width, height);
}

} // namespace neuralforge::detail::metal
