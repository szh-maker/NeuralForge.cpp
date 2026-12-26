#pragma once

#include <concepts>
#include <expected>
#include <filesystem>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/io_result.h>
#include <neuralforge/io/mnist_idx.h>

namespace neuralforge {

// 从目录读取一对解压后的 IDX 文件，允许非空子集。图像按行展开，像素归一化到 [0, 1]。
// 返回的输入 [784, N] 为转置视图，标签 [1, N] 为整数类别，两者均持有独立于文件的存储。
// 文件无法访问返回 io_error，头部、长度、配对或标签不合法返回 invalid_format。
template<TrainingValue T = float, typename Engine>
requires detail::GeneratesTensor<Engine, T> && detail::GeneratesTensor<Engine, int> &&
    requires(const Engine& engine, const Tensor<T>& x, const Tensor<int>& y) {
        { engine.valid() } -> std::same_as<bool>;
        { engine.transpose_view(x) } -> std::same_as<EngineResult<Tensor<T>>>;
        TensorDataset<T, int>::create(engine, x, y);
    }
[[nodiscard]] IOResult<TensorDataset<T, int>> load_mnist(const Engine& engine, const std::filesystem::path& directory, MnistSplit split) {
    if (!engine.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    const auto dataset = read_mnist_idx(directory, split);
    if (!dataset) {
        return std::unexpected(dataset.error());
    }
    const auto count = dataset->labels.size();
    const auto image_shape = Shape::create({count, MnistIdx::pixels});
    const auto label_shape = Shape::create({1, count});
    if (!image_shape || !label_shape) {
        const auto error = !image_shape ? image_shape.error() : label_shape.error();
        return std::unexpected(EngineError{error == ShapeError::allocation_failure
            ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow});
    }
    // IDX 中每张图连续存放。直接生成 [N, 784]，再交换布局，避免复制整份浮点数据。
    using Acc = accumulator_t<T>;
    const auto rows = engine.template generate<T>(*image_shape, [p = dataset->images.data()]() mutable {
        return static_cast<T>(static_cast<Acc>(*p++) / Acc{255});
    });
    if (!rows) {
        return std::unexpected(rows.error());
    }
    const auto x = engine.transpose_view(*rows);
    if (!x) {
        return std::unexpected(x.error());
    }
    const auto y = engine.template generate<int>(*label_shape, [p = dataset->labels.data()]() mutable { return *p++; });
    if (!y) {
        return std::unexpected(y.error());
    }
    return TensorDataset<T, int>::create(engine, *x, *y);
}

} // namespace neuralforge
