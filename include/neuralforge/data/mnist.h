#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <ios>
#include <istream>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/io_result.h>

namespace neuralforge {

enum class MnistSplit { train, test };

namespace detail::mnist {

inline constexpr std::size_t pixels = 28 * 28;

// IDX 头字段为大端无符号 32 位整数，逐字节解码不依赖主机字节序和对齐。
[[nodiscard]] inline IOResult<std::uint32_t> read_field(std::istream& in) {
    std::array<std::uint8_t, 4> bytes{};
    if (!in.read(reinterpret_cast<char*>(bytes.data()), 4)) {
        return std::unexpected(EngineError{in.bad() ? EngineErrorCode::io_error : EngineErrorCode::invalid_format});
    }
    std::uint32_t value{};
    for (const auto byte : bytes) {
        value = (value << 8) | byte;
    }
    return value;
}

// 用原始数据集的样本数上限约束分配，并在读取图像前检查两个文件的样本数。
[[nodiscard]] inline IOResult<std::size_t> read_headers(std::istream& images, std::istream& labels, std::size_t limit) {
    const auto magic = read_field(labels);
    if (!magic) {
        return std::unexpected(magic.error());
    }
    const auto count = read_field(labels);
    if (!count) {
        return std::unexpected(count.error());
    }
    if (*magic != 0x00000801 || *count == 0 || *count > limit) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_format});
    }
    for (const auto expected : std::array<std::uint32_t, 4>{0x00000803, *count, 28, 28}) {
        const auto field = read_field(images);
        if (!field) {
            return std::unexpected(field.error());
        }
        if (*field != expected) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_format});
        }
    }
    return *count;
}

[[nodiscard]] inline IOResult<std::vector<std::uint8_t>> read_payload(std::istream& in, std::size_t size) {
    // 仅接收普通文件。分配前先检查剩余长度，避免截断的图像文件触发整批分配。
    const std::streamoff start = in.tellg();
    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    if (start < 0 || end < 0 || !in.seekg(start, std::ios::beg)) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    }
    if (!std::cmp_equal(end - start, size)) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_format});
    }
    std::vector<std::uint8_t> data(size);
    if (!in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size)) ||
        in.peek() != std::istream::traits_type::eof() || in.bad()) {
        return std::unexpected(EngineError{in.bad() ? EngineErrorCode::io_error : EngineErrorCode::invalid_format});
    }
    return data;
}

} // namespace detail::mnist

// 从目录读取一对解压后的 IDX 文件，允许非空子集。图像按行展开，像素归一化到 [0, 1]。
// 返回的输入 [784, N] 为转置视图，标签 [1, N] 为整数类别，两者均持有独立于文件的存储。
// 文件无法访问返回 io_error，头部、长度、配对或标签不合法返回 invalid_format。
template<TrainingValue T = float, typename Engine>
[[nodiscard]] IOResult<TensorDataset<T, int>> load_mnist(const Engine& engine, const std::filesystem::path& directory, MnistSplit split) {
    if (!engine.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if (split != MnistSplit::train && split != MnistSplit::test) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return detail::try_io([&]() -> IOResult<TensorDataset<T, int>> {
        const bool train = split == MnistSplit::train;
        auto images = detail::open_input(directory / (train ? "train-images-idx3-ubyte" : "t10k-images-idx3-ubyte"));
        if (!images) {
            return std::unexpected(images.error());
        }
        auto labels = detail::open_input(directory / (train ? "train-labels-idx1-ubyte" : "t10k-labels-idx1-ubyte"));
        if (!labels) {
            return std::unexpected(labels.error());
        }

        const auto count = detail::mnist::read_headers(*images, *labels, train ? 60000 : 10000);
        if (!count) {
            return std::unexpected(count.error());
        }

        const auto ids = detail::mnist::read_payload(*labels, *count);
        if (!ids) {
            return std::unexpected(ids.error());
        }
        for (const auto id : *ids) {
            if (id >= 10) {
                return std::unexpected(EngineError{EngineErrorCode::invalid_format});
            }
        }
        const auto image_shape = Shape::create({*count, detail::mnist::pixels});
        const auto label_shape = Shape::create({1, *count});
        if (!image_shape || !label_shape) {
            const auto error = !image_shape ? image_shape.error() : label_shape.error();
            return std::unexpected(EngineError{error == ShapeError::allocation_failure
                ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow});
        }
        const auto bytes = detail::mnist::read_payload(*images, image_shape->numel());
        if (!bytes) {
            return std::unexpected(bytes.error());
        }

        // IDX 中每张图连续存放。直接生成 [N, 784]，再交换布局，避免复制整份浮点数据。
        using Acc = accumulator_t<T>;
        const auto rows = engine.template generate<T>(*image_shape, [p = bytes->data()]() mutable {
            return static_cast<T>(static_cast<Acc>(*p++) / Acc{255});
        });
        if (!rows) {
            return std::unexpected(rows.error());
        }
        const auto x = engine.transpose_view(*rows);
        if (!x) {
            return std::unexpected(x.error());
        }
        const auto y = engine.template generate<int>(*label_shape, [p = ids->data()]() mutable { return *p++; });
        if (!y) {
            return std::unexpected(y.error());
        }
        return TensorDataset<T, int>::create(engine, *x, *y);
    });
}

} // namespace neuralforge
