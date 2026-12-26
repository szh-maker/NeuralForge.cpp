#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <istream>
#include <utility>
#include <vector>

#include <neuralforge/engine/engine_result.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/io_result.h>

namespace neuralforge {

enum class MnistSplit { train, test };

// 原始 IDX 字节。每个标签对应一张按行连续排列的 28 × 28 图像。
struct MnistIdx {
    static constexpr std::size_t pixels = 28 * 28;
    std::vector<std::uint8_t> images;
    std::vector<std::uint8_t> labels;
};

namespace detail::mnist {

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

// 读取并校验解压后的文件对。文件不可读返回 io_error，格式或两文件样本数错误返回 invalid_format。
[[nodiscard]] inline IOResult<MnistIdx> read_mnist_idx(const std::filesystem::path& directory, MnistSplit split) {
    if (split != MnistSplit::train && split != MnistSplit::test) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return detail::try_io([&]() -> IOResult<MnistIdx> {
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

        auto ids = detail::mnist::read_payload(*labels, *count);
        if (!ids) {
            return std::unexpected(ids.error());
        }
        for (const auto id : *ids) {
            if (id >= 10) {
                return std::unexpected(EngineError{EngineErrorCode::invalid_format});
            }
        }
        auto bytes = detail::mnist::read_payload(*images, *count * MnistIdx::pixels);
        if (!bytes) {
            return std::unexpected(bytes.error());
        }

        return MnistIdx{std::move(*bytes), std::move(*ids)};
    });
}

} // namespace neuralforge
