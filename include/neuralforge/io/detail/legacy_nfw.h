#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <ios>
#include <istream>
#include <span>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/weight_io.h>

namespace neuralforge::detail::legacy_nfw {

// 兼容历史 NFW v1 文件。新文件统一使用 Safetensors。
inline constexpr std::uint32_t magic = 0x0057464e;  // 小端字节 N F W 0
inline constexpr std::uint16_t version = 1;
inline constexpr std::uint32_t checksum_seed = 2166136261u;

template<WeightFileValue T>
inline constexpr std::uint16_t type_id = std::same_as<T, f16> ? 1 : std::same_as<T, float> ? 2 : 3;

// FNV-1a 覆盖文件头、形状和全部数据，用于检测意外损坏。
inline void update_checksum(std::uint32_t& checksum, std::span<const std::byte> bytes) noexcept {
    for (const auto byte : bytes) {
        checksum = (checksum ^ std::to_integer<std::uint8_t>(byte)) * 16777619u;
    }
}

template<typename T>
[[nodiscard]] bool read_block(std::istream& in, std::span<T> block, std::uint32_t& checksum) {
    if (!std::in_range<std::streamsize>(block.size_bytes()) ||
        !in.read(reinterpret_cast<char*>(block.data()), static_cast<std::streamsize>(block.size_bytes()))) {
        return false;
    }
    update_checksum(checksum, std::as_bytes(block));
    weights::convert_endian(block);
    return true;
}

template<WeightFileValue T>
[[nodiscard]] EngineResult<std::vector<T>> decode(std::istream& in, std::span<const Tensor<T>> tensors) {
    auto checksum = checksum_seed;
    auto read = [&](auto& value) { return read_block(in, std::span{&value, 1}, checksum); };
    auto malformed = [&] {
        return std::unexpected(EngineError{in.bad() ? EngineErrorCode::io_error : EngineErrorCode::invalid_format});
    };
    std::uint32_t signature{};
    std::uint16_t revision{}, type{};
    std::uint64_t count{};
    if (!read(signature) || signature != magic || !read(revision) || !read(type) || !read(count)) {
        return malformed();
    }
    if (revision != version) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_version});
    }
    if (type != type_id<T>) {
        return std::unexpected(EngineError{EngineErrorCode::type_mismatch});
    }
    if (count != tensors.size()) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }

    // 只按已构建模型的形状分配，文件中的尺寸不能控制内存分配或索引。
    std::vector<T> values;
    std::size_t total = 0;
    for (const auto& tensor : tensors) {
        const auto n = tensor.layout().shape().numel();
        if (n > values.max_size() - total) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        total += n;
    }
    values.resize(total);
    auto remaining = std::span{values};
    for (const auto& tensor : tensors) {
        std::uint64_t rows{}, cols{};
        if (!read(rows) || !read(cols)) {
            return malformed();
        }
        const auto& shape = tensor.layout().shape();
        const auto dims = shape.dimensions();
        if (rows != dims[0] || cols != dims[1]) {
            return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
        }
        if (!read_block(in, remaining.first(shape.numel()), checksum)) {
            return malformed();
        }
        remaining = remaining.subspan(shape.numel());
    }
    const auto expected = checksum;
    std::uint32_t stored{};
    if (!read(stored) || stored != expected || in.peek() != std::istream::traits_type::eof() || !in.eof() || in.bad()) {
        return malformed();
    }
    return values;
}

} // namespace neuralforge::detail::legacy_nfw
