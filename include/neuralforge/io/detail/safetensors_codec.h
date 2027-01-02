#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <ios>
#include <istream>
#include <limits>
#include <ostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/weight_io.h>

namespace neuralforge::detail::safetensors {

using Json = nlohmann::json;
using Code = EngineErrorCode;
inline constexpr std::uint64_t max_header_size = 100'000'000;

template<WeightFileValue T>
inline constexpr const char* dtype = std::same_as<T, f16> ? "F16" : std::same_as<T, float> ? "F32" : "F64";

[[nodiscard]] inline auto failure(Code code = Code::invalid_format) {
    return std::unexpected(EngineError{code});
}

// 模型适配器提供内部矩阵形状。偏置和归一化向量在文件中只保留一个轴。
struct TensorSpec {
    std::string name;
    std::size_t rows;
    std::size_t cols;
    bool vector = false;
};

[[nodiscard]] inline Json file_shape(const TensorSpec& spec) {
    return spec.vector ? Json::array({spec.rows * spec.cols}) : Json::array({spec.rows, spec.cols});
}

// 同一类型的各个张量在宿主端拼成一个数组。先限制总元素数，再对单次文件读写的字节数做检查。
template<WeightFileValue T>
[[nodiscard]] inline EngineResult<std::size_t> element_count(const TensorSpec& spec, std::size_t total) {
    if (spec.rows != 0 && spec.cols > (std::vector<T>{}.max_size() - total) / spec.rows) {
        return failure(Code::size_overflow);
    }
    const auto count = spec.rows * spec.cols;
    if (!std::in_range<std::streamsize>(count * sizeof(T))) {
        return failure(Code::size_overflow);
    }
    return count;
}

template<WeightFileValue T>
[[nodiscard]] EngineResult<std::size_t> append_specs(Json& header, std::span<const TensorSpec> specs, std::uint64_t& offset) {
    std::size_t total = 0;
    for (const auto& spec : specs) {
        if (header.contains(spec.name)) {
            return failure();
        }
        const auto count = element_count<T>(spec, total);
        if (!count || *count > (std::numeric_limits<std::uint64_t>::max() - offset) / sizeof(T)) {
            return failure(Code::size_overflow);
        }
        const auto end = offset + *count * sizeof(T);
        header[spec.name] = {{"dtype", dtype<T>}, {"shape", file_shape(spec)}, {"data_offsets", {offset, end}}};
        offset = end;
        total += *count;
    }
    return total;
}

// 小端主机直接写出宿主数据。大端转换只复制当前张量，不修改借用的状态数组。
template<WeightFileValue T>
[[nodiscard]] bool write_values(std::ostream& out, std::span<const T> values) {
    std::vector<T> converted;
    if constexpr (std::endian::native == std::endian::big) {
        converted.assign(values.begin(), values.end());
        weights::convert_endian(std::span{converted});
        values = converted;
    }
    return out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size_bytes())).good();
}

template<WeightFileValue T>
[[nodiscard]] bool finite_weights(std::span<const T> values) {
    return std::ranges::all_of(values, [](T value) { return std::isfinite(static_cast<accumulator_t<T>>(value)); });
}

template<typename Engine, WeightFileValue T, WeightFileValue A>
[[nodiscard]] EngineResult<void> encode_with_state(
    std::ostream& out, const Engine& engine, std::span<const Tensor<T>> tensors,
    std::span<const TensorSpec> specs, Json metadata, std::span<const A> state, std::span<const TensorSpec> state_specs
) try {
    if (specs.size() != tensors.size()) {
        return failure(Code::element_count_mismatch);
    }
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& spec = specs[i];
        const auto dims = tensors[i].layout().shape().dimensions();
        if (dims.size() != 2 || dims[0] != spec.rows || dims[1] != spec.cols) {
            return failure(Code::shape_mismatch);
        }
    }
    Json header;
    header["__metadata__"] = std::move(metadata);
    std::uint64_t offset = 0;
    if (auto count = append_specs<T>(header, specs, offset); !count) {
        return std::unexpected(count.error());
    }
    const auto state_count = append_specs<A>(header, state_specs, offset);
    if (!state_count) {
        return std::unexpected(state_count.error());
    }
    if (*state_count != state.size()) {
        return failure(Code::element_count_mismatch);
    }
    auto text = header.dump();
    if (text.size() > max_header_size) {
        return failure(Code::size_overflow);
    }
    text.append((8 - text.size() % 8) % 8, ' ');
    std::uint64_t length = text.size();
    weights::convert_endian(std::span{&length, 1});
    if (!out.write(reinterpret_cast<const char*>(&length), sizeof(length)) ||
        !out.write(text.data(), static_cast<std::streamsize>(text.size()))) {
        return failure(Code::io_error);
    }
    std::vector<T> buffer;
    for (const auto& tensor : tensors) {
        buffer.resize(tensor.layout().shape().numel());
        if (auto status = engine.read(tensor, std::span{buffer}); !status) {
            return status;
        }
        // 训练已出现非有限值时保留上一个断点。普通权重交换仍按原始位模式读写。
        if (!state_specs.empty() && !finite_weights<T>(buffer)) {
            return failure(Code::arithmetic_overflow);
        }
        if (!write_values<T>(out, buffer)) {
            return failure(Code::io_error);
        }
    }
    for (const auto& spec : state_specs) {
        const auto count = spec.rows * spec.cols;
        if (!write_values<A>(out, state.first(count))) {
            return failure(Code::io_error);
        }
        state = state.subspan(count);
    }
    return {};
} catch (const Json::exception&) {
    return failure();
}

template<typename Engine, WeightFileValue T>
[[nodiscard]] EngineResult<void> encode(
    std::ostream& out, const Engine& engine, std::span<const Tensor<T>> tensors,
    std::span<const TensorSpec> specs, Json metadata = {{"format", "pt"}}
) {
    return encode_with_state(out, engine, tensors, specs, std::move(metadata), std::span<const T>{}, {});
}

struct Header {
    Json tensors;
    Json metadata;
    std::uint64_t payload;
};

// 合法的对象只有文件头和其直接子对象。解析器会覆盖同名键，逐层核对键数可发现重复键。
[[nodiscard]] inline EngineResult<Header> parse_header(const std::string& text, std::uint64_t payload) {
    if (text.empty() || text.front() != '{' || text.find('\0') != std::string::npos) {
        return failure();
    }
    using Event = Json::parse_event_t;
    std::array<std::size_t, 2> keys{};
    bool valid = true;
    auto inspect = [&](int depth, Event event, Json& value) {
        const auto level = static_cast<std::size_t>(depth);
        if (!valid || (event == Event::array_start && level != 2) ||
            (event == Event::object_start && level >= keys.size())) {
            valid = false;
        } else if (event == Event::object_start) {
            keys[level] = 0;
        } else if (event == Event::key) {
            ++keys[level - 1];
        } else if (event == Event::object_end) {
            valid = keys[level] == value.size();
        }
        return valid;
    };
    auto header = Json::parse(text, inspect, false);
    if (!valid || !header.is_object()) {
        return failure();
    }
    Json metadata = Json::object();
    if (auto meta = header.find("__metadata__"); meta != header.end()) {
        if (!meta->is_object() || !std::ranges::all_of(*meta, [](const Json& value) { return value.is_string(); })) {
            return failure();
        }
        metadata = std::move(*meta);
        header.erase(meta);
    }
    return Header{std::move(header), std::move(metadata), payload};
}

// 先读文件头，允许模型适配器在创建参数前校验配置。成功时流停在数据区起点。
[[nodiscard]] inline EngineResult<Header> read_header(std::istream& in) try {
    const auto malformed = [&] { return failure(in.bad() ? Code::io_error : Code::invalid_format); };
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0 || !in.seekg(0, std::ios::beg)) {
        return failure(Code::io_error);
    }
    std::uint64_t length{};
    if (!in.read(reinterpret_cast<char*>(&length), sizeof(length))) {
        return malformed();
    }
    weights::convert_endian(std::span{&length, 1});
    if (size < 8 || length > max_header_size || length > static_cast<std::uint64_t>(size) - sizeof(length)) {
        return failure();
    }
    const auto payload = static_cast<std::uint64_t>(size) - sizeof(length) - length;
    std::string text(static_cast<std::size_t>(length), '\0');
    if (!in.read(text.data(), static_cast<std::streamsize>(length))) {
        return malformed();
    }
    return parse_header(text, payload);
} catch (const Json::exception&) {
    return failure();
}

// 两组张量在文件中可以任意交错，统一用字节区间校验整个数据区。
struct Block {
    std::uint64_t offset;
    std::size_t destination;
    std::size_t bytes;
    bool state;
};

template<WeightFileValue T>
[[nodiscard]] EngineResult<std::size_t> append_blocks(const Header& header, std::span<const TensorSpec> specs, std::vector<Block>& blocks, bool state) {
    std::size_t total = 0;
    for (const auto& spec : specs) {
        const Json& entry = header.tensors.at(spec.name);
        const auto& shape = entry.at("shape");
        const auto& offsets = entry.at("data_offsets");
        const auto is_unsigned = [](const Json& n) { return n.is_number_unsigned(); };
        if (entry.size() != 3 || !entry.at("dtype").is_string() ||
            !shape.is_array() || !std::ranges::all_of(shape, is_unsigned) ||
            !offsets.is_array() || offsets.size() != 2 || !std::ranges::all_of(offsets, is_unsigned)) {
            return failure();
        }
        if (entry.at("dtype") != dtype<T>) {
            return failure(Code::type_mismatch);
        }
        const auto count = element_count<T>(spec, total);
        if (!count) {
            return std::unexpected(count.error());
        }
        if (shape != file_shape(spec)) {
            return failure(Code::shape_mismatch);
        }
        const auto start = offsets[0].get<std::uint64_t>();
        const auto end = offsets[1].get<std::uint64_t>();
        const auto bytes = *count * sizeof(T);
        if (start > end || end > header.payload || end - start != bytes) {
            return failure();
        }
        blocks.push_back({start, total * sizeof(T), bytes, state});
        total += *count;
    }
    return total;
}

template<WeightFileValue T, WeightFileValue A>
[[nodiscard]] EngineResult<std::pair<std::vector<T>, std::vector<A>>> decode_with_state(std::istream& in, const Header& header, std::span<const TensorSpec> specs, std::span<const TensorSpec> state_specs) try {
    if (specs.size() > header.tensors.size() || header.tensors.size() - specs.size() != state_specs.size()) {
        return failure(Code::element_count_mismatch);
    }
    std::vector<Block> blocks;
    const auto count = append_blocks<T>(header, specs, blocks, false);
    if (!count) {
        return std::unexpected(count.error());
    }
    const auto state_count = append_blocks<A>(header, state_specs, blocks, true);
    if (!state_count) {
        return std::unexpected(state_count.error());
    }
    // 按物理顺序检查区间恰好覆盖数据区。验证完成后才按模型大小分配并顺序读取。
    std::ranges::sort(blocks, {}, &Block::offset);
    std::uint64_t cursor = 0;
    for (const auto& block : blocks) {
        if (block.offset != cursor) {
            return failure();
        }
        cursor += block.bytes;
    }
    if (cursor != header.payload) {
        return failure();
    }
    std::pair<std::vector<T>, std::vector<A>> result;
    result.first.resize(*count);
    result.second.resize(*state_count);
    const auto values = std::as_writable_bytes(std::span{result.first});
    const auto state = std::as_writable_bytes(std::span{result.second});
    for (const auto& block : blocks) {
        const auto dst = (block.state ? state : values).subspan(block.destination, block.bytes);
        if (!in.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(dst.size()))) {
            return failure(in.bad() ? Code::io_error : Code::invalid_format);
        }
    }
    weights::convert_endian(std::span{result.first});
    weights::convert_endian(std::span{result.second});
    if (!state_specs.empty() && !finite_weights<T>(result.first)) {
        return failure();
    }
    return result;
} catch (const Json::exception&) {
    return failure();
}

template<WeightFileValue T>
[[nodiscard]] EngineResult<std::vector<T>> decode(std::istream& in, const Header& header, std::span<const TensorSpec> specs) {
    auto result = decode_with_state<T, T>(in, header, specs, {});
    if (!result) {
        return std::unexpected(result.error());
    }
    return std::move(result->first);
}

} // namespace neuralforge::detail::safetensors
