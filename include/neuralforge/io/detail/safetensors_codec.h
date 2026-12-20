#pragma once

#include <algorithm>
#include <array>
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
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/weight_io.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/linear.h>

namespace neuralforge::detail::safetensors {

using Json = nlohmann::json;
using Code = EngineErrorCode;
inline constexpr std::uint64_t max_header_size = 100'000'000;

template<WeightFileValue T>
inline constexpr const char* dtype = std::same_as<T, f16> ? "F16" : std::same_as<T, float> ? "F32" : "F64";

[[nodiscard]] inline auto failure(Code code = Code::invalid_format) {
    return std::unexpected(EngineError{code});
}

// PyTorch Sequential 的键使用实际层下标，跳过无参数的激活层时仍保留其位置。
template<WeightFileValue T>
[[nodiscard]] std::vector<std::string> parameter_names(const Sequential<T>& model) {
    std::vector<std::string> names;
    const auto layers = model.layers();
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (std::holds_alternative<Linear<T>>(layers[i])) {
            const auto prefix = std::to_string(i);
            names.push_back(prefix + ".weight");
            names.push_back(prefix + ".bias");
        }
    }
    return names;
}

// 内部偏置是 [out, 1]，文件使用 nn.Linear 的一维 [out]。
template<WeightFileValue T>
[[nodiscard]] Json file_shape(const Tensor<T>& tensor, bool bias) {
    const auto dims = tensor.layout().shape().dimensions();
    return bias ? Json::array({dims[0]}) : Json::array({dims[0], dims[1]});
}

template<typename Engine, WeightFileValue T>
[[nodiscard]] EngineResult<void> encode(std::ostream& out, const Engine& engine, const Sequential<T>& model, std::span<const Tensor<T>> tensors) try {
    const auto names = parameter_names(model);
    if (names.size() != tensors.size()) {
        return failure(Code::element_count_mismatch);
    }
    Json header = {{"__metadata__", {{"format", "pt"}}}};
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto count = tensors[i].layout().shape().numel();
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T) ||
            count > (std::numeric_limits<std::uint64_t>::max() - offset) / sizeof(T) ||
            !std::in_range<std::streamsize>(count * sizeof(T))) {
            return failure(Code::size_overflow);
        }
        const auto end = offset + count * sizeof(T);
        header[names[i]] = {{"dtype", dtype<T>}, {"shape", file_shape(tensors[i], i % 2 != 0)},
                            {"data_offsets", {offset, end}}};
        offset = end;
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
        weights::convert_endian(std::span{buffer});
        const auto bytes = static_cast<std::streamsize>(buffer.size() * sizeof(T));
        if (!out.write(reinterpret_cast<const char*>(buffer.data()), bytes)) {
            return failure(Code::io_error);
        }
    }
    return {};
} catch (const Json::exception&) {
    return failure();
}

// 合法的对象只有文件头和其直接子对象。解析器会覆盖同名键，逐层核对键数可发现重复键。
[[nodiscard]] inline EngineResult<Json> parse_header(const std::string& text) {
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
    if (auto meta = header.find("__metadata__"); meta != header.end()) {
        if (!meta->is_object() || !std::ranges::all_of(*meta, [](const Json& value) { return value.is_string(); })) {
            return failure();
        }
        header.erase(meta);
    }
    return header;
}

// 文件中的区间按字节计，目标位置按模型参数顺序以元素计。
struct Block {
    std::uint64_t offset;
    std::size_t destination;
    std::size_t count;
};

template<WeightFileValue T>
[[nodiscard]] EngineResult<std::vector<T>> decode(std::istream& in, const Sequential<T>& model, std::span<const Tensor<T>> tensors) try {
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
    const auto header = parse_header(text);
    if (!header) {
        return std::unexpected(header.error());
    }
    const auto names = parameter_names(model);
    if (names.size() != tensors.size() || header->size() != names.size()) {
        return failure(Code::element_count_mismatch);
    }
    std::vector<T> values;
    std::vector<Block> blocks;
    std::size_t total = 0;
    for (std::size_t i = 0; i < names.size(); ++i) {
        const Json& entry = header->at(names[i]);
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
        if (shape != file_shape(tensors[i], i % 2 != 0)) {
            return failure(Code::shape_mismatch);
        }
        const auto start = offsets[0].get<std::uint64_t>();
        const auto end = offsets[1].get<std::uint64_t>();
        const auto count = tensors[i].layout().shape().numel();
        if (count > values.max_size() - total || !std::in_range<std::streamsize>(count * sizeof(T))) {
            return failure(Code::size_overflow);
        }
        if (start > end || end > payload || end - start != count * sizeof(T)) {
            return failure();
        }
        blocks.push_back({start, total, count});
        total += count;
    }

    // 按物理顺序检查区间恰好覆盖数据区。验证完成后才按模型大小分配并顺序读取。
    std::ranges::sort(blocks, {}, &Block::offset);
    std::uint64_t cursor = 0;
    for (const auto& block : blocks) {
        if (block.offset != cursor) {
            return failure();
        }
        cursor += block.count * sizeof(T);
    }
    if (cursor != payload) {
        return failure();
    }
    values.resize(total);
    for (const auto& block : blocks) {
        auto dst = std::span{values}.subspan(block.destination, block.count);
        if (!in.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(dst.size_bytes()))) {
            return malformed();
        }
        weights::convert_endian(dst);
    }
    return values;
} catch (const Json::exception&) {
    return failure();
}

} // namespace neuralforge::detail::safetensors
