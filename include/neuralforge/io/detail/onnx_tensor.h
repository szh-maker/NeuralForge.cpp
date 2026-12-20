#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <neuralforge_onnx.pb.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/weight_io.h>
#include <neuralforge/io/io_result.h>

namespace neuralforge::detail::onnx {

namespace proto = ::neuralforge_onnx;
using Code = EngineErrorCode;

[[nodiscard]] inline auto failure(Code code = Code::invalid_format) {
    return std::unexpected(EngineError{code});
}

template<WeightFileValue T>
inline constexpr int type_id = std::same_as<T, float> ? proto::TensorProto::FLOAT :
                               std::same_as<T, double> ? proto::TensorProto::DOUBLE : proto::TensorProto::FLOAT16;

// 只操作引擎提供的逻辑行主序副本。ONNX 的偏置向量省去内部的单列维度。
template<typename Engine, WeightFileValue T>
[[nodiscard]] IOResult<void> encode_tensor(const Engine& engine, const Tensor<T>& tensor, bool bias, proto::TensorProto& output) {
    if (auto status = engine.check_matrix(tensor); !status) {
        return status;
    }
    const auto& shape = tensor.layout().shape();
    const auto dims = shape.dimensions();
    if (shape.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()) / sizeof(T)) {
        return failure(Code::size_overflow);
    }
    std::vector<T> data(shape.numel());
    if (auto status = engine.read(tensor, std::span{data}); !status) {
        return status;
    }
    weights::convert_endian(std::span{data});
    output.set_data_type(type_id<T>);
    output.add_dims(static_cast<std::int64_t>(dims[0]));
    if (!bias) {
        output.add_dims(static_cast<std::int64_t>(dims[1]));
    }
    output.set_raw_data(data.data(), data.size() * sizeof(T));
    return {};
}

// raw_data 和类型专用字段只能选其一。先核实实际字节数，再为外部尺寸分配空间。
template<WeightFileValue T>
[[nodiscard]] IOResult<std::vector<T>> decode_values(const proto::TensorProto& tensor, std::size_t count) {
    if (tensor.data_type() != type_id<T>) {
        return failure(Code::type_mismatch);
    }
    if (tensor.has_segment() || tensor.external_data_size() || tensor.data_location() != proto::TensorProto::DEFAULT) {
        return failure(Code::unsupported_model);
    }
    if (tensor.int64_data_size() || tensor.uint64_data_size() || tensor.string_data_size() ||
        (tensor.int32_data_size() && !std::same_as<T, f16>) ||
        (tensor.float_data_size() && !std::same_as<T, float>) ||
        (tensor.double_data_size() && !std::same_as<T, double>)) {
        return failure();
    }
    if (count > std::vector<T>{}.max_size()) {
        return failure(Code::size_overflow);
    }
    if (tensor.has_raw_data()) {
        const auto& raw = tensor.raw_data();
        if (raw.size() != count * sizeof(T) || tensor.float_data_size() ||
            tensor.double_data_size() || tensor.int32_data_size()) {
            return failure();
        }
        std::vector<T> values(count);
        std::memcpy(values.data(), raw.data(), raw.size());
        weights::convert_endian(std::span{values});
        return values;
    }

    if constexpr (std::same_as<T, f16>) {
        if (static_cast<std::size_t>(tensor.int32_data_size()) != count) {
            return failure();
        }
        std::vector<T> values;
        values.reserve(count);
        for (auto bits : tensor.int32_data()) {
            if (!std::in_range<std::uint16_t>(bits)) {
                return failure();
            }
            values.push_back(f16::from_bits(static_cast<std::uint16_t>(bits)));
        }
        return values;
    } else {
        const auto& data = [&]() -> const auto& {
            if constexpr (std::same_as<T, float>) {
                return tensor.float_data();
            } else {
                return tensor.double_data();
            }
        }();
        if (static_cast<std::size_t>(data.size()) != count) {
            return failure();
        }
        return std::vector<T>(data.begin(), data.end());
    }
}

template<WeightFileValue T, typename Engine>
[[nodiscard]] IOResult<Tensor<T>> decode_matrix(const Engine& engine, const proto::TensorProto& src, bool bias, bool transpose) {
    const auto rank = src.dims_size();
    if (bias ? (rank != 1 && (rank != 2 || src.dims(0) != 1)) : rank != 2) {
        return failure(Code::shape_mismatch);
    }
    for (const auto dim : src.dims()) {
        if (dim <= 0 || !std::in_range<std::size_t>(dim)) {
            return failure(Code::shape_mismatch);
        }
    }
    const auto rows = static_cast<std::size_t>(src.dims(bias ? rank - 1 : 0));
    const auto cols = bias ? std::size_t{1} : static_cast<std::size_t>(src.dims(1));
    const auto shape = Shape::create({rows, cols});
    if (!shape) {
        return failure(shape.error() == ShapeError::allocation_failure ? Code::allocation_failure : Code::size_overflow);
    }
    const auto values = decode_values<T>(src, shape->numel());
    if (!values) {
        return std::unexpected(values.error());
    }
    auto matrix = engine.template from_host<T>(*shape, *values);
    if (!matrix || !transpose) {
        return matrix;
    }
    // Gemm 的 transB=0 使用 [in,out]，转换为训练可原地更新的连续 [out,in]。
    const auto view = engine.transpose_view(*matrix);
    if (!view) {
        return std::unexpected(view.error());
    }
    return engine.clone(*view);
}

} // namespace neuralforge::detail::onnx
