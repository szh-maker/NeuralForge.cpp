#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <ostream>
#include <span>

#include <neuralforge_onnx.pb.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/detail/onnx_graph.h>
#include <neuralforge/io/detail/weight_io.h>
#include <neuralforge/io/io_result.h>
#include <neuralforge/model/sequential.h>

namespace neuralforge {

// 生成标准 ONNX 推理图，外部端口按 [batch, features] 排列。参数内嵌在图中。
template<typename Engine, WeightFileValue T>
requires detail::ChecksModel<Engine, T> && requires(const Engine& engine, const Tensor<T>& tensor, std::span<T> dst) {
    { engine.read(tensor, dst) } -> std::same_as<EngineResult<void>>;
}
[[nodiscard]] IOResult<void> save_model(const Engine& engine, const Sequential<T>& model, const std::filesystem::path& path) {
    return detail::try_io([&]() -> IOResult<void> {
        if (path.extension() != ".onnx") {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        neuralforge_onnx::ModelProto message;
        if (auto status = detail::onnx::encode_graph(engine, model, message); !status) {
            return status;
        }
        if (message.ByteSizeLong() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        return detail::weights::write_file(path, [&](std::ostream& out) -> IOResult<void> {
            if (!message.SerializeToOstream(&out)) {
                return std::unexpected(EngineError{EngineErrorCode::io_error});
            }
            return {};
        });
    });
}

// 将单输入单输出的 Gemm / Relu / Softmax 链还原为原生模型。Softmax 只支持特征轴。
// 拒绝未知运算、分支和外部数据。
// 还原后的 forward 仍遵循每列一个样本的布局。批大小可变，纯激活链的特征数也可变。
template<WeightFileValue T, typename Engine>
requires detail::BuildsSequential<Engine, T> && requires(const Engine& engine, const Shape& shape, const Tensor<T>& x, std::span<const T> data) {
    { engine.template from_host<T>(shape, data) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.transpose_view(x) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.clone(x) } -> std::same_as<EngineResult<Tensor<T>>>;
}
[[nodiscard]] IOResult<Sequential<T>> load_model(const Engine& engine, const std::filesystem::path& path) {
    return detail::try_io([&]() -> IOResult<Sequential<T>> {
        if (!engine.valid()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
        }
        auto in = detail::open_input(path);
        if (!in) {
            return std::unexpected(in.error());
        }
        neuralforge_onnx::ModelProto message;
        if (!message.ParseFromIstream(&*in) || in->bad()) {
            return std::unexpected(EngineError{in->bad() ? EngineErrorCode::io_error : EngineErrorCode::invalid_format});
        }
        return detail::onnx::decode_graph<T>(engine, message);
    });
}

} // namespace neuralforge
