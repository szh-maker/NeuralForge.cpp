#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <ostream>

#include <neuralforge_onnx.pb.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/detail/onnx_graph.h>
#include <neuralforge/io/detail/weight_io.h>
#include <neuralforge/io/io_result.h>
#include <neuralforge/model/sequential.h>

namespace neuralforge {

// 生成标准 ONNX 推理图，外部端口按 [batch, features] 排列。参数内嵌在图中。
template<typename Engine, WeightFileValue T>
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
// 还原后的 forward 仍遵循框架内部每列一个样本的布局。
template<WeightFileValue T, typename Engine>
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
