#pragma once

#include <concepts>
#include <expected>
#include <filesystem>
#include <ostream>
#include <span>

#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/detail/legacy_nfw.h>
#include <neuralforge/io/detail/safetensors_codec.h>
#include <neuralforge/io/detail/weight_io.h>
#include <neuralforge/io/io_result.h>
#include <neuralforge/model/sequential.h>

namespace neuralforge {

// 按层下标命名参数，权重 [out, in]、偏置 [out]，与 torch.nn.Sequential 对应。
// 只写 Safetensors。写入完成后才替换目标，避免覆盖旧的 NFW 文件。
template<typename Engine, WeightFileValue T>
requires requires(const Engine& engine, const Sequential<T>& model, const Tensor<T>& tensor, std::span<T> dst) {
    model.parameter_values(engine);
    { engine.read(tensor, dst) } -> std::same_as<EngineResult<void>>;
}
[[nodiscard]] IOResult<void> save_weights(const Engine& engine, const Sequential<T>& model, const std::filesystem::path& path) {
    return detail::try_io([&]() -> IOResult<void> {
        if (path.extension() != ".safetensors") {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        const auto tensors = model.parameter_values(engine);
        if (!tensors) {
            return std::unexpected(tensors.error());
        }
        return detail::weights::write_file(path, [&](std::ostream& out) {
            return detail::safetensors::encode(out, engine, model, std::span{*tensors});
        });
    });
}

// 兼容 NFW v1。全部参数通过校验后才原地写回，旧句柄继续有效，梯度不变。
// 加载前应完成所有依赖原参数的反向传播。目标须连续，重叠区间的写入值须逐位一致。
template<typename Engine, WeightFileValue T>
requires requires(const Engine& engine, const Sequential<T>& model, std::span<Tensor<T>> dst, std::span<const T> values) {
    model.parameter_values(engine);
    { engine.check_write_layout(dst.front().layout()) } -> std::same_as<EngineResult<void>>;
    { engine.write_many(dst, values) } -> std::same_as<EngineResult<void>>;
}
[[nodiscard]] IOResult<void> load_weights(const Engine& engine, Sequential<T>& model, const std::filesystem::path& path) {
    return detail::try_io([&]() -> IOResult<void> {
        auto tensors = model.parameter_values(engine);
        if (!tensors) {
            return std::unexpected(tensors.error());
        }
        for (const auto& tensor : *tensors) {
            if (auto status = engine.check_write_layout(tensor.layout()); !status) {
                return status;
            }
        }
        auto in = detail::open_input(path);
        if (!in) {
            return std::unexpected(in.error());
        }
        const auto values = path.extension() == ".nfw"
            ? detail::legacy_nfw::decode<T>(*in, *tensors)
            : detail::safetensors::decode<T>(*in, model, *tensors);
        if (!values) {
            return std::unexpected(values.error());
        }
        return engine.write_many(std::span{*tensors}, std::span{*values});
    });
}

} // namespace neuralforge
