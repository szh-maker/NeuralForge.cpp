#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <ostream>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/detail/safetensors_codec.h>
#include <neuralforge/io/detail/weight_io.h>
#include <neuralforge/io/io_result.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/linear.h>

namespace neuralforge {

namespace detail::safetensors {

// 键使用实际层下标，跳过无参数的激活层时仍保留其位置。
template<WeightFileValue T>
[[nodiscard]] std::vector<TensorSpec> sequential_specs(const Sequential<T>& model) {
    std::vector<TensorSpec> specs;
    const auto layers = model.layers();
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (const auto* linear = std::get_if<Linear<T>>(&layers[i])) {
            const auto prefix = std::to_string(i);
            const auto dims = linear->weight().layout().shape().dimensions();
            specs.push_back({prefix + ".weight", dims[0], dims[1]});
            specs.push_back({prefix + ".bias", dims[0], 1, true});
        }
    }
    return specs;
}

} // namespace detail::safetensors

// 按层下标命名参数，权重 [out, in]、偏置 [out]，与 torch.nn.Sequential 对应。
// 路径须以 .safetensors 结尾，写入完成后才替换目标。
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
            return detail::safetensors::encode(out, engine, std::span{*tensors}, detail::safetensors::sequential_specs(model));
        });
    });
}

// 只读取 .safetensors 文件。全部参数通过校验后才原地写回，旧句柄继续有效，梯度不变。
// 加载前应完成所有依赖原参数的反向传播。目标须连续，重叠区间的写入值须逐位一致。
template<typename Engine, WeightFileValue T>
requires requires(const Engine& engine, const Sequential<T>& model, std::span<Tensor<T>> dst, std::span<const T> values) {
    model.parameter_values(engine);
    { engine.check_write_layout(dst.front().layout()) } -> std::same_as<EngineResult<void>>;
    { engine.write_many(dst, values) } -> std::same_as<EngineResult<void>>;
}
[[nodiscard]] IOResult<void> load_weights(const Engine& engine, Sequential<T>& model, const std::filesystem::path& path) {
    return detail::try_io([&]() -> IOResult<void> {
        if (path.extension() != ".safetensors") {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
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
        const auto header = detail::safetensors::read_header(*in);
        if (!header) {
            return std::unexpected(header.error());
        }
        const auto values = detail::safetensors::decode<T>(*in, *header, detail::safetensors::sequential_specs(model));
        if (!values) {
            return std::unexpected(values.error());
        }
        return engine.write_many(std::span{*tensors}, std::span{*values});
    });
}

} // namespace neuralforge
