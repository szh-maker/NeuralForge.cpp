#pragma once

#include <charconv>
#include <concepts>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <ostream>
#include <random>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/detail/safetensors_codec.h>
#include <neuralforge/io/detail/weight_io.h>
#include <neuralforge/io/io_result.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/model/gpt_config.h>

namespace neuralforge {

namespace detail::safetensors {

// Safetensors 元数据的值必须是字符串。保存已展开的隐藏宽度，避免依赖将来的默认值。
[[nodiscard]] inline Json gpt_metadata(const GPTConfig& config) {
    return {{"format", "pt"}, {"neuralforge.model", "gpt"}, {"neuralforge.version", "1"},
            {"vocab_size", std::to_string(config.vocab_size)}, {"block_size", std::to_string(config.block_size)},
            {"num_layers", std::to_string(config.num_layers)}, {"num_heads", std::to_string(config.num_heads)},
            {"embed_dim", std::to_string(config.embed_dim)}, {"hidden_dim", std::to_string(config.hidden_dim)},
            {"tie_weights", config.tie_weights ? "true" : "false"}};
}

template<typename Number>
[[nodiscard]] bool metadata_number(const Json& meta, const char* name, Number& value) {
    const auto& text = meta.at(name).get_ref<const std::string&>();
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

[[nodiscard]] inline IOResult<GPTConfig> gpt_config(const Header& header, bool checkpoint = false) try {
    const auto& meta = header.metadata;
    if (!meta.contains("neuralforge.model") || meta.at("neuralforge.model") != "gpt" ||
        meta.contains("neuralforge.checkpoint") != checkpoint) {
        return failure(Code::unsupported_model);
    }
    if (meta.at("neuralforge.version") != "1" || (checkpoint && meta.at("neuralforge.checkpoint") != "1")) {
        return failure(Code::unsupported_version);
    }
    const auto positive = [&](const char* name, std::size_t& value) {
        return metadata_number(meta, name, value) && value != 0;
    };
    GPTConfig config;
    const auto& tied = meta.at("tie_weights");
    if (!positive("vocab_size", config.vocab_size) || !positive("block_size", config.block_size) ||
        !positive("num_layers", config.num_layers) || !positive("num_heads", config.num_heads) ||
        !positive("embed_dim", config.embed_dim) || !positive("hidden_dim", config.hidden_dim) ||
        (tied != "true" && tied != "false")) {
        return failure();
    }
    config.tie_weights = tied == "true";
    // 先用文件头的实际键数约束层数，不能按未经校验的元数据分配参数清单。
    const auto fixed = config.tie_weights ? 4u : 5u;
    const auto copies = checkpoint ? 3u : 1u;  // 断点中每份参数还有两份同形的 AdamW 矩。
    const auto count = header.tensors.size() / copies;
    if (header.tensors.size() % copies != 0 || count < fixed || (count - fixed) % 12 != 0 ||
        (count - fixed) / 12 != config.num_layers) {
        return failure(Code::element_count_mismatch);
    }
    return resolve_gpt_config(config);
} catch (const Json::exception&) {
    return failure();
}

// 与 GPT::parameter_values 保持相同顺序。QKV 投影沿用框架布局，每个头内依次为 Q、K、V。
[[nodiscard]] inline std::vector<TensorSpec> gpt_specs(const GPTConfig& config) {
    const auto c = config.embed_dim;
    const auto d = config.hidden_dim;
    std::vector<TensorSpec> specs;
    const auto norm = [&](const std::string& name) {
        specs.push_back({name + ".weight", 1, c, true});
        specs.push_back({name + ".bias", 1, c, true});
    };
    const auto linear = [&](const std::string& name, std::size_t out, std::size_t in) {
        specs.push_back({name + ".weight", out, in});
        specs.push_back({name + ".bias", out, 1, true});
    };
    specs.push_back({"transformer.wte.weight", config.vocab_size, c});
    specs.push_back({"transformer.wpe.weight", config.block_size, c});
    for (std::size_t i = 0; i < config.num_layers; ++i) {
        const auto prefix = "transformer.h." + std::to_string(i);
        norm(prefix + ".ln_1");
        linear(prefix + ".attn.c_attn", 3 * c, c);
        linear(prefix + ".attn.c_proj", c, c);
        norm(prefix + ".ln_2");
        linear(prefix + ".mlp.c_fc", d, c);
        linear(prefix + ".mlp.c_proj", c, d);
    }
    norm("transformer.ln_f");
    if (!config.tie_weights) {
        specs.push_back({"lm_head.weight", config.vocab_size, c});
    }
    return specs;
}

// 名称、类型、形状和数据区间通过校验后才创建模型，保持默认初始化随机流不变。
template<WeightFileValue T, typename Engine>
[[nodiscard]] IOResult<GPT<T>> restore_gpt(const Engine& engine, const GPTConfig& config, std::vector<T> values) {
    std::mt19937_64 rng;
    auto model = GPT<T>::create(engine, config, rng);
    if (!model) {
        return model;
    }
    auto tensors = model->parameter_values(engine);
    if (!tensors) {
        return std::unexpected(tensors.error());
    }
    if (auto status = engine.write_many(std::span{*tensors}, std::span<const T>{values}); !status) {
        return std::unexpected(status.error());
    }
    return model;
}

} // namespace detail::safetensors

// 将模型配置和独立权重写入一个 .safetensors 文件。写入完成后才替换目标。
// 共享的词嵌入只写一次。文件不包含梯度、优化器或训练进度。
template<typename Engine, WeightFileValue T>
requires requires(const Engine& engine, const GPT<T>& model, const Tensor<T>& tensor, std::span<T> dst) {
    model.parameter_values(engine);
    { engine.read(tensor, dst) } -> std::same_as<EngineResult<void>>;
}
[[nodiscard]] IOResult<void> save_gpt(const Engine& engine, const GPT<T>& model, const std::filesystem::path& path) {
    return detail::try_io([&]() -> IOResult<void> {
        if (path.extension() != ".safetensors") {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        const auto tensors = model.parameter_values(engine);
        if (!tensors) {
            return std::unexpected(tensors.error());
        }
        return detail::weights::write_file(path, [&](std::ostream& out) {
            const auto& config = model.config();
            return detail::safetensors::encode(out, engine, std::span{*tensors},
                                               detail::safetensors::gpt_specs(config), detail::safetensors::gpt_metadata(config));
        });
    });
}

// 在指定引擎上重建独立模型，恢复词表绑定。要求 NeuralForge GPT 元数据和完全匹配的元素类型。
template<WeightFileValue T, typename Engine>
requires detail::CreatesGPT<Engine, T> && requires(const Engine& engine, std::span<Tensor<T>> dst, std::span<const T> src) {
    { engine.valid() } -> std::same_as<bool>;
    { engine.write_many(dst, src) } -> std::same_as<EngineResult<void>>;
}
[[nodiscard]] IOResult<GPT<T>> load_gpt(const Engine& engine, const std::filesystem::path& path) {
    return detail::try_io([&]() -> IOResult<GPT<T>> {
        if (!engine.valid()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
        }
        if (path.extension() != ".safetensors") {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        auto in = detail::open_input(path);
        if (!in) {
            return std::unexpected(in.error());
        }
        const auto header = detail::safetensors::read_header(*in);
        if (!header) {
            return std::unexpected(header.error());
        }
        const auto config = detail::safetensors::gpt_config(*header);
        if (!config) {
            return std::unexpected(config.error());
        }
        auto values = detail::safetensors::decode<T>(*in, *header, detail::safetensors::gpt_specs(*config));
        if (!values) {
            return std::unexpected(values.error());
        }
        return detail::safetensors::restore_gpt<T>(engine, *config, std::move(*values));
    });
}

} // namespace neuralforge
