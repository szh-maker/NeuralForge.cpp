#pragma once

#include <algorithm>
#include <charconv>
#include <concepts>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <format>
#include <ios>
#include <locale>
#include <ostream>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/detail/safetensors_codec.h>
#include <neuralforge/io/detail/weight_io.h>
#include <neuralforge/io/gpt_safetensors.h>
#include <neuralforge/io/io_result.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/optim/adamw.h>
#include <neuralforge/training/gpt_state.h>

namespace neuralforge {

namespace detail::safetensors {

[[nodiscard]] inline bool complete_epoch(const GPTTrainingProgress& progress, std::size_t step) noexcept {
    if (progress.batch_size == 0 || progress.samples_per_epoch == 0) {
        return false;
    }
    const auto batches = 1 + (progress.samples_per_epoch - 1) / progress.batch_size;
    return step % batches == 0 && step / batches == progress.epoch;
}

// 在经典区域设置下读写标准库的随机引擎状态。只接受当前实现能完整往返的格式。
[[nodiscard]] inline std::string shuffle_state(const std::mt19937_64& rng) {
    std::ostringstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.imbue(std::locale::classic());
    out << rng;
    return std::move(out).str();
}

// 读写共用同一项预检。游标可以非零，但它不能让全零的状态字通过校验。
[[nodiscard]] inline bool valid_shuffle_state(std::string_view text) noexcept {
    constexpr auto words = std::mt19937_64::state_size;
    if (text.empty() || text.size() > (words + 1) * 21 || text.find_first_not_of("0123456789 ") != std::string::npos) {
        return false;
    }
    const auto spaces = static_cast<std::size_t>(std::ranges::count(text, ' '));
    if (spaces == words) {
        const auto last = text.rfind(' ');
        std::size_t cursor{};
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data() + last + 1, end, cursor);
        if (parsed.ec != std::errc{} || parsed.ptr != end || cursor > words) {
            return false;
        }
        text = text.substr(0, last);
    } else if (spaces != words - 1) {
        return false;
    }
    return text.find_first_of("123456789") != std::string_view::npos;
}

[[nodiscard]] inline bool restore_shuffle(const std::string& text, std::mt19937_64& rng) {
    if (!valid_shuffle_state(text)) {
        return false;
    }
    std::istringstream in{text};
    in.imbue(std::locale::classic());
    return (in >> rng) && shuffle_state(rng) == text;
}

// 按模型参数顺序，先存所有一阶矩，再存所有二阶矩。每项沿用对应权重的文件形状。
[[nodiscard]] inline std::vector<TensorSpec> moment_specs(std::span<const TensorSpec> weights) {
    std::vector<TensorSpec> specs;
    specs.reserve(2 * weights.size());
    for (const auto* prefix : {"adamw.exp_avg.", "adamw.exp_avg_sq."}) {
        for (const auto& weight : weights) {
            specs.push_back({prefix + weight.name, weight.rows, weight.cols, weight.vector});
        }
    }
    return specs;
}

template<WeightFileValue T>
[[nodiscard]] Json checkpoint_metadata(const GPTCheckpoint<T>& checkpoint, const AdamWState<T>& state, std::size_t count, std::string shuffle) {
    auto meta = gpt_metadata(checkpoint.model.config());
    meta["neuralforge.checkpoint"] = "1";
    const auto& progress = checkpoint.progress;
    meta["epoch"] = std::to_string(progress.epoch);
    meta["batch_size"] = std::to_string(progress.batch_size);
    meta["samples_per_epoch"] = std::to_string(progress.samples_per_epoch);
    meta["data_fingerprint"] = std::to_string(progress.data_fingerprint);
    meta["seed"] = std::to_string(progress.seed);
    meta["shuffle_mt19937_64"] = std::move(shuffle);
    meta["adamw.step"] = std::to_string(state.step);
    // 最短可往返表示保留 double 精度，尤其不能把 epsilon 舍入到零。
    meta["adamw.learning_rate"] = std::format("{}", state.config.learning_rate);
    meta["adamw.beta1"] = std::format("{}", state.config.beta1);
    meta["adamw.beta2"] = std::format("{}", state.config.beta2);
    meta["adamw.epsilon"] = std::format("{}", state.config.epsilon);
    meta["adamw.weight_decay"] = std::format("{}", state.config.weight_decay);
    meta["adamw.fuse_parameters"] = state.config.fuse_parameters ? "true" : "false";
    std::string mask(count, '0');
    for (auto index : state.no_decay) {
        mask[index] = '1';
    }
    meta["adamw.no_decay"] = std::move(mask);
    return meta;
}

template<WeightFileValue T>
[[nodiscard]] IOResult<void> read_progress(const Json& meta, std::size_t count, GPTTrainingProgress& progress, AdamWState<T>& state) try {
    auto& config = state.config;
    if (!metadata_number(meta, "epoch", progress.epoch) || !metadata_number(meta, "batch_size", progress.batch_size) ||
        !metadata_number(meta, "samples_per_epoch", progress.samples_per_epoch) ||
        !metadata_number(meta, "data_fingerprint", progress.data_fingerprint) || !metadata_number(meta, "seed", progress.seed) ||
        !metadata_number(meta, "adamw.step", state.step) || !complete_epoch(progress, state.step) ||
        !metadata_number(meta, "adamw.learning_rate", config.learning_rate) ||
        !metadata_number(meta, "adamw.beta1", config.beta1) || !metadata_number(meta, "adamw.beta2", config.beta2) ||
        !metadata_number(meta, "adamw.epsilon", config.epsilon) || !metadata_number(meta, "adamw.weight_decay", config.weight_decay) ||
        !adamw_coefficients<accumulator_t<T>>(config)) {
        return failure();
    }
    const auto& fuse = meta.at("adamw.fuse_parameters");
    const auto& mask = meta.at("adamw.no_decay").get_ref<const std::string&>();
    if ((fuse != "true" && fuse != "false") || mask.size() != count || mask.find_first_not_of("01") != std::string::npos ||
        !restore_shuffle(meta.at("shuffle_mt19937_64").get_ref<const std::string&>(), progress.shuffle)) {
        return failure();
    }
    config.fuse_parameters = fuse == "true";
    for (std::size_t i = 0; i < count; ++i) {
        if (mask[i] == '1') {
            state.no_decay.push_back(i);
        }
    }
    return {};
} catch (const Json::exception&) {
    return failure();
}

} // namespace detail::safetensors

// 在一轮结束后调用。每个窗口批次恰好更新一次，优化器必须按模型顺序绑定全部独立参数。
// 同一个 .safetensors 文件包含参数、两份矩及下一轮所需的进度，完整写入后才替换旧断点。
template<typename Engine, WeightFileValue T>
requires detail::ReadsAdamWState<Engine, T> && requires(const Engine& engine, const GPT<T>& model, const std::filesystem::path& path) {
    save_gpt(engine, model, path);
}
[[nodiscard]] IOResult<void> save_gpt_checkpoint(const Engine& engine, const GPTCheckpoint<T>& checkpoint, const std::filesystem::path& path) {
    namespace st = detail::safetensors;
    return detail::try_io([&]() -> IOResult<void> {
        if (path.extension() != ".safetensors" || !st::complete_epoch(checkpoint.progress, checkpoint.optimizer.step_count())) {
            return st::failure(EngineErrorCode::invalid_argument);
        }
        auto shuffle = st::shuffle_state(checkpoint.progress.shuffle);
        if (!st::valid_shuffle_state(shuffle)) {
            return st::failure(EngineErrorCode::invalid_argument);
        }
        const auto weights = checkpoint.model.parameter_values(engine);
        if (!weights) {
            return std::unexpected(weights.error());
        }
        const auto state = checkpoint.optimizer.state(engine, *weights);
        if (!state) {
            return std::unexpected(state.error());
        }
        return detail::weights::write_file(path, [&](std::ostream& out) {
            const auto specs = st::gpt_specs(checkpoint.model.config());
            return st::encode_with_state(out, engine, std::span{*weights}, specs,
                                         st::checkpoint_metadata(checkpoint, *state, specs.size(), std::move(shuffle)),
                                         std::span{state->moments}, st::moment_specs(specs));
        });
    });
}

// 断点不含累计梯度，恢复后用 step(engine, gradients) 更新。继续训练前应核对语料指纹和每轮样本数。
template<WeightFileValue T, typename Engine>
requires detail::RestoresAdamW<Engine, T> && requires(const Engine& engine, const GPT<T>& model, const std::filesystem::path& path) {
    load_gpt<T>(engine, path);
    model.parameter_values(engine);
}
[[nodiscard]] IOResult<GPTCheckpoint<T>> load_gpt_checkpoint(const Engine& engine, const std::filesystem::path& path) {
    namespace st = detail::safetensors;
    return detail::try_io([&]() -> IOResult<GPTCheckpoint<T>> {
        if (!engine.valid()) {
            return st::failure(EngineErrorCode::invalid_engine);
        }
        if (path.extension() != ".safetensors") {
            return st::failure(EngineErrorCode::invalid_argument);
        }
        auto in = detail::open_input(path);
        if (!in) {
            return std::unexpected(in.error());
        }
        const auto header = st::read_header(*in);
        if (!header) {
            return std::unexpected(header.error());
        }
        const auto config = st::gpt_config(*header, true);
        if (!config) {
            return std::unexpected(config.error());
        }
        const auto specs = st::gpt_specs(*config);
        GPTTrainingProgress progress;
        AdamWState<T> state;
        if (auto status = st::read_progress(header->metadata, specs.size(), progress, state); !status) {
            return std::unexpected(status.error());
        }
        auto values = st::decode_with_state<T, accumulator_t<T>>(*in, *header, specs, st::moment_specs(specs));
        if (!values) {
            return std::unexpected(values.error());
        }
        // 参数写回后立即释放宿主权重副本，再为两份矩分配存储。
        auto model = st::restore_gpt<T>(engine, *config, std::move(values->first));
        if (!model) {
            return std::unexpected(model.error());
        }
        auto weights = model->parameter_values(engine);
        if (!weights) {
            return std::unexpected(weights.error());
        }
        state.moments = std::move(values->second);
        auto optimizer = AdamW<T>::from_state_direct(engine, *weights, state);
        if (!optimizer) {
            return std::unexpected(optimizer.error());
        }
        return GPTCheckpoint<T>{std::move(*model), std::move(*optimizer), std::move(progress)};
    });
}

} // namespace neuralforge
