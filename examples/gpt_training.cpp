#include <neuralforge/model/gpt.h>

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/data/byte_tokenizer.h>
#include <neuralforge/data/language_model_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#ifdef NEURALFORGE_WITH_METAL
#include <neuralforge/engine/gpu_engine.h>
#endif
#include <neuralforge/engine/tensor.h>
#include <neuralforge/inference/generation.h>
#include <neuralforge/inference/sampling.h>
#ifdef NEURALFORGE_WITH_SAFETENSORS
#include <neuralforge/io/gpt_checkpoint.h>
#include <neuralforge/io/gpt_safetensors.h>
#endif
#include <neuralforge/io/text.h>
#include <neuralforge/model/gpt_config.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/optim/adamw.h>
#include <neuralforge/training/gpt_state.h>

namespace {
using namespace neuralforge;

struct Options {
    std::filesystem::path file = "datasets/tiny-shakespeare/input.txt";
    std::filesystem::path model_file;
    std::filesystem::path checkpoint_file;
    std::filesystem::path resume_file;
    bool load_only = false;
    BackendKind backend = BackendKind::cpu;
    std::size_t threads = 1;
    std::size_t epochs = 1;
    std::size_t batch_size = 8;
    std::size_t seed = 5489;
    GPTConfig model{.vocab_size = ByteTokenizer::vocab_size, .block_size = 64, .num_layers = 2, .num_heads = 4, .embed_dim = 64};
    AdamWConfig optimizer{.fuse_parameters = true};
    std::string_view prompt;
    std::size_t max_new_tokens = 64;
    std::optional<std::size_t> sample_seed;
    SamplingConfig sampling;
};

constexpr auto usage =
    "Usage: gpt_training [--data FILE] [--epochs N] [--batch-size N] [--block-size N]\n"
    "       [--layers N] [--heads N] [--embed-dim N] [--learning-rate RATE] [--seed N] [outputs] [options]\n"
    "   or: gpt_training --resume STATE.safetensors [--data FILE] [--epochs N] [outputs] [options]\n"
    "   or: gpt_training --load MODEL.safetensors --prompt TEXT [--seed N] [options]\n"
    "Outputs: [--checkpoint STATE.safetensors] [--save MODEL.safetensors] [--prompt TEXT]\n"
    "Options: [--backend cpu|metal] [--threads N]\n"
    "         [--max-new-tokens N] [--temperature T] [--top-k K] [--sample-seed N]\n"
    "Default corpus is datasets/tiny-shakespeare/input.txt. The last 10% is held out for validation.\n"
    "With --resume, --epochs counts additional epochs. Use --checkpoint to save after each validation.\n"
    "Use --prompt=TEXT when the prompt starts with --.\n"
    "With --prompt, generate 64 bytes by default. Temperature 0 is greedy. Top-k 0 uses all bytes.";

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T>
T take(EngineResult<T> result, const char* operation) {
    check(result.has_value(), operation);
    return std::move(*result);
}

template<typename T>
T number(std::string_view text) {
    T value{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    check(parsed.ec == std::errc{} && parsed.ptr == end, "Invalid numeric option");
    return value;
}

// 已有文件按文件身份比较。尚未创建的输出也需要解析相对路径和父目录的符号链接。
bool same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
    if (a.empty() || b.empty()) {
        return false;
    }
    std::error_code error;
    if (a == b || std::filesystem::equivalent(a, b, error)) {
        return true;
    }
    const auto resolve = [](const std::filesystem::path& path) {
        std::error_code ec;
        const auto full = std::filesystem::absolute(path, ec);
        check(!ec, "Cannot resolve file path");
        auto resolved = std::filesystem::weakly_canonical(full, ec);
        check(!ec, "Cannot resolve file path");
        return resolved;
    };
    return resolve(a) == resolve(b);
}

Options parse_options(int argc, char** argv) {
    Options options;
    std::set<std::string_view> seen;
    bool sampling_set = false;
    bool config_set = false;
    constexpr std::string_view prompt_prefix = "--prompt=";
    for (int i = 1; i < argc; ++i) {
        std::string_view arg{argv[i]};
        if (arg == "--help") {
            std::puts(usage);
            std::exit(EXIT_SUCCESS);
        }
        std::string_view value;
        if (arg.starts_with(prompt_prefix)) {
            value = arg.substr(prompt_prefix.size());
            arg = "--prompt";
        } else {
            check(i + 1 < argc, usage);
            value = argv[++i];
            check(!value.starts_with("--"), usage);
        }
        check(!value.empty(), usage);
        check(seen.insert(arg).second, "Specify each option only once");
        if (arg == "--data") {
            options.file = value;
        } else if (arg == "--checkpoint") {
            options.checkpoint_file = value;
        } else if (arg == "--resume") {
            options.resume_file = value;
        } else if (arg == "--save" || arg == "--load") {
            check(options.model_file.empty(), "Specify either --save or --load once");
            options.model_file = value;
            options.load_only = arg == "--load";
        } else if (arg == "--backend") {
            check(value == "cpu" || value == "metal", "Expected --backend cpu or --backend metal");
            options.backend = value == "cpu" ? BackendKind::cpu : BackendKind::metal;
        } else if (arg == "--threads") {
            options.threads = number<std::size_t>(value);
            check(options.threads > 0, "Expected a positive thread count");
        } else if (arg == "--epochs") {
            options.epochs = number<std::size_t>(value);
            check(options.epochs > 0, "Expected a positive epoch count");
        } else if (arg == "--seed") {
            options.seed = number<std::size_t>(value);
        } else if (arg == "--prompt") {
            options.prompt = value;
        } else if (arg == "--max-new-tokens") {
            options.max_new_tokens = number<std::size_t>(value);
            sampling_set = true;
        } else if (arg == "--sample-seed") {
            options.sample_seed = number<std::size_t>(value);
            sampling_set = true;
        } else if (arg == "--temperature") {
            options.sampling.temperature = number<double>(value);
            sampling_set = true;
        } else if (arg == "--top-k") {
            options.sampling.top_k = number<std::size_t>(value);
            sampling_set = true;
        } else if (arg == "--learning-rate") {
            config_set = true;
            const auto rate = number<float>(value);
            check(rate > 0 && std::isfinite(rate), "Expected a finite positive learning rate");
            options.optimizer.learning_rate = rate;
        } else {
            config_set = true;
            const auto n = number<std::size_t>(value);
            check(n > 0, "Expected a positive integer");
            if (arg == "--batch-size") {
                options.batch_size = n;
            } else if (arg == "--block-size") {
                options.model.block_size = n;
            } else if (arg == "--layers") {
                options.model.num_layers = n;
            } else if (arg == "--heads") {
                options.model.num_heads = n;
            } else if (arg == "--embed-dim") {
                options.model.embed_dim = n;
            } else {
                check(false, usage);
            }
        }
    }
#ifndef NEURALFORGE_WITH_SAFETENSORS
    check(options.model_file.empty() && options.checkpoint_file.empty() && options.resume_file.empty(),
          "--save, --load, --checkpoint and --resume require -DNEURALFORGE_ENABLE_SAFETENSORS=ON");
#endif
    for (const auto* file : {&options.model_file, &options.checkpoint_file, &options.resume_file}) {
        check(file->empty() || file->extension() == ".safetensors", "Expected a .safetensors file");
    }
    if (options.load_only) {
        check(!config_set && !seen.contains("--data") && !seen.contains("--epochs") &&
              options.checkpoint_file.empty() && options.resume_file.empty(), "--load cannot be combined with training options");
        check(!options.prompt.empty(), "--load requires --prompt TEXT");
    } else {
        check(options.resume_file.empty() || (!config_set && !seen.contains("--seed")),
              "--resume restores the seed, batch size, learning rate and model dimensions. Omit those options.");
        check(!same_file(options.file, options.model_file) && !same_file(options.file, options.checkpoint_file) &&
              !same_file(options.file, options.resume_file), "Keep the corpus separate from model and checkpoint files");
        check(!same_file(options.model_file, options.checkpoint_file) && !same_file(options.model_file, options.resume_file),
              "--save must use a different file from --checkpoint and --resume");
    }
    check(!seen.contains("--threads") || options.backend == BackendKind::cpu, "--threads requires --backend cpu");
    check(options.model.embed_dim % options.model.num_heads == 0, "--embed-dim must be divisible by --heads");
    check(!sampling_set || !options.prompt.empty(), "Sampling options require --prompt TEXT");
    check(valid_sampling_config(options.sampling, options.model.vocab_size), "Expected finite --temperature >= 0 and --top-k in [0, 256]");
    const auto limit = std::vector<std::size_t>{}.max_size();
    check(options.prompt.size() <= limit && options.max_new_tokens <= limit - options.prompt.size(), "Generation length is too large");
    return options;
}

std::pair<LanguageModelDataset, LanguageModelDataset> load_data(const Options& options, std::uint64_t& fingerprint) {
    const auto text = read_text(options.file);
    if (!text) {
        const auto code = text.error().code;
        const char* reason = code == EngineErrorCode::allocation_failure ? "Not enough memory" :
                             code == EngineErrorCode::size_overflow ? "File is too large" :
                             "Supply a readable file with --data FILE or see datasets/tiny-shakespeare/README.md";
        std::fprintf(stderr, "Cannot read %s. %s\n", options.file.string().c_str(), reason);
        std::exit(EXIT_FAILURE);
    }
    if (!options.resume_file.empty() || !options.checkpoint_file.empty()) {
        // 对原始字节做 FNV-1a，语料迁移路径后仍可续训，同长度的内容变化也能检测。
        fingerprint = 14695981039346656037ULL;
        for (const char byte : *text) {
            fingerprint ^= static_cast<unsigned char>(byte);
            fingerprint *= 1099511628211ULL;
        }
    }
    // 先按字节划分末尾 10%，再分别开窗。步长 T 保证每个预测目标每轮最多计一次。
    const auto n = text->size();
    const auto held_out = n / 10 + (n % 10 != 0 ? 1u : 0u);
    const auto length = options.model.block_size;
    check(held_out > length && n - held_out > length, "Corpus too short for the 90/10 split. Reduce --block-size or use a longer file.");
    auto tokens = take(ByteTokenizer::encode(*text), "Cannot encode text");
    auto data = take(LanguageModelDataset::create(std::move(tokens), length, length), "Cannot create language model dataset");
    return take(data.split(held_out), "Cannot split language model dataset");
}

struct LossTotal {
    double weighted_loss = 0;
    std::size_t tokens = 0;
};

template<typename Engine>
LossTotal train_epoch(
    const Engine& engine, const GPT<float>& model, AdamW<float>& optimizer,
    const LanguageModelDataset& data, std::size_t batch_size, std::mt19937_64& rng
) {
    const CrossEntropyLoss<float> loss;
    const auto train = [&](auto loss_gradient) {
        const auto step = [&](const auto& inputs, const auto& targets) -> EngineResult<void> {
            const auto pass = model.forward_train(engine, inputs);
            if (!pass) {
                return std::unexpected(pass.error());
            }
            const auto scores = model.logits_view(engine, pass->output);
            if (!scores) {
                return std::unexpected(scores.error());
            }
            const auto gradient = loss_gradient(*scores, targets);
            if (!gradient) {
                return std::unexpected(gradient.error());
            }
            const auto grads = model.backward_columns(engine, *pass, *gradient);
            if (!grads) {
                return std::unexpected(grads.error());
            }
            return optimizer.step(engine, *grads);
        };
        return for_each_shuffled_batch(engine, data, batch_size, rng, step);
    };
    if constexpr (requires(const Tensor<float>& scores, const Tensor<std::size_t>& targets) {
        loss.backward_deferred(engine, scores, targets);
        engine.with_deferred_metrics([]() -> EngineResult<void> { return {}; });
    }) {
        const auto totals = take(engine.with_deferred_metrics([&] {
            return train([&](const auto& scores, const auto& targets) {
                return loss.backward_deferred(engine, scores, targets);
            });
        }), "Training failed during deferred validation or execution");
        return {totals.weighted_loss, totals.total};
    } else {
        LossTotal totals;
        const auto status = train([&](const auto& scores, const auto& targets) -> EngineResult<Tensor<float>> {
            auto batch = loss.forward_backward(engine, scores, targets);
            if (!batch) {
                return std::unexpected(batch.error());
            }
            if (!std::isfinite(batch->loss)) {
                return std::unexpected(EngineError{EngineErrorCode::arithmetic_overflow});
            }
            const auto count = targets.layout().shape().numel();
            totals.weighted_loss += static_cast<double>(batch->loss) * static_cast<double>(count);
            totals.tokens += count;
            return std::move(batch->gradient);
        });
        check(status.has_value(), "Training batch failed");
        return totals;
    }
}

template<typename Engine>
LossTotal evaluate(const Engine& engine, const GPT<float>& model, const LanguageModelDataset& data, std::size_t batch_size) {
    const CrossEntropyLoss<float> loss;
    LossTotal totals;
    const auto evaluate_batches = [&] {
        return for_each_batch(engine, data, batch_size, [&](const auto& inputs, const auto& targets) -> EngineResult<void> {
            const auto output = model.forward(engine, inputs);
            if (!output) {
                return std::unexpected(output.error());
            }
            const auto scores = model.logits_view(engine, *output);
            if (!scores) {
                return std::unexpected(scores.error());
            }
            const auto mean = loss.forward(engine, *scores, targets);
            if (!mean) {
                return std::unexpected(mean.error());
            }
            const auto count = targets.layout().shape().numel();
            totals.weighted_loss += static_cast<double>(*mean) * static_cast<double>(count);
            totals.tokens += count;
            return {};
        });
    };
    if constexpr (requires { engine.with_command_batch(evaluate_batches); }) {
        check(engine.with_command_batch(evaluate_batches).has_value(), "Validation failed");
    } else {
        check(evaluate_batches().has_value(), "Validation failed");
    }
    return totals;
}

template<typename Engine>
void generate_text(const Engine& engine, const GPT<float>& model, const Options& options) {
    const auto prompt = take(ByteTokenizer::encode(options.prompt), "Cannot encode prompt");
    const auto seed = options.sample_seed.value_or(options.seed);
    std::mt19937_64 rng{seed};
    const auto ids = take(generate(engine, model, prompt, options.max_new_tokens, rng, options.sampling), "GPT generation failed");
    const auto text = take(ByteTokenizer::decode(ids), "Cannot decode generated text");
    std::printf("generated %zu tokens  temperature %.6g  top_k %zu  sample seed %zu\n",
                ids.size() - prompt.size(), options.sampling.temperature, options.sampling.top_k, seed);
    // 字节模型可能生成控制符和不完整的 UTF-8 序列，按转义形式显示，避免直接写入终端。
    std::puts(std::format("{:?}", text).c_str());
}

void print_model(const GPT<float>& model, const Options& options) {
    const auto& config = model.config();
    std::printf("GPT backend %s  threads %zu", options.backend == BackendKind::cpu ? "cpu" : "metal",
                options.backend == BackendKind::cpu ? options.threads : 0);
    if (!options.load_only) {
        std::printf("  seed %zu", options.seed);
    }
    std::printf("  vocab %zu  layers %zu  heads %zu  embed dim %zu  parameters %zu\n",
                config.vocab_size, config.num_layers, config.num_heads, config.embed_dim, model.parameter_count());
}

#ifdef NEURALFORGE_WITH_SAFETENSORS
[[noreturn]] void model_error(const char* operation, const std::filesystem::path& path, EngineErrorCode code) {
    const char* reason = "expected compatible NeuralForge GPT data";
    switch (code) {
    case EngineErrorCode::io_error:
        reason = "check the file path, permissions and any existing .tmp file";
        break;
    case EngineErrorCode::allocation_failure:
        reason = "not enough memory";
        break;
    case EngineErrorCode::size_overflow:
        reason = "model is too large";
        break;
    case EngineErrorCode::type_mismatch:
        reason = "expected float32 weights";
        break;
    case EngineErrorCode::arithmetic_overflow:
        reason = "non-finite training values";
        break;
    case EngineErrorCode::unsupported_model:
        reason = "use --resume for an AdamW checkpoint or --load for an inference model";
        break;
    case EngineErrorCode::unsupported_version:
        reason = "unsupported GPT model version";
        break;
    case EngineErrorCode::execution_failure:
    case EngineErrorCode::transfer_failure:
        reason = "model execution or transfer failed";
        break;
    default:
        break;
    }
    std::fprintf(stderr, "Cannot %s %s (%s)\n", operation, path.string().c_str(), reason);
    std::exit(EXIT_FAILURE);
}
#endif

template<typename Engine>
GPT<float> train_model(const Engine& engine, Options& options) {
    std::optional<GPTCheckpoint<float>> state;
#ifdef NEURALFORGE_WITH_SAFETENSORS
    if (!options.resume_file.empty()) {
        auto loaded = load_gpt_checkpoint<float>(engine, options.resume_file);
        if (!loaded) {
            model_error("load GPT checkpoint", options.resume_file, loaded.error().code);
        }
        check(loaded->model.config().vocab_size == ByteTokenizer::vocab_size, "ByteTokenizer requires a vocabulary of 256 tokens");
        options.model = loaded->model.config();
        options.seed = loaded->progress.seed;
        state.emplace(std::move(*loaded));
    }
#endif
    std::uint64_t fingerprint = 0;
    const auto [training, validation] = load_data(options, fingerprint);
    if (state) {
        check(state->progress.data_fingerprint == fingerprint && state->progress.samples_per_epoch == training.size(),
              "Training corpus does not match the checkpoint");
        std::printf("resumed checkpoint %s  epoch %zu  step %zu\n", options.resume_file.string().c_str(),
                    state->progress.epoch, state->optimizer.step_count());
    } else {
        std::mt19937_64 init{options.seed};
        auto model = take(GPT<float>::create(engine, options.model, init), "Cannot create GPT. Check model dimensions.");
        const auto values = take(model.parameter_values(engine), "Cannot bind GPT parameters");
        auto optimizer = take(AdamW<float>::create_direct(engine, values, options.optimizer), "Cannot create AdamW");
        GPTTrainingProgress progress{.batch_size = options.batch_size, .seed = options.seed,
                                     .samples_per_epoch = training.size(), .data_fingerprint = fingerprint,
                                     .shuffle = std::mt19937_64{options.seed}};
        state.emplace(std::move(model), std::move(optimizer), std::move(progress));
    }
    auto& [model, optimizer, progress] = *state;
    const auto& config = model.config();
    const auto steps_per_epoch = 1 + (training.size() - 1) / progress.batch_size;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    check(options.epochs <= limit - progress.epoch && options.epochs <= (limit - optimizer.step_count()) / steps_per_epoch,
          "Epoch or step count would overflow");
    const auto total_epochs = progress.epoch + options.epochs;
    print_model(model, options);
    std::printf("data %s  train bytes %zu  val bytes %zu  block size %zu  batch size %zu  learning rate %.6g\n",
                options.file.string().c_str(), training.token_count(), validation.token_count(), config.block_size,
                progress.batch_size, optimizer.config().learning_rate);
    std::fflush(stdout);
    while (progress.epoch < total_epochs) {
        const auto before = optimizer.step_count();
        const auto start = std::chrono::steady_clock::now();
        const auto train = train_epoch(engine, model, optimizer, training, progress.batch_size, progress.shuffle);
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        check(optimizer.step_count() - before == steps_per_epoch, "Expected one AdamW update per batch");
        const auto val = evaluate(engine, model, validation, progress.batch_size);
        check(train.tokens == training.size() * config.block_size && val.tokens == validation.size() * config.block_size,
              "Incomplete GPT epoch");
        check(std::isfinite(train.weighted_loss) && std::isfinite(val.weighted_loss), "Non-finite GPT loss");
        ++progress.epoch;
        const auto tokens = static_cast<double>(train.tokens);
        std::printf("epoch %zu/%zu  step %zu  train tokens %zu  val tokens %zu  train loss %.6f  val loss %.6f  %.3f s  %.0f tokens/s\n",
                    progress.epoch, total_epochs, optimizer.step_count(), train.tokens, val.tokens,
                    train.weighted_loss / tokens, val.weighted_loss / static_cast<double>(val.tokens),
                    seconds, seconds > 0 ? tokens / seconds : 0.);
#ifdef NEURALFORGE_WITH_SAFETENSORS
        if (!options.checkpoint_file.empty()) {
            if (auto status = save_gpt_checkpoint(engine, *state, options.checkpoint_file); !status) {
                model_error("save GPT checkpoint", options.checkpoint_file, status.error().code);
            }
            std::printf("saved checkpoint %s  epoch %zu  step %zu\n", options.checkpoint_file.string().c_str(),
                        progress.epoch, optimizer.step_count());
        }
#endif
        std::fflush(stdout);
    }
    return std::move(model);
}

template<typename Engine>
void run(const Engine& engine, Options options) {
#ifdef NEURALFORGE_WITH_SAFETENSORS
    if (options.load_only) {
        const auto loaded = load_gpt<float>(engine, options.model_file);
        if (!loaded) {
            model_error("load GPT model", options.model_file, loaded.error().code);
        }
        check(loaded->config().vocab_size == ByteTokenizer::vocab_size, "ByteTokenizer requires a vocabulary of 256 tokens");
        print_model(*loaded, options);
        std::printf("loaded model %s  block size %zu\n", options.model_file.string().c_str(), loaded->config().block_size);
        generate_text(engine, *loaded, options);
        return;
    }
#endif
    const auto model = train_model(engine, options);
#ifdef NEURALFORGE_WITH_SAFETENSORS
    if (!options.model_file.empty()) {
        // 两个输出首次创建前，大小写不敏感的卷可能无法识别不同拼写指向同一文件。
        check(!same_file(options.model_file, options.checkpoint_file), "--save must not overwrite the checkpoint");
        if (auto status = save_gpt(engine, model, options.model_file); !status) {
            model_error("save GPT model", options.model_file, status.error().code);
        }
        std::printf("saved model %s\n", options.model_file.string().c_str());
    }
#endif
    if (!options.prompt.empty()) {
        generate_text(engine, model, options);
    }
}

} // namespace

int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    if (options.backend == BackendKind::cpu) {
        run(take(CpuEngine::create(options.threads), "Cannot create CPU engine or start worker threads"), options);
        return EXIT_SUCCESS;
    }
#ifdef NEURALFORGE_WITH_METAL
    const auto gpu = GpuEngine::create({BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::fputs("No default Metal device is available\n", stderr);
        return 77;
    }
    check(gpu.has_value(), "Cannot initialize Metal");
    run(*gpu, options);
#else
    std::fputs("--backend metal requires -DNEURALFORGE_ENABLE_METAL=ON\n", stderr);
    return EXIT_FAILURE;
#endif
}
