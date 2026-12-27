#include <neuralforge/data/mnist.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <random>
#include <string_view>
#include <system_error>
#include <utility>

#include <neuralforge/core/device.h>
#include <neuralforge/data/shuffle.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#ifdef NEURALFORGE_WITH_METAL
#include <neuralforge/engine/gpu_engine.h>
#endif
#include <neuralforge/engine/tensor.h>
#ifdef NEURALFORGE_WITH_ONNX
#include <neuralforge/io/onnx.h>
#endif
#ifdef NEURALFORGE_WITH_SAFETENSORS
#include <neuralforge/io/safetensors.h>
#endif
#include <neuralforge/metrics/accuracy.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/optim/sgd.h>

namespace {
using namespace neuralforge;

struct Options {
    std::filesystem::path directory = "datasets/mnist";
    std::filesystem::path file;
    BackendKind backend = BackendKind::cpu;
    std::size_t epochs = 10;
    std::size_t batch_size = 64;
    std::size_t threads = 1;
    bool load_only = false;
};

constexpr auto usage = "Usage: mnist_training [--backend cpu|metal] [--threads N] [--data DIR] [--batch-size N] [--epochs N] [--save FILE | --load FILE]";

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, const char* operation) {
    check(result.has_value(), operation);
    return std::move(*result);
}

std::size_t positive_integer(std::string_view arg) {
    std::size_t value{};
    const auto end = arg.data() + arg.size();
    const auto result = std::from_chars(arg.data(), end, value);
    check(result.ec == std::errc{} && result.ptr == end && value > 0, "Expected a positive integer");
    return value;
}

Options parse_options(int argc, char** argv) {
    Options options;
    bool epochs_set = false;
    for (int i = 1; i < argc; i += 2) {
        const std::string_view arg{argv[i]};
        if (arg == "--help") {
            std::puts(usage);
            std::exit(EXIT_SUCCESS);
        }
        check(i + 1 < argc && *argv[i + 1] && !std::string_view{argv[i + 1]}.starts_with("--"), usage);
        const char* value = argv[i + 1];
        if (arg == "--backend") {
            const std::string_view name{value};
            check(name == "cpu" || name == "metal", "Expected --backend cpu or --backend metal");
            options.backend = name == "metal" ? BackendKind::metal : BackendKind::cpu;
        } else if (arg == "--data") {
            options.directory = value;
        } else if (arg == "--batch-size") {
            options.batch_size = positive_integer(value);
        } else if (arg == "--threads") {
            options.threads = positive_integer(value);
        } else if (arg == "--epochs") {
            options.epochs = positive_integer(value);
            epochs_set = true;
        } else if ((arg == "--save" || arg == "--load") && options.file.empty()) {
            options.file = value;
            options.load_only = arg == "--load";
        } else {
            check(false, usage);
        }
    }
    check(options.backend == BackendKind::cpu || options.threads == 1, "--threads requires --backend cpu");
    check(!options.load_only || !epochs_set, "--load evaluates a model without training");
    const auto extension = options.file.extension();
    check(options.file.empty() || extension == ".onnx" || extension == ".safetensors", "Expected .onnx or .safetensors");
#ifndef NEURALFORGE_WITH_ONNX
    check(extension != ".onnx", "ONNX support requires -DNEURALFORGE_ENABLE_ONNX=ON");
#endif
#ifndef NEURALFORGE_WITH_SAFETENSORS
    check(extension != ".safetensors", "Safetensors support requires -DNEURALFORGE_ENABLE_SAFETENSORS=ON");
#endif
    return options;
}

template<typename Engine>
TensorDataset<float, int> read_split(const Engine& engine, const Options& options, MnistSplit split) {
    auto data = load_mnist(engine, options.directory, split);
    if (!data) {
        const auto code = data.error().code;
        const char* reason = code == EngineErrorCode::io_error ? "check the uncompressed IDX files" :
                             code == EngineErrorCode::invalid_format ? "invalid IDX data" : "cannot create tensors";
        std::fprintf(stderr, "Failed to load MNIST %s from %s (%s)\n",
                     split == MnistSplit::train ? "train" : "test", options.directory.string().c_str(), reason);
        std::exit(EXIT_FAILURE);
    }
    return std::move(*data);
}

template<typename Engine>
Sequential<float> make_model(const Engine& engine, [[maybe_unused]] const Options& options) {
#ifdef NEURALFORGE_WITH_ONNX
    if (options.load_only && options.file.extension() == ".onnx") {
        return take(load_model<float>(engine, options.file), "Failed to load ONNX model");
    }
#endif
    std::mt19937_64 init_rng{42};
    auto model = take(Sequential<float>::create(engine, init_rng, LinearSpec{784, 128}, ReLU<float>{},
                      LinearSpec{128, 64}, ReLU<float>{}, LinearSpec{64, 10}), "Failed to create classifier");
#ifdef NEURALFORGE_WITH_SAFETENSORS
    if (options.load_only) {
        check(load_weights(engine, model, options.file).has_value(), "Failed to load weights");
    }
#endif
    return model;
}

template<typename Engine, typename Fn>
EngineResult<void> run_commands(const Engine& engine, Fn fn) {
    if constexpr (requires { engine.with_command_batch(fn); }) {
        return engine.with_command_batch(fn);
    } else {
        return fn();
    }
}

template<typename Engine>
void train(const Engine& engine, const Sequential<float>& model, const TensorDataset<float, int>& data, const Options& options) {
    auto params = take(model.make_parameters(engine), "Failed to create parameters");
    const auto sgd = take(SGD<float>::create(0.1f), "Failed to create SGD");
    const CrossEntropyLoss<float> loss;
    std::mt19937_64 shuffle_rng{5489};
    for (std::size_t epoch = 0; epoch < options.epochs; ++epoch) {
        auto train_batches = [&](auto loss_gradient) {
            auto update = [&](const Tensor<float>& x, const Tensor<int>& y) -> EngineResult<void> {
                const auto pass = model.forward_train(engine, x);
                if (!pass) {
                    return std::unexpected(pass.error());
                }
                const auto dy = loss_gradient(pass->output, y);
                if (!dy) {
                    return std::unexpected(dy.error());
                }
                const auto gradients = model.backward_parameters(engine, *pass, *dy);
                if (!gradients) {
                    return std::unexpected(gradients.error());
                }
                check(gradients->size() == params.size(), "Unexpected parameter gradient count");
                // 延迟读取指标不影响 SGD 的更新频率，每一批仍独立更新。
                for (std::size_t i = 0; i < params.size(); ++i) {
                    if (auto status = sgd.step(engine, params[i], (*gradients)[i]); !status) {
                        return status;
                    }
                }
                return {};
            };
            return for_each_shuffled_batch(engine, data, options.batch_size, shuffle_rng, update);
        };
        double total_loss = 0;
        double accuracy = 0;
        const auto start = std::chrono::steady_clock::now();
        if constexpr (requires {
            loss.backward_deferred(engine, data.inputs(), data.targets());
            engine.with_deferred_metrics([]() -> EngineResult<void> { return {}; });
        }) {
            const auto metrics = take(engine.with_deferred_metrics([&] {
                return train_batches([&](const auto& scores, const auto& labels) {
                    return loss.backward_deferred(engine, scores, labels);
                });
            }), "Training failed during deferred validation or execution");
            check(metrics.total == data.size(), "Incomplete training epoch");
            total_loss = metrics.weighted_loss;
            accuracy = static_cast<double>(metrics.correct) / static_cast<double>(metrics.total);
        } else {
            Accuracy<float> metric;
            const auto status = train_batches([&](const auto& scores, const auto& labels) -> EngineResult<Tensor<float>> {
                auto batch = loss.forward_backward(engine, scores, labels);
                if (!batch) {
                    return std::unexpected(batch.error());
                }
                check(std::isfinite(batch->loss), "Non-finite training loss");
                total_loss += static_cast<double>(batch->loss) * static_cast<double>(labels.layout().shape().numel());
                if (auto counted = metric.update(*batch); !counted) {
                    return std::unexpected(counted.error());
                }
                return std::move(batch->gradient);
            });
            check(status.has_value(), "Training batch failed");
            check(metric.total() == data.size(), "Incomplete training epoch");
            accuracy = take(metric.compute(), "Training accuracy failed");
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double samples = static_cast<double>(data.size());
        std::printf("epoch %zu/%zu  train cross entropy %.6f  accuracy %.2f%%  %.3f s  %.0f samples/s\n",
                    epoch + 1, options.epochs, total_loss / samples, 100 * accuracy,
                    seconds, seconds > 0 ? samples / seconds : 0.);
        std::fflush(stdout);
    }
}

template<typename Engine>
void evaluate(const Engine& engine, const Sequential<float>& model, const TensorDataset<float, int>& data, std::size_t batch_size) {
    std::array<std::size_t, 100> matrix{};
    auto predict = [&](const Tensor<float>& x, const Tensor<int>& y) -> EngineResult<void> {
        const auto scores = take(model.forward(engine, x), "Inference failed, expected 784 input features");
        check(scores.layout().shape().dimensions()[0] == 10, "Expected 10 output classes");
        const auto batch = take(engine.confusion_matrix(scores, y), "Confusion matrix failed");
        std::array<std::size_t, 100> counts{};
        if (auto status = engine.read(batch, counts); !status) {
            return status;
        }
        for (std::size_t i = 0; i < counts.size(); ++i) {
            matrix[i] += counts[i];
        }
        return {};
    };
    const auto status = run_commands(engine, [&] { return for_each_batch(engine, data, batch_size, predict); });
    check(status.has_value(), "Test batch failed");

    // 每批只读回 100 个计数。对角线之和就是正确数，无需再次执行分类。
    std::size_t total = 0;
    std::size_t correct = 0;
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        total += matrix[i];
        if (i / 10 == i % 10) {
            correct += matrix[i];
        }
    }
    check(total != 0 && total == data.size(), "Incomplete test set");
    const double accuracy = static_cast<double>(correct) / static_cast<double>(total);
    std::printf("test accuracy %.2f%%  correct %zu/%zu\n", 100 * accuracy, correct, total);
    std::puts("test confusion matrix (rows true, columns predicted)");
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        std::printf("%5zu%c", matrix[i], i % 10 == 9 ? '\n' : ' ');
    }
}

template<typename Engine>
void run(const Engine& engine, const Options& options) {
    const auto model = make_model(engine, options);
    const auto test = read_split(engine, options, MnistSplit::test);
    if (!options.load_only) {
        const auto training = read_split(engine, options, MnistSplit::train);
        std::printf("MNIST train %zu  test %zu  batch size %zu\n", training.size(), test.size(), options.batch_size);
        std::fflush(stdout);
        train(engine, model, training, options);
#ifdef NEURALFORGE_WITH_ONNX
        if (options.file.extension() == ".onnx") {
            check(save_model(engine, model, options.file).has_value(), "Failed to save ONNX model");
        }
#endif
#ifdef NEURALFORGE_WITH_SAFETENSORS
        if (options.file.extension() == ".safetensors") {
            check(save_weights(engine, model, options.file).has_value(), "Failed to save weights");
        }
#endif
    }
    evaluate(engine, model, test, options.batch_size);
}

} // namespace

int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    if (options.backend == BackendKind::cpu) {
        run(take(CpuEngine::create(options.threads), "Failed to create CPU engine or start worker threads"), options);
        return EXIT_SUCCESS;
    }
#ifdef NEURALFORGE_WITH_METAL
    const auto gpu = GpuEngine::create({BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::fputs("No default Metal device is available\n", stderr);
        return EXIT_FAILURE;
    }
    check(gpu.has_value(), "Failed to initialize Metal");
    std::puts("MNIST backend metal");
    run(*gpu, options);
#else
    std::fputs("--backend metal requires -DNEURALFORGE_ENABLE_METAL=ON\n", stderr);
    return EXIT_FAILURE;
#endif
}
