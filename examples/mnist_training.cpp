#include <neuralforge/data/mnist.h>

#include <array>
#include <charconv>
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

#include <neuralforge/core/shape.h>
#include <neuralforge/data/shuffle.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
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
    std::size_t epochs = 10;
    std::size_t batch_size = 64;
    bool load_only = false;
};

constexpr auto usage = "Usage: mnist_training [--data DIR] [--batch-size N] [--epochs N] [--save FILE | --load FILE]";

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
        if (arg == "--data") {
            options.directory = value;
        } else if (arg == "--batch-size") {
            options.batch_size = positive_integer(value);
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

TensorDataset<float, int> read_split(const CpuEngine& cpu, const Options& options, MnistSplit split) {
    auto data = load_mnist(cpu, options.directory, split);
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

Sequential<float> make_model(const CpuEngine& cpu, [[maybe_unused]] const Options& options) {
#ifdef NEURALFORGE_WITH_ONNX
    if (options.load_only && options.file.extension() == ".onnx") {
        return take(load_model<float>(cpu, options.file), "Failed to load ONNX model");
    }
#endif
    std::mt19937_64 init_rng{42};
    auto model = take(Sequential<float>::create(cpu, init_rng, LinearSpec{784, 128}, ReLU<float>{},
                      LinearSpec{128, 64}, ReLU<float>{}, LinearSpec{64, 10}), "Failed to create classifier");
#ifdef NEURALFORGE_WITH_SAFETENSORS
    if (options.load_only) {
        check(load_weights(cpu, model, options.file).has_value(), "Failed to load weights");
    }
#endif
    return model;
}

void train(const CpuEngine& cpu, const Sequential<float>& model, const TensorDataset<float, int>& data, const Options& options) {
    auto params = take(model.make_parameters(cpu), "Failed to create parameters");
    const auto sgd = take(SGD<float>::create(0.1f), "Failed to create SGD");
    const CrossEntropyLoss<float> loss;
    std::mt19937_64 shuffle_rng{5489};
    for (std::size_t epoch = 0; epoch < options.epochs; ++epoch) {
        double total_loss = 0;
        Accuracy<float> accuracy;
        auto update = [&](const Tensor<float>& x, const Tensor<int>& y) -> EngineResult<void> {
            for (auto& param : params) {
                if (auto status = param.zero_grad(cpu); !status) {
                    return status;
                }
            }
            const auto pass = take(model.forward_train(cpu, x), "Training forward failed");
            const auto mean = take(loss.forward(cpu, pass.output, y), "Cross entropy failed");
            check(std::isfinite(mean), "Non-finite training loss");
            // 每批的损失已按样本数平均，尾批按实际样本数计入整轮。
            total_loss += static_cast<double>(mean) * static_cast<double>(y.layout().shape().numel());
            if (auto status = accuracy.update(cpu, pass.output, y); !status) {
                return status;
            }
            const auto dy = take(loss.backward(cpu, pass.output, y), "Loss backward failed");
            const auto grad = take(model.backward(cpu, pass, dy), "Model backward failed");
            check(grad.dparams.size() == params.size(), "Unexpected parameter gradient count");
            for (std::size_t i = 0; i < params.size(); ++i) {
                if (auto status = params[i].accumulate_grad(cpu, grad.dparams[i]); !status) {
                    return status;
                }
            }
            for (auto& param : params) {
                if (auto status = sgd.step(cpu, param); !status) {
                    return status;
                }
            }
            return {};
        };
        check(for_each_shuffled_batch(cpu, data, options.batch_size, shuffle_rng, update).has_value(), "Training batch failed");
        check(accuracy.total() == data.size(), "Incomplete training epoch");
        std::printf("epoch %zu/%zu  train cross entropy %.6f  accuracy %.2f%%\n", epoch + 1, options.epochs,
                    total_loss / static_cast<double>(data.size()), 100 * take(accuracy.compute(), "Training accuracy failed"));
        std::fflush(stdout);
    }
}

void evaluate(const CpuEngine& cpu, const Sequential<float>& model, const TensorDataset<float, int>& data, std::size_t batch_size) {
    Accuracy<float> accuracy;
    auto counts = take(cpu.zeros<std::size_t>(take(Shape::create({10, 10}), "Invalid shape")), "Failed to create counts");
    auto predict = [&](const Tensor<float>& x, const Tensor<int>& y) -> EngineResult<void> {
        const auto scores = take(model.forward(cpu, x), "Inference failed, expected 784 input features");
        check(scores.layout().shape().dimensions()[0] == 10, "Expected 10 output classes");
        if (auto status = accuracy.update(cpu, scores, y); !status) {
            return status;
        }
        const auto batch = take(cpu.confusion_matrix(scores, y), "Confusion matrix failed");
        return cpu.add_inplace(counts, batch);
    };
    check(for_each_batch(cpu, data, batch_size, predict).has_value(), "Test batch failed");
    check(accuracy.total() == data.size(), "Incomplete test set");
    std::printf("test accuracy %.2f%%  correct %zu/%zu\n", 100 * take(accuracy.compute(), "Test accuracy failed"),
                accuracy.correct(), accuracy.total());
    std::array<std::size_t, 100> matrix{};
    check(cpu.read(counts, matrix).has_value(), "Failed to read confusion matrix");
    std::puts("test confusion matrix (rows true, columns predicted)");
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        std::printf("%5zu%c", matrix[i], i % 10 == 9 ? '\n' : ' ');
    }
}

} // namespace

int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    const auto cpu = take(CpuEngine::create(), "Failed to create CPU engine");
    const auto model = make_model(cpu, options);
    const auto test = read_split(cpu, options, MnistSplit::test);
    if (!options.load_only) {
        const auto training = read_split(cpu, options, MnistSplit::train);
        std::printf("MNIST train %zu  test %zu  batch size %zu\n", training.size(), test.size(), options.batch_size);
        std::fflush(stdout);
        train(cpu, model, training, options);
#ifdef NEURALFORGE_WITH_ONNX
        if (options.file.extension() == ".onnx") {
            check(save_model(cpu, model, options.file).has_value(), "Failed to save ONNX model");
        }
#endif
#ifdef NEURALFORGE_WITH_SAFETENSORS
        if (options.file.extension() == ".safetensors") {
            check(save_weights(cpu, model, options.file).has_value(), "Failed to save weights");
        }
#endif
    }
    evaluate(cpu, model, test, options.batch_size);
}
