#include <neuralforge/model/sequential.h>

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <optional>
#include <random>
#include <string_view>
#include <system_error>
#include <utility>

#include <neuralforge/core/shape.h>
#include <neuralforge/data/batch.h>
#include <neuralforge/data/shuffle.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#ifdef NEURALFORGE_WITH_SAFETENSORS
#include <neuralforge/io/safetensors.h>
#endif
#ifdef NEURALFORGE_WITH_ONNX
#include <neuralforge/io/onnx.h>
#endif
#include <neuralforge/nn/mse_loss.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/optim/sgd.h>

namespace {

void check(bool ok, const char* operation) {
    if (!ok) {
        std::fprintf(stderr, "Failed at %s\n", operation);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, const char* operation) {
    check(result.has_value(), operation);
    return std::move(*result);
}

neuralforge::Shape matrix(std::size_t rows, std::size_t cols) {
    return take(neuralforge::Shape::create({rows, cols}), "matrix shape");
}

template<typename UInt>
UInt parse_unsigned(std::string_view arg, const char* message) {
    UInt value{};
    const auto end = arg.data() + arg.size();
    const auto parsed = std::from_chars(arg.data(), end, value);
    check(parsed.ec == std::errc{} && parsed.ptr == end, message);
    return value;
}

} // namespace

int main(int argc, char** argv) {
    using namespace neuralforge;
    constexpr auto reference_seed = std::mt19937_64::default_seed;
    // 每列一个样本，依次为 (0,0)、(0,1)、(1,0)、(1,1)。
    constexpr std::array inputs{0., 0., 1., 1.,
                                0., 1., 0., 1.};
    constexpr std::array labels{0., 1., 1., 0.};

    constexpr auto usage = "usage: xor_training [seed [batch_size]] [--shuffle seed] [--save file] | --load file";
    const bool load_only = argc > 1 && std::string_view{argv[1]} == "--load";
    check(!load_only || argc == 3, usage);
    std::filesystem::path file;
    if (load_only) {
        file = argv[2];
    }
    auto seed = reference_seed;
    auto batch_size = labels.size();
    std::optional<std::mt19937_64::result_type> shuffle_seed;
    if (!load_only) {
        int i = 1;
        if (i < argc && !std::string_view{argv[i]}.starts_with("--")) {
            seed = parse_unsigned<std::mt19937_64::result_type>(argv[i++], "seed must be an unsigned integer");
        }
        if (i < argc && !std::string_view{argv[i]}.starts_with("--")) {
            batch_size = parse_unsigned<std::size_t>(argv[i++], "batch size must be a positive integer");
            check(batch_size > 0, "batch size must be positive");
        }
        for (; i < argc; i += 2) {
            const std::string_view option{argv[i]};
            if (option == "--shuffle" && !shuffle_seed) {
                check(i + 1 < argc, "missing seed after --shuffle");
                shuffle_seed = parse_unsigned<std::mt19937_64::result_type>(argv[i + 1], "shuffle seed must be an unsigned integer");
            } else if (option == "--save" && file.empty()) {
                check(i + 1 < argc && *argv[i + 1] && !std::string_view{argv[i + 1]}.starts_with("--"), "missing file after --save");
                file = argv[i + 1];
            } else {
                check(false, usage);
            }
        }
        std::printf("seed %llu\nbatch size %zu\n", static_cast<unsigned long long>(seed), batch_size);
    }

    const bool onnx = file.extension() == ".onnx";
    check((file.empty() && !load_only) || onnx || file.extension() == ".safetensors" ||
          (load_only && file.extension() == ".nfw"), "expected .safetensors or .onnx (.nfw is read-only)");
#ifndef NEURALFORGE_WITH_ONNX
    check(!onnx, "ONNX support requires -DNEURALFORGE_ENABLE_ONNX=ON");
#endif
#ifndef NEURALFORGE_WITH_SAFETENSORS
    check(file.empty() || onnx, "Safetensors and NFW support requires -DNEURALFORGE_ENABLE_SAFETENSORS=ON");
#endif

    // 初始化与样本排序使用独立随机流。打乱用的生成器跨轮次复用。
    std::optional<std::mt19937_64> shuffle_rng;
    if (shuffle_seed) {
        shuffle_rng.emplace(*shuffle_seed);
        std::printf("shuffle seed %llu\n", static_cast<unsigned long long>(*shuffle_seed));
    }

    const auto cpu = take(CpuEngine::create(), "CpuEngine");
    const auto x = take(cpu.from_host<double>(matrix(2, 4), inputs), "input");
    const auto target = take(cpu.from_host<double>(matrix(1, 4), labels), "target");
    const auto dataset = take(TensorDataset<double>::create(cpu, x, target), "dataset");

    auto create_model = [&]() -> EngineResult<Sequential<double>> {
#ifdef NEURALFORGE_WITH_ONNX
        if (load_only && onnx) {
            return load_model<double>(cpu, file);
        }
#endif
        std::mt19937_64 init_rng{seed};
        return Sequential<double>::create(cpu, init_rng, LinearSpec{2, 4}, ReLU<double>{}, LinearSpec{4, 1});
    };
    auto model = take(create_model(), load_only && onnx ? "load ONNX model" : "Sequential");
    const MSELoss<double> mse;
    const bool full_batch = batch_size >= dataset.size();
    auto evaluate = [&](std::size_t updates) {
        const auto pred = take(model.forward(cpu, dataset.inputs()), "inference");
        const auto final_loss = take(mse.forward(cpu, pred, dataset.targets()), "final MSE");
        if (!load_only) {
            std::printf("step %3zu  ", updates);
        }
        std::printf("MSE %.12g\n", final_loss);
        std::array<double, 4> output{};
        check(cpu.read(pred, output).has_value(), "read predictions");
        std::size_t correct = 0;
        for (std::size_t i = 0; i < labels.size(); ++i) {
            std::printf("%.0f XOR %.0f   %.8f   target %.0f\n",
                        inputs[i], inputs[i + labels.size()], output[i], labels[i]);
            if ((output[i] >= 0.5) == (labels[i] == 1.)) {
                ++correct;
            }
        }
        std::printf("correct %zu/%zu\n", correct, labels.size());
        check(std::isfinite(final_loss), "finite final loss");
        if (!load_only && !shuffle_rng && seed == reference_seed && (full_batch || batch_size == 2)) {
            check(correct == labels.size() && final_loss < 1e-8, "XOR convergence");
        }
    };

    // 仅推理时不创建梯度和优化器。
    if (load_only) {
#ifdef NEURALFORGE_WITH_SAFETENSORS
        if (!onnx) {
            check(load_weights(cpu, model, file).has_value(), "load weights");
        }
#endif
        evaluate(0);
        return 0;
    }

    auto params = take(model.make_parameters(cpu), "parameters");
    const auto sgd = take(SGD<double>::create(0.25), "SGD");
    constexpr std::size_t epochs = 200;
    std::size_t updates = 0;
    auto train_batch = [&](const Tensor<double>& xb, const Tensor<double>& yb) -> EngineResult<void> {
        for (auto& param : params) {
            if (auto status = param.zero_grad(cpu); !status) {
                return status;
            }
        }

        auto pass = model.forward_train(cpu, xb);
        if (!pass) {
            return std::unexpected(pass.error());
        }
        auto dy = mse.backward(cpu, pass->output, yb);
        if (!dy) {
            return std::unexpected(dy.error());
        }
        auto g = model.backward(cpu, *pass, *dy);
        if (!g) {
            return std::unexpected(g.error());
        }
        check(g->dparams.size() == params.size(), "parameter gradient count");
        for (std::size_t i = 0; i < params.size(); ++i) {
            if (auto status = params[i].accumulate_grad(cpu, g->dparams[i]); !status) {
                return status;
            }
        }

        // 完整反传后，再原地更新模型共享的参数。
        for (auto& param : params) {
            if (auto status = sgd.step(cpu, param); !status) {
                return status;
            }
        }
        if (!shuffle_rng && seed == reference_seed && full_batch && updates == 0) {
            std::array<double, 8> dw{}, weight{};
            const auto& w1 = params.front();
            check(cpu.read(w1.grad(), dw) && cpu.read(w1.value(), weight), "read first update");
            check(std::abs(dw[0] + 0.00306292395259913) < 1e-12, "first weight gradient");
            check(std::abs(weight[0] + 0.004540612407181) < 1e-12, "first SGD update");
        }
        ++updates;
        return {};
    };

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        // 仅在轮次边界用同一组权重评估整个数据集，避免尾批影响损失统计。
        if (epoch % 50 == 0) {
            const auto pred = take(model.forward(cpu, dataset.inputs()), "evaluation");
            const auto loss = take(mse.forward(cpu, pred, dataset.targets()), "MSE forward");
            if (seed == reference_seed && epoch == 0) {
                check(std::abs(loss - 0.729250805824016) < 1e-12, "initial MSE");
            }
            std::printf("step %3zu  MSE %.12g\n", updates, loss);
        }
        const auto status = shuffle_rng
            ? for_each_shuffled_batch(cpu, dataset, batch_size, *shuffle_rng, train_batch)
            : for_each_batch(cpu, dataset, batch_size, train_batch);
        check(status.has_value(), "train epoch");
    }
    const auto batches_per_epoch = dataset.size() / batch_size + (dataset.size() % batch_size != 0);
    check(updates == epochs * batches_per_epoch, "one update per batch");

    evaluate(updates);
#ifdef NEURALFORGE_WITH_ONNX
    if (onnx) {
        check(save_model(cpu, model, file).has_value(), "save ONNX model");
        std::printf("saved model %s\n", file.string().c_str());
        return 0;
    }
#endif
#ifdef NEURALFORGE_WITH_SAFETENSORS
    if (!file.empty()) {
        check(save_weights(cpu, model, file).has_value(), "save weights");
        std::printf("saved weights %s\n", file.string().c_str());
    }
#endif
}
