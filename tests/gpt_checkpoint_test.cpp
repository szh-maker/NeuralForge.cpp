#include <neuralforge/io/gpt_checkpoint.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#ifdef NEURALFORGE_WITH_METAL
#include <neuralforge/core/device.h>
#include <neuralforge/engine/gpu_engine.h>
#endif
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/gpt_safetensors.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/optim/adamw.h>
#include <neuralforge/training/gpt_state.h>

#include "attention_test_support.h"

namespace {

using namespace attention_test_support;
using namespace neuralforge;
namespace fs = std::filesystem;

struct TestDirectory {
    fs::path path = "gpt_checkpoint_test_" + std::to_string(std::random_device{}());
    TestDirectory() { check(fs::create_directory(path), "create test directory"); }
    ~TestDirectory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

template<typename T, typename Engine>
GPTCheckpoint<T> initial(const Engine& engine, bool tied) {
    std::mt19937_64 rng{19};
    auto model = take(GPT<T>::create(engine, {7, 3, 1, 2, 4, 9, tied}, rng));
    const auto params = take(model.make_parameters(engine));
    const AdamWConfig config{.learning_rate = 0.000123456789, .beta1 = .81, .beta2 = .977, .epsilon = 2.3e-9,
                             .weight_decay = .045, .fuse_parameters = true};
    auto optimizer = take(AdamW<T>::create(engine, params, config, std::array<std::size_t, 2>{1, 3}));
    return {std::move(model), std::move(optimizer), {.batch_size = 2, .seed = 42, .samples_per_epoch = 3,
            .data_fingerprint = 123, .shuffle = std::mt19937_64{42}}};
}

template<typename Engine, typename T>
void advance(const Engine& engine, GPTCheckpoint<T>& state) {
    const auto weights = take(state.model.parameter_values(engine));
    for (int batch = 0; batch < 2; ++batch) {
        std::vector<Tensor<T>> gradients;
        for (const auto& weight : weights) {
            const auto value = static_cast<float>(state.progress.shuffle() % 29) / 32.f - .5f;
            gradients.push_back(take(engine.template generate<T>(weight.layout().shape(), [value] { return T{value}; })));
        }
        check(state.optimizer.step(engine, gradients).has_value(), "step checkpoint optimizer");
    }
    ++state.progress.epoch;
}

template<typename Engine, typename T>
void compare(const Engine& engine, const GPTCheckpoint<T>& expected, const GPTCheckpoint<T>& actual) {
    const auto left = take(expected.model.parameter_values(engine));
    const auto right = take(actual.model.parameter_values(engine));
    check(left.size() == right.size(), "restored parameter count");
    for (std::size_t i = 0; i < left.size(); ++i) {
        check(read(engine, left[i]) == read(engine, right[i]), "identical parameter values");
    }
    const auto a = take(expected.optimizer.state(engine, left));
    const auto b = take(actual.optimizer.state(engine, right));
    check(a.no_decay == b.no_decay && a.step == b.step && a.moments == b.moments, "identical moments and step");
    check(a.config.learning_rate == b.config.learning_rate && a.config.beta1 == b.config.beta1 &&
          a.config.beta2 == b.config.beta2 && a.config.epsilon == b.config.epsilon &&
          a.config.weight_decay == b.config.weight_decay && a.config.fuse_parameters == b.config.fuse_parameters,
          "lossless optimizer configuration");
    const auto& p = actual.progress;
    check(p.epoch == expected.progress.epoch && p.shuffle == expected.progress.shuffle && p.seed == 42 &&
          p.batch_size == 2 && p.samples_per_epoch == 3 && p.data_fingerprint == 123, "restored progress");
}

template<typename T, typename Engine>
void test_resume(const Engine& engine, const fs::path& path, bool tied) {
    auto state = initial<T>(engine, tied);
    advance(engine, state);
    check(save_gpt_checkpoint(engine, state, path).has_value(), "save after one epoch");
    auto loaded = take(load_gpt_checkpoint<T>(engine, path));
    const auto missing = loaded.optimizer.step(engine);
    check(!missing && missing.error().code == EngineErrorCode::invalid_argument, "resumed GPT requires explicit gradients");
    compare(engine, state, loaded);
    advance(engine, state);
    advance(engine, loaded);
    compare(engine, state, loaded);
}

void test_shuffle_state() {
    namespace st = neuralforge::detail::safetensors;
    // 直接检查写入前的文本，避免依靠标准库从非法状态构造随机引擎。
    constexpr auto words = std::mt19937_64::state_size;
    std::string zeros{"0"};
    for (std::size_t i = 1; i < words; ++i) {
        zeros += " 0";
    }
    const auto cursor = " " + std::to_string(words);
    check(!st::valid_shuffle_state(zeros) && !st::valid_shuffle_state(zeros + cursor),
          "reject zero shuffle state with or without a nonzero cursor");
    zeros.back() = '1';
    check(st::valid_shuffle_state(zeros) && st::valid_shuffle_state(zeros + cursor) &&
          !st::valid_shuffle_state(zeros + " " + std::to_string(words + 1)), "check shuffle cursor bounds");
}

std::string read_checkpoint(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    check(in.good(), "open saved checkpoint");
    return {std::istreambuf_iterator<char>{in}, {}};
}

void test_errors(const CpuEngine& engine, const fs::path& path) {
    auto state = initial<float>(engine, true);
    advance(engine, state);
    check(save_gpt(engine, state.model, path) && !load_gpt_checkpoint<float>(engine, path), "inference file cannot resume");
    check(save_gpt_checkpoint(engine, state, path) && !load_gpt<float>(engine, path), "checkpoint requires resume");
    check(!load_gpt_checkpoint<double>(engine, path), "wrong dtype");
    const auto bytes = read_checkpoint(path);
    ++state.progress.epoch;
    check(!save_gpt_checkpoint(engine, state, path) && read_checkpoint(path) == bytes,
          "invalid progress preserves the previous checkpoint byte for byte");
    --state.progress.epoch;
    auto weights = take(state.model.parameter_values(engine));
    auto table = read(engine, weights.front());
    table[0] = std::numeric_limits<float>::infinity();
    check(engine.write(weights.front(), table) && !save_gpt_checkpoint(engine, state, path) &&
          !fs::exists(path.string() + ".tmp") && load_gpt_checkpoint<float>(engine, path),
          "invalid training weights preserve the last checkpoint and release the temporary file");
    auto other = initial<float>(engine, true);
    state.model = std::move(other.model);
    check(!save_gpt_checkpoint(engine, state, path) && load_gpt_checkpoint<float>(engine, path),
          "reject another model's optimizer and preserve previous file");

    check(read_checkpoint(path) == bytes, "failed saves preserve the checkpoint byte for byte");
    // 不改变文件长度和数据区偏移，仅损坏一项元数据或张量名称。
    const auto reject = [&](std::string_view before, std::string_view after) {
        auto changed = bytes;
        const auto at = changed.find(before);
        check(at != std::string::npos && before.size() == after.size(), "fixture field");
        changed.replace(at, before.size(), after);
        std::ofstream out(path, std::ios::binary);
        out.write(changed.data(), static_cast<std::streamsize>(changed.size()));
        out.close();
        check(out.good() && !load_gpt_checkpoint<float>(engine, path), "reject malformed checkpoint");
    };
    reject(R"("neuralforge.checkpoint":"1")", R"("neuralforge.checkpoint":"2")");
    reject(R"("adamw.step":"2")", R"("adamw.step":"3")");
    reject(R"("batch_size":"2")", R"("batch_size":"0")");
    reject(R"("adamw.beta1":"0.81")", R"("adamw.beta1":"1.00")");
    reject(R"("adamw.no_decay":"0)", R"("adamw.no_decay":"x)");
    const std::string shuffle = R"("shuffle_mt19937_64":")";
    const auto pos = bytes.find(shuffle);
    check(pos != std::string::npos, "shuffle state in header");
    reject(bytes.substr(pos, shuffle.size() + 1), shuffle + "x");
    const auto original = neuralforge::detail::safetensors::shuffle_state(state.progress.shuffle);
    auto zeros = original;
    for (auto& ch : zeros) {
        if (ch != ' ') {
            ch = '0';
        }
    }
    reject(original, zeros);
    reject("adamw.exp_avg_sq.transformer.wte", "adamw.exp_avg_sq.transformer.bad");

    // 此模型的参数、一阶矩与二阶矩是三个等长的 F32 区段。逐一注入 NaN。
    const auto group_bytes = state.model.parameter_count() * sizeof(float);
    for (std::size_t i = 1; i <= 3; ++i) {
        auto damaged = bytes;
        damaged.replace(bytes.size() - i * group_bytes, sizeof(float), sizeof(float), static_cast<char>(0xff));
        std::ofstream out(path, std::ios::binary);
        out.write(damaged.data(), static_cast<std::streamsize>(damaged.size()));
        out.close();
        check(out.good() && !load_gpt_checkpoint<float>(engine, path), "reject non-finite checkpoint payload");
    }
}

} // namespace

int main(int argc, char** argv) {
    static const TestDirectory dir;
    const auto path = dir.path / "state.safetensors";
    if (argc == 2 && std::string_view{argv[1]} == "--metal") {
#ifdef NEURALFORGE_WITH_METAL
        const auto gpu = GpuEngine::create({BackendKind::metal, 0});
        if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
            std::puts("SKIP: No default Metal device is available");
            return 77;
        }
        check(gpu.has_value(), "create Metal engine");
        test_resume<float>(*gpu, path, true);
        return 0;
#else
        return 77;
#endif
    }
    check(argc == 1, "unexpected argument");
    const auto cpu = take(CpuEngine::create());
    test_shuffle_state();
    test_resume<f16>(cpu, path, true);
    test_resume<float>(cpu, path, false);
    test_resume<double>(cpu, path, true);
    test_errors(cpu, path);
}
