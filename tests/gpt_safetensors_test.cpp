#include <neuralforge/io/gpt_safetensors.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <string_view>
#include <system_error>

#include <nlohmann/json.hpp>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#ifdef NEURALFORGE_WITH_METAL
#include <neuralforge/core/device.h>
#include <neuralforge/engine/gpu_engine.h>
#endif
#include <neuralforge/model/gpt.h>
#include <neuralforge/model/gpt_config.h>
#include <neuralforge/nn/initializer.h>

#include "attention_test_support.h"

namespace {

using namespace attention_test_support;
using namespace neuralforge;
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Code = EngineErrorCode;

struct TestDirectory {
    fs::path path = "gpt_safetensors_test_" + std::to_string(std::random_device{}());

    TestDirectory() { check(fs::create_directory(path), "create test directory"); }
    ~TestDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

template<typename T, typename Engine>
void test_round_trip(const CpuEngine& cpu, const Engine& engine, const fs::path& path, bool tied) {
    const GPTConfig config{.vocab_size = 7, .block_size = 5, .num_layers = 2, .num_heads = 2,
                           .embed_dim = 4, .hidden_dim = 9, .tie_weights = tied};
    std::mt19937_64 rng{71};
    const auto source = take(GPT<T>::create(cpu, config, rng));
    auto original = take(source.parameter_values(cpu));
    // 避免全零偏置漏存时被模型的默认值掩盖。
    check(cpu.write(original[3], std::array<T, 4>{T{.25f}, T{-.5f}, T{.75f}, T{.5f}}).has_value(), "modify LayerNorm bias");
    const auto initial = default_initializer_rng();
    check(save_gpt(cpu, source, path).has_value(), "save GPT");
    const auto loaded = take(load_gpt<T>(engine, path));
    check(initial == default_initializer_rng(), "loading leaves the default initializer RNG unchanged");
    const auto& c = loaded.config();
    check(c.vocab_size == 7 && c.block_size == 5 && c.num_layers == 2 && c.num_heads == 2 && c.embed_dim == 4 &&
          c.hidden_dim == 9 && c.tie_weights == tied && loaded.parameter_count() == source.parameter_count(), "restore GPT configuration");
    auto restored = take(loaded.parameter_values(engine));
    check(restored.size() == original.size() && restored.size() == (tied ? 28u : 29u), "one tensor per independent parameter");
    for (std::size_t i = 0; i < original.size(); ++i) {
        check(original[i].layout().shape() == restored[i].layout().shape() &&
              read(cpu, original[i]) == read(engine, restored[i]), "restore all weights exactly");
    }

    constexpr std::array<std::size_t, 3> prompt{0, 2, 1};
    const auto ids = take(engine.template from_host<std::size_t>(shape({1, 3}), prompt));
    const auto inputs = take(cpu.from_host<std::size_t>(shape({1, 3}), prompt));
    const auto expected = read(cpu, take(source.forward(cpu, inputs)));
    const auto output = read(engine, take(loaded.forward(engine, ids)));
    if constexpr (std::same_as<Engine, CpuEngine>) {
        check(expected == output, "identical CPU logits");
    } else {
        check(expected.size() == output.size(), "cross-backend logits size");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            check(std::abs(expected[i] - output[i]) < 5e-5, "CPU to Metal logits");
        }
        check(save_gpt(engine, loaded, path).has_value(), "save from Metal");
        const auto back = take(load_gpt<T>(cpu, path));
        check(expected == read(cpu, take(back.forward(cpu, inputs))), "Metal to CPU logits");
    }

    // 提示中没有 ID 6。清零该行只应影响共享模式下的输出投影。
    auto words = read(engine, restored.front());
    std::fill(words.end() - 4, words.end(), T{});
    check(engine.write(restored.front(), words).has_value(), "edit restored embedding");
    const auto edited = read(engine, take(loaded.forward(engine, ids)));
    check(output[6] != T{} && edited[6] == (tied ? T{} : output[6]), "restore weight tying");
}

void test_format(const CpuEngine& cpu, const fs::path& path) {
    std::mt19937_64 rng{11};
    const auto model = take(GPT<float>::create(cpu, {7, 5, 1, 2, 4}, rng));
    const auto bad_path = path.parent_path() / "gpt.bin";
    const auto invalid = save_gpt(cpu, model, bad_path);
    check(!invalid && invalid.error().code == Code::invalid_argument && !fs::exists(bad_path), "reject wrong extension");
    check(save_gpt(cpu, model, path).has_value(), "save format fixture");
    const auto mismatch = save_gpt(take(CpuEngine::create()), model, path);
    check(!mismatch && mismatch.error().code == Code::device_mismatch && load_gpt<float>(cpu, path),
          "failed save preserves the original model");
    const auto wrong_type = load_gpt<double>(cpu, path);
    check(!wrong_type && wrong_type.error().code == Code::type_mismatch, "reject implicit dtype conversion");

    std::ifstream in(path, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>{in}, {}};
    in.close();
    check(bytes.size() >= 8, "length prefix");
    std::uint64_t length = 0;
    for (unsigned i = 0; i < 8; ++i) {
        length |= std::uint64_t{static_cast<unsigned char>(bytes[i])} << (8 * i);
    }
    check(length <= bytes.size() - 8 && bytes.size() - 8 - length == model.parameter_count() * sizeof(float), "exact payload size");
    const auto header = Json::parse(bytes.substr(8, length));
    const auto& meta = header.at("__metadata__");
    check(meta.at("format") == "pt" && meta.at("neuralforge.model") == "gpt" && meta.at("neuralforge.version") == "1" &&
          meta.at("hidden_dim") == "16" && meta.at("tie_weights") == "true", "string metadata and resolved hidden dimension");
    check(!header.contains("lm_head.weight") && header.at("transformer.wte.weight").at("shape") == Json::array({7, 4}) &&
          header.at("transformer.h.0.attn.c_attn.weight").at("shape") == Json::array({12, 4}) &&
          header.at("transformer.h.0.mlp.c_fc.bias").at("shape") == Json::array({16}) &&
          header.at("transformer.ln_f.weight").at("shape") == Json::array({4}), "matrix and vector shapes");
    fs::resize_file(path, bytes.size() - 1);
    check(!load_gpt<float>(cpu, path), "reject truncated payload");

    const auto malformed = [&](auto change) {
        auto copy = header;
        change(copy);
        auto text = copy.dump();
        text.append((8 - text.size() % 8) % 8, ' ');
        std::ofstream out(path, std::ios::binary);
        for (unsigned i = 0; i < 8; ++i) {
            out.put(static_cast<char>(static_cast<std::uint64_t>(text.size()) >> (8 * i)));
        }
        out << text << bytes.substr(8 + length);
        out.close();
        check(out.good(), "write malformed fixture");
        const auto result = load_gpt<float>(cpu, path);
        check(!result && result.error().code != Code::allocation_failure, "reject malformed file before model allocation");
        return result.error().code;
    };
    check(malformed([](Json& h) { h["__metadata__"]["neuralforge.version"] = "2"; }) == Code::unsupported_version,
          "reject unknown version");
    malformed([](Json& h) { h.erase("__metadata__"); });
    malformed([](Json& h) { h["__metadata__"]["neuralforge.model"] = "other"; });
    malformed([](Json& h) { h["__metadata__"].erase("num_heads"); });
    malformed([](Json& h) { h["__metadata__"]["num_heads"] = "3"; });
    malformed([](Json& h) { h["__metadata__"]["embed_dim"] = "4x"; });
    malformed([](Json& h) { h["__metadata__"]["tie_weights"] = "yes"; });
    malformed([](Json& h) { h["__metadata__"]["tie_weights"] = "false"; });
    malformed([](Json& h) { h["__metadata__"]["num_layers"] = "18446744073709551615"; });
    malformed([](Json& h) { h["__metadata__"]["vocab_size"] = "1000000000"; });
    malformed([](Json& h) { h["transformer.wte.weight"]["shape"] = {4, 7}; });
}

} // namespace

int main(int argc, char** argv) {
    static const TestDirectory dir;
    const auto cpu = take(CpuEngine::create());
    const auto path = dir.path / "model.safetensors";
    if (argc == 2 && std::string_view{argv[1]} == "--metal") {
#ifdef NEURALFORGE_WITH_METAL
        const auto gpu = GpuEngine::create({BackendKind::metal, 0});
        if (!gpu && gpu.error().code == Code::backend_unavailable) {
            std::puts("SKIP: No default Metal device is available");
            return 77;
        }
        check(gpu.has_value(), "create Metal engine");
        test_round_trip<float>(cpu, *gpu, path, true);
        test_round_trip<float>(cpu, *gpu, path, false);
        return 0;
#else
        return 77;
#endif
    }
    check(argc == 1, "unexpected argument");
    test_round_trip<f16>(cpu, cpu, path, true);
    test_round_trip<float>(cpu, cpu, path, false);
    test_round_trip<double>(cpu, cpu, path, true);
    test_format(cpu, path);
}
