#include <neuralforge/io/safetensors.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/gpu_engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/safetensors_codec.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/nn/softmax.h>

namespace {
using namespace neuralforge;
namespace fs = std::filesystem;
using Code = EngineErrorCode;

template<typename E>
concept CanLoadWeights = requires(const E& engine, Sequential<float>& model, const fs::path& path) {
    load_weights(engine, model, path);
};

static_assert(CanLoadWeights<CpuEngine> && CanLoadWeights<GpuEngine>);
static_assert(requires(const GpuEngine& engine, const Sequential<float>& model, const fs::path& path) {
    save_weights(engine, model, path);
});

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result) {
    check(result.has_value(), "expected success");
    return std::move(*result);
}

struct TestDirectory {
    fs::path path = "safetensors_test_" + std::to_string(std::random_device{}());
    TestDirectory() { check(fs::create_directory(path), "create test directory"); }
    ~TestDirectory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

template<WeightFileValue T>
Sequential<T> model(const CpuEngine& cpu, unsigned seed) {
    std::mt19937_64 rng(seed);
    return take(Sequential<T>::create(cpu, rng, LinearSpec{2, 2}, ReLU<T>{}, LinearSpec{2, 1}));
}

template<WeightFileValue T>
std::vector<T> values(const CpuEngine& cpu, const Sequential<T>& net) {
    std::vector<T> result;
    for (const auto& tensor : take(net.parameter_values(cpu))) {
        const auto count = tensor.layout().shape().numel();
        result.resize(result.size() + count);
        check(cpu.read(tensor, std::span{result}.last(count)).has_value(), "read parameter");
    }
    return result;
}

template<WeightFileValue T>
void test_round_trip(const CpuEngine& cpu, const fs::path& path, const char* dtype) {
    const auto source = model<T>(cpu, 17);
    auto target = model<T>(cpu, 42);
    check(save_weights(cpu, source, path).has_value(), "save safetensors");
    std::ifstream in(path, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(in), {}};
    check(bytes.size() >= 8, "header prefix");
    std::uint64_t size = 0;
    for (unsigned i = 0; i < 8; ++i) {
        size |= std::uint64_t{static_cast<unsigned char>(bytes[i])} << (8 * i);
    }
    check(size <= bytes.size() - 8 && size % 8 == 0 && bytes.size() == 8 + size + 9 * sizeof(T), "header length");
    using Json = nlohmann::json;
    const auto header = Json::parse(bytes.substr(8, size));
    check(header.at("__metadata__").at("format") == "pt" && header.at("0.weight").at("dtype") == dtype &&
          header.at("0.weight").at("shape") == Json::array({2, 2}) &&
          header.at("0.bias").at("shape") == Json::array({2}) &&
          header.at("2.weight").at("shape") == Json::array({1, 2}) &&
          header.at("2.bias").at("data_offsets") == Json::array({8 * sizeof(T), 9 * sizeof(T)}),
          "PyTorch Sequential keys, vector biases and byte offsets");
    check(load_weights(cpu, target, path) && values(cpu, target) == values(cpu, source), "round trip weights");
}

// Header order, payload order and model order are all different.
constexpr std::string_view fixture = R"({
    "2.weight":{"shape":[1,2],"dtype":"F32","data_offsets":[12,20]},
    "__metadata__":{"format":"pt","note":"fixture"},
    "0.weight":{"shape":[2,2],"dtype":"F32","data_offsets":[20,36]},
    "2.bias":{"shape":[1],"dtype":"F32","data_offsets":[0,4]},
    "0.bias":{"shape":[2],"dtype":"F32","data_offsets":[4,12]}})";

std::string image(std::string header) {
    header.append((8 - header.size() % 8) % 8, ' ');
    std::string bytes;
    auto append = [&](std::uint64_t value, unsigned count) {
        for (unsigned i = 0; i < count; ++i) {
            bytes.push_back(static_cast<char>(value >> (8 * i)));
        }
    };
    append(header.size(), 8);
    bytes += header;
    for (float value : std::array{9.f, 5.f, 6.f, 7.f, 8.f, 1.f, 2.f, 3.f, 4.f}) {
        append(std::bit_cast<std::uint32_t>(value), 4);
    }
    return bytes;
}

void write_file(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    check(out.good(), "write independent fixture");
}

void test_import(const CpuEngine& cpu, const fs::path& path) {
    auto target = model<float>(cpu, 8);
    const auto before = values(cpu, target);
    auto reject = [&](const std::string& bytes, Code code, const char* name) {
        write_file(path, bytes);
        const auto result = load_weights(cpu, target, path);
        check(!result && result.error().code == code && values(cpu, target) == before, name);
    };
    auto replace = [](std::string_view old, std::string_view replacement) {
        std::string header(fixture);
        header.replace(header.find(old), old.size(), replacement);
        return image(std::move(header));
    };
    const auto valid = image(std::string(fixture));
    reject(std::string(8, static_cast<char>(0xff)), Code::invalid_format, "unbounded header length");
    reject(image("{bad}"), Code::invalid_format, "invalid JSON");
    reject(replace("{", R"({"2.bias":{},)"), Code::invalid_format, "duplicate tensor name");
    reject(replace(R"("shape")", R"("shape":[],"shape")"), Code::invalid_format, "duplicate descriptor field");
    reject(replace(R"("fixture")", "33"), Code::invalid_format, "non-string metadata");
    reject(replace(R"("fixture")", R"({"extra":"nested"})"), Code::invalid_format, "nested metadata object");
    reject(replace("[1,2]", "[[1],2]"), Code::invalid_format, "nested shape array");
    reject(replace("0.weight", "1.weight"), Code::invalid_format, "missing tensor name");
    reject(replace("F32", "F64"), Code::type_mismatch, "different dtype");
    reject(replace("[2]", "[2,1]"), Code::shape_mismatch, "bias must be a vector");
    reject(replace("[2,2]", "[2.0,2]"), Code::invalid_format, "non-integer shape");
    reject(replace("[0,4]", "[4,8]"), Code::invalid_format, "overlapping ranges");
    reject(replace("[20,36]", "[21,37]") + 'x', Code::invalid_format, "gap between tensors");
    reject(replace("[4,12]", "[-1,7]"), Code::invalid_format, "negative offset");
    reject(valid.substr(0, valid.size() - 1), Code::invalid_format, "truncated data");
    reject(valid + 'x', Code::invalid_format, "trailing data");
    write_file(path, valid);
    check(load_weights(cpu, target, path) && values(cpu, target) == std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9},
          "import independently ordered named tensors");
    auto with_softmax = take(Sequential<float>::create(cpu, LinearSpec{2, 2}, Softmax<float>{}, LinearSpec{2, 1}));
    check(load_weights(cpu, with_softmax, path) && values(cpu, with_softmax) == values(cpu, target),
          "Softmax contributes a layer index but no weight keys");
}

void test_mixed_state(const CpuEngine& cpu) {
    namespace codec = neuralforge::detail::safetensors;
    using codec::TensorSpec;
    const auto weight = take(cpu.from_host<f16>(take(Shape::create({1, 1})), std::array{f16{1.5f}}));
    const auto tensors = std::span{&weight, 1};
    const std::array specs{TensorSpec{"w", 1, 1}};
    const std::array state_specs{TensorSpec{"m", 1, 1}, TensorSpec{"v", 1, 1}};
    const std::vector<float> state{-0.1234567f, 1e-12f};
    std::stringstream stream;
    const auto write = [&](std::span<const float> src, std::span<const TensorSpec> layout) {
        return codec::encode_with_state(stream, cpu, tensors, specs, codec::Json::object(), src, layout);
    };
    const auto short_state = write(std::span{state}.first(1), state_specs);
    check(!short_state && short_state.error().code == Code::element_count_mismatch, "short state array");
    const auto oversized = write(state, std::array{TensorSpec{"m", std::numeric_limits<std::size_t>::max(), 2}});
    check(!oversized && oversized.error().code == Code::size_overflow, "state shape overflow");
    check(!write(state, std::array{TensorSpec{"w", 1, 2}}) && stream.str().empty(), "reject duplicate names before writing");
    check(write(state, state_specs).has_value(), "write F16 weights with F32 moments");
    auto header = take(codec::read_header(stream));
    check(header.payload == 10 && header.tensors.at("w").at("dtype") == "F16" &&
          header.tensors.at("m").at("dtype") == "F32", "mixed precision header");
    const auto decoded = take(codec::decode_with_state<f16, float>(stream, header, specs, state_specs));
    check(decoded.first == std::vector{f16{1.5f}} && decoded.second == state, "exact mixed precision round trip");

    // 文件顺序 v、w、m 与宿主存储顺序无关，F32 数据也可能从非对齐地址开始。
    const auto bytes = stream.str();
    std::istringstream reordered(bytes.substr(bytes.size() - 4) + bytes.substr(bytes.size() - 10, 6));
    header.tensors.at("v")["data_offsets"] = {0u, 4u};
    header.tensors.at("w")["data_offsets"] = {4u, 6u};
    header.tensors.at("m")["data_offsets"] = {5u, 9u};
    check(!codec::decode_with_state<f16, float>(reordered, header, specs, state_specs) && reordered.tellg() == 0,
          "detect overlap between moments and weights before reading");
    header.tensors.at("m")["data_offsets"] = {6u, 10u};
    check(take(codec::decode_with_state<f16, float>(reordered, header, specs, state_specs)) == decoded,
          "interleaved payload order");
}
} // namespace

int main() {
    static const TestDirectory dir;
    const auto cpu = take(CpuEngine::create());
    const auto path = dir.path / "model.safetensors";
    test_round_trip<f16>(cpu, path, "F16");
    test_round_trip<float>(cpu, path, "F32");
    test_round_trip<double>(cpu, path, "F64");
    test_import(cpu, path);
    test_mixed_state(cpu);
    auto relu = take(Sequential<float>::create(cpu, ReLU<float>{}));
    write_file(path, std::string("\x02\0\0\0\0\0\0\0{}", 10));
    check(load_weights(cpu, relu, path).has_value(), "empty safetensors without metadata or padding");
}
