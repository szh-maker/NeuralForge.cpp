#include <neuralforge/model/serialization.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/parameter.h>
#include <neuralforge/nn/relu.h>

namespace {
using namespace neuralforge;
namespace fs = std::filesystem;
using Code = EngineErrorCode;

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
    fs::path path = "serialization_test_" + std::to_string(std::random_device{}());

    TestDirectory() { check(fs::create_directory(path), "create test directory"); }
    ~TestDirectory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string file_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    check(in.is_open(), "open saved weights");
    return {std::istreambuf_iterator<char>(in), {}};
}

template<TrainingValue T>
Sequential<T> model(const CpuEngine& cpu, unsigned seed, std::size_t outputs = 1) {
    std::mt19937_64 rng(seed);
    return take(Sequential<T>::create(cpu, rng, LinearSpec{2, 3}, ReLU<T>{}, LinearSpec{3, outputs}));
}

template<TrainingValue T>
std::vector<T> read(const CpuEngine& cpu, const Tensor<T>& tensor) {
    std::vector<T> values(tensor.layout().shape().numel());
    check(cpu.read(tensor, values).has_value(), "read tensor");
    return values;
}

template<TrainingValue T>
auto snapshot(const CpuEngine& cpu, const std::vector<Parameter<T>>& params) {
    std::vector<std::vector<T>> values;
    for (const auto& p : params) {
        values.push_back(read(cpu, p.value()));
    }
    return values;
}

template<TrainingValue T>
void test_round_trip(const CpuEngine& cpu, const fs::path& path) {
    const auto source = model<T>(cpu, 17);
    auto target = model<T>(cpu, 42);
    const auto params = take(source.make_parameters(cpu));
    auto bias = params.back().value();
    check(cpu.write(bias, std::array<T, 1>{T{-1.5f}}).has_value(), "set nonzero output bias");
    const auto expected = snapshot(cpu, params);
    const auto x = take(cpu.from_host<T>(take(Shape::create({2, 2})), std::array<T, 4>{1, -2, 3, 4}));
    const auto prediction = read(cpu, take(source.forward(cpu, x)));
    auto handles = take(target.make_parameters(cpu));
    check(snapshot(cpu, handles) != expected, "distinct starting weights");
    check(handles[0].accumulate_grad(cpu, handles[0].value()).has_value(), "seed gradient before load");
    const auto gradient = read(cpu, handles[0].grad());

    check(save_weights(cpu, source, path).has_value(), "save weights");
    check(load_weights(cpu, target, path).has_value(), "load independent model");
    check(snapshot(cpu, handles) == expected && snapshot(cpu, take(target.make_parameters(cpu))) == expected,
          "pre-existing and new handles observe all restored parameters");
    check(read(cpu, handles[0].grad()) == gradient, "preserve accumulated gradients");
    check(read(cpu, take(target.forward(cpu, x))) == prediction, "reproduce predictions");
}

void test_failures(const CpuEngine& cpu, const fs::path& path) {
    const auto source = model<float>(cpu, 7);
    auto target = model<float>(cpu, 8);
    auto reject = [&](const CpuEngine& engine, auto& dst, Code code, const char* name) {
        const auto handles = take(dst.make_parameters(cpu));
        const auto before = snapshot(cpu, handles);
        const auto result = load_weights(engine, dst, path);
        check(!result && result.error().code == code, name);
        check(snapshot(cpu, handles) == before && snapshot(cpu, take(dst.make_parameters(cpu))) == before,
              "failed load leaves all weights unchanged");
    };
    reject(cpu, target, Code::io_error, "missing weights file");
    const auto bad_path = save_weights(cpu, source, path / "missing.safetensors");
    check(!bad_path && bad_path.error().code == Code::io_error, "missing parent directory");
    const auto foreign = take(CpuEngine::create());
    const auto bad_engine = save_weights(foreign, source, path);
    check(!bad_engine && bad_engine.error().code == Code::device_mismatch, "foreign save engine");
    check(save_weights(cpu, source, path).has_value(), "prepare valid file");
    reject(foreign, target, Code::device_mismatch, "foreign load engine");
    auto other_type = model<double>(cpu, 8);
    auto fewer = take(Sequential<float>::create(cpu, LinearSpec{2, 3}));
    auto wider = model<float>(cpu, 8, 2);
    reject(cpu, other_type, Code::type_mismatch, "element type mismatch");
    reject(cpu, fewer, Code::element_count_mismatch, "parameter count mismatch");
    reject(cpu, wider, Code::shape_mismatch, "last layer shape mismatch");
}

void test_legacy_weights(const CpuEngine& cpu, const fs::path& path) {
    // NFW v1, float32 Linear(2, 1), W = [1.5, -2], b = [0.25].
    constexpr char fixture[] =
        "\x4e\x46\x57\x00\x01\x00\x02\x00\x02\x00\x00\x00\x00\x00\x00\x00"
        "\x01\x00\x00\x00\x00\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00"
        "\x00\x00\xc0\x3f\x00\x00\x00\xc0\x01\x00\x00\x00\x00\x00\x00\x00"
        "\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x80\x3e\x03\x7a\xce\xe8";
    const std::string original(fixture, sizeof(fixture) - 1);
    const auto write = [&](const std::string& bytes) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.close();
        check(out.good(), "write legacy fixture");
    };
    auto target = take(Sequential<float>::create(cpu, LinearSpec{2, 1}));
    const auto handles = take(target.make_parameters(cpu));
    const auto before = snapshot(cpu, handles);
    auto damaged = original;
    damaged[damaged.size() - 5] ^= 1;  // Last bias byte before the checksum.
    write(damaged);
    const auto bad = load_weights(cpu, target, path);
    check(!bad && bad.error().code == Code::invalid_format && snapshot(cpu, handles) == before,
          "reject a damaged legacy file without changing parameters");

    write(original);
    const auto save = save_weights(cpu, target, path);
    check(!save && save.error().code == Code::invalid_argument && file_bytes(path) == original,
          "saving to .nfw cannot overwrite an existing legacy file");
    check(load_weights(cpu, target, path) &&
          snapshot(cpu, handles) == std::vector<std::vector<float>>{{1.5f, -2.f}, {0.25f}},
          "restore legacy weights and bias through the compatibility header");
}

void test_file_replacement(const CpuEngine& cpu, const fs::path& path) {
    const auto original = model<float>(cpu, 17);
    const auto replacement = model<float>(cpu, 42);
    check(save_weights(cpu, original, path).has_value(), "create original file");
    const auto before = file_bytes(path);
    auto temporary = path;
    temporary += ".tmp";
    std::ofstream(temporary) << "occupied";
    const auto busy = save_weights(cpu, replacement, path);
    check(!busy && busy.error().code == Code::io_error && file_bytes(temporary) == "occupied" &&
          file_bytes(path) == before, "preserve both files on temporary file collision");
    check(fs::remove(temporary), "remove test sentinel");
    auto invalid = path;
    invalid += fs::path::value_type{};
    invalid += "ignored.safetensors";
    const auto nul = save_weights(cpu, replacement, invalid);
    check(!nul && nul.error().code == Code::io_error && file_bytes(path) == before, "reject embedded NUL");
    check(save_weights(cpu, replacement, path) && !fs::exists(temporary) && file_bytes(path) != before,
          "publish the new file after a successful save");
}

void test_layouts(const CpuEngine& cpu, const fs::path& path) {
    using Model = Sequential<float>;
    using Layer = Linear<float>;
    const auto shape = take(Shape::create({2, 2}));
    const auto w = take(cpu.from_host<float>(shape, std::array{1.f, 2.f, 3.f, 4.f}));
    const auto column = take(cpu.slice_view(w, 1, 0, 1));
    const auto source = take(Model::create(cpu, take(Layer::create(cpu, take(cpu.transpose_view(w)), column))));
    check(save_weights(cpu, source, path).has_value(), "save logical order of strided parameters");
    const auto other = take(CpuEngine::create());
    auto target = take(Model::create(other, LinearSpec{2, 2}));
    const auto shared = target;
    check(load_weights(other, target, path).has_value(), "restore in a new engine context");
    const auto values = take(shared.parameter_values(other));
    check(read(other, values[0]) == std::vector<float>{1, 3, 2, 4} &&
          read(other, values[1]) == std::vector<float>{1, 3}, "shared model sees logical parameter values");

    const auto zeros = take(cpu.zeros<float>(shape));
    auto strided = take(Model::create(cpu, take(Layer::create(cpu, zeros, column))));
    const auto result = load_weights(cpu, strided, path);
    check(!result && result.error().code == Code::unsupported_layout && read(cpu, zeros) == std::vector<float>(4),
          "non-contiguous last target prevents the first write");
    const auto bias = take(cpu.zeros<float>(take(Shape::create({2, 1}))));
    const auto broadcast = take(cpu.broadcast_view(bias, shape));
    auto repeated = take(Model::create(cpu, take(Layer::create(cpu, broadcast, bias))));
    const auto overlapping = load_weights(cpu, repeated, path);
    check(!overlapping && overlapping.error().code == Code::overlapping_write,
          "reject a broadcast destination before allocating staging space");
}

void test_shared_weights(const CpuEngine& cpu, const fs::path& path) {
    const auto scalar = take(Shape::create({1, 1}));
    auto w = take(cpu.from_host<f16>(scalar, std::array{f16::from_bits(0x7e35)}));
    const auto b = take(cpu.zeros<f16>(scalar));
    auto tied = take(Sequential<f16>::create(cpu, take(Linear<f16>::create(cpu, w, w))));
    const auto distinct = take(Sequential<f16>::create(cpu, take(Linear<f16>::create(cpu, w, b))));
    check(save_weights(cpu, tied, path) && cpu.zero_inplace(w) && load_weights(cpu, tied, path) &&
          read(cpu, w)[0].bits() == 0x7e35, "restore bit-identical tied parameters including NaN payloads");
    check(save_weights(cpu, distinct, path) && cpu.write(w, std::array{f16{5.f}}), "prepare conflicting values");
    const auto result = load_weights(cpu, tied, path);
    check(!result && result.error().code == Code::overlapping_write && read(cpu, w)[0] == f16{5.f},
          "conflicting tied parameters remain unchanged");
}
} // namespace

int main() {
    static const TestDirectory dir;
    const auto cpu = take(CpuEngine::create());
    const auto path = dir.path / "weights.safetensors";
    test_round_trip<f16>(cpu, path);
    test_round_trip<float>(cpu, path);
    test_round_trip<double>(cpu, path);
    test_failures(cpu, dir.path / "errors.safetensors");
    test_legacy_weights(cpu, dir.path / "legacy.nfw");
    test_file_replacement(cpu, path);
    test_layouts(cpu, path);
    test_shared_weights(cpu, path);
    auto relu = take(Sequential<float>::create(cpu, ReLU<float>{}));
    check(save_weights(cpu, relu, path) && load_weights(cpu, relu, path),
          "round trip an activation-only model");
}
