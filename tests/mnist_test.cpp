#include <neuralforge/data/mnist.h>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/data/batch.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/mnist_idx.h>

namespace {
using namespace neuralforge;
namespace fs = std::filesystem;
using Bytes = std::vector<unsigned char>;
using Code = EngineErrorCode;
constexpr std::size_t pixels = 28 * 28;

template<typename T>
concept MnistReadable = requires(const CpuEngine& cpu, const fs::path& dir) {
    load_mnist<T>(cpu, dir, MnistSplit::train);
};

static_assert(MnistReadable<float> && MnistReadable<double> && MnistReadable<f16>);
static_assert(!MnistReadable<int> && !MnistReadable<const float>);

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
    fs::path path = fs::temp_directory_path() / ("mnist_test_" + std::to_string(std::random_device{}()));
    TestDirectory() { check(fs::create_directory(path), "create temporary directory"); }
    ~TestDirectory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_file(const fs::path& path, const Bytes& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    check(out.good(), "write IDX fixture");
}

// 文件按样本顺序排列，每张图中像素 1 和 28 分别位于第一行第二列、第二行第一列。
Bytes images() {
    Bytes bytes{0, 0, 8, 3, 0, 0, 0, 3, 0, 0, 0, 28, 0, 0, 0, 28};
    bytes.resize(16 + 3 * pixels);
    bytes[16 + 1] = 255;
    bytes[16 + pixels + 28] = 128;
    bytes.back() = 51;
    return bytes;
}

Bytes labels() {
    return {0, 0, 8, 1, 0, 0, 0, 3, 9, 0, 4};
}

template<std::size_t N, typename T>
std::array<T, N> read(const CpuEngine& cpu, const Tensor<T>& tensor) {
    std::array<T, N> values{};
    check(cpu.read(tensor, values).has_value(), "read tensor");
    return values;
}

void test_loading(const CpuEngine& cpu, const fs::path& dir) {
    write_file(dir / "train-images-idx3-ubyte", images());
    write_file(dir / "train-labels-idx1-ubyte", labels());
    const auto raw = take(read_mnist_idx(dir, MnistSplit::train));
    check(raw.labels == Bytes{9, 0, 4} && raw.images.size() == 3 * pixels &&
          raw.images[1] == 255 && raw.images[pixels + 28] == 128 && raw.images.back() == 51,
          "IDX reader preserves raw bytes in sample order without an engine");
    const auto train = take(load_mnist(cpu, dir, MnistSplit::train));
    static_assert(std::same_as<decltype(train), const TensorDataset<float, int>>);
    check(train.size() == 3 && !train.inputs().layout().is_contiguous() &&
          train.inputs().layout().shape() == take(Shape::create({pixels, 3})) &&
          train.targets().layout().shape() == take(Shape::create({1, 3})), "one column per sample");
    const auto x = read<3 * pixels>(cpu, train.inputs());
    check(x[0] == 0 && x[3] == 1 && x[28 * 3] == 0 && std::abs(x[28 * 3 + 1] - 128.f / 255) < 1e-7f &&
          std::abs(x.back() - 0.2f) < 1e-7f, "row-major pixels and normalization");
    check(read<3>(cpu, train.targets()) == std::array{9, 0, 4}, "integer labels");

    const auto gathered = take(train.gather(cpu, std::array<std::size_t, 3>{2, 0, 1}));
    std::size_t calls = 0;
    auto visit = [&](const auto& xb, const auto& yb) -> EngineResult<void> {
        if (++calls == 1) {
            const auto values = read<2 * pixels>(cpu, xb);
            check(values[2 * (pixels - 1)] == x.back() && values[3] == 1 &&
                  read<2>(cpu, yb) == std::array{4, 9}, "gathered pixels and labels stay aligned");
        } else {
            check(read<pixels>(cpu, xb)[28] == x[28 * 3 + 1] && read<1>(cpu, yb)[0] == 0, "tail batch");
        }
        return {};
    };
    check(for_each_batch(cpu, gathered, 2, visit) && calls == 2, "batched traversal");

    auto test_images = images();
    test_images[7] = 1;
    test_images.resize(16 + pixels);
    test_images[16] = 200;
    write_file(dir / "t10k-images-idx3-ubyte", test_images);
    write_file(dir / "t10k-labels-idx1-ubyte", {0, 0, 8, 1, 0, 0, 0, 1, 6});
    const auto test = take(load_mnist<double>(cpu, dir, MnistSplit::test));
    check(test.size() == 1 && read<1>(cpu, test.targets())[0] == 6 &&
          std::abs(read<pixels>(cpu, test.inputs())[0] - 200. / 255) < 1e-15, "test split and double precision");
    const auto half = take(load_mnist<f16>(cpu, dir, MnistSplit::test));
    check(read<pixels>(cpu, half.inputs())[0] == f16{200.f / 255}, "half precision");

    // 256 个样本的计数为 00 00 01 00，仅读取最低字节会误判为空数据集。
    auto x256 = images();
    auto y256 = labels();
    x256[6] = y256[6] = 1;
    x256[7] = y256[7] = 0;
    x256.resize(16 + 256 * pixels);
    y256.resize(8 + 256);
    write_file(dir / "train-images-idx3-ubyte", x256);
    write_file(dir / "train-labels-idx1-ubyte", y256);
    check(take(load_mnist(cpu, dir, MnistSplit::train)).size() == 256, "big-endian sample count");
}

void test_errors(const CpuEngine& cpu, const fs::path& dir) {
    const auto image_path = dir / "train-images-idx3-ubyte";
    const auto label_path = dir / "train-labels-idx1-ubyte";
    const auto reject = [&](const auto& result, Code code, const char* name) {
        check(!result && result.error().code == code, name);
    };
    auto moved = cpu;
    const auto owner = std::move(moved);
    reject(load_mnist(moved, dir, MnistSplit::train), Code::invalid_engine, "moved-from engine");
    reject(load_mnist(owner, dir, static_cast<MnistSplit>(2)), Code::invalid_argument, "unknown split");
    fs::remove(image_path);
    reject(load_mnist(cpu, dir, MnistSplit::train), Code::io_error, "missing image file");
    write_file(image_path, images());
    fs::remove(label_path);
    reject(load_mnist(cpu, dir, MnistSplit::train), Code::io_error, "missing label file");

    const auto malformed = [&](auto change, const char* name) {
        auto x = images();
        auto y = labels();
        change(x, y);
        write_file(image_path, x);
        write_file(label_path, y);
        reject(load_mnist(cpu, dir, MnistSplit::train), Code::invalid_format, name);
    };
    malformed([](Bytes& x, Bytes&) { x[2] = 9; }, "image magic");
    malformed([](Bytes&, Bytes& y) { y[3] = 2; }, "label magic");
    malformed([](Bytes& x, Bytes&) { x.resize(15); }, "short image header");
    malformed([](Bytes&, Bytes& y) { y.resize(7); }, "short label header");
    malformed([](Bytes& x, Bytes&) { x.pop_back(); }, "short image payload");
    malformed([](Bytes& x, Bytes& y) {
        // 文件头声明有全部 60,000 张图像，但缺少整段像素数据。
        x[6] = y[6] = 0xea;
        x[7] = y[7] = 0x60;
        x.resize(16);
        y.resize(8 + 60000);
    }, "missing full training image payload");
    malformed([](Bytes&, Bytes& y) { y.pop_back(); }, "short label payload");
    malformed([](Bytes& x, Bytes&) { x.push_back(0); }, "trailing image byte");
    malformed([](Bytes&, Bytes& y) { y.push_back(0); }, "trailing label byte");
    malformed([](Bytes& x, Bytes&) { x[11] = 14; x[15] = 56; }, "wrong dimensions with the same pixel count");
    malformed([](Bytes&, Bytes& y) { y.back() = 10; }, "label outside [0, 9]");
    malformed([](Bytes&, Bytes& y) { y[7] = 2; y.pop_back(); }, "mismatched counts");
    malformed([](Bytes& x, Bytes& y) {
        x[7] = y[7] = 0;
        x.resize(16);
        y.resize(8);
    }, "empty split");
    malformed([](Bytes& x, Bytes& y) {
        for (std::size_t i = 4; i < 8; ++i) {
            x[i] = y[i] = 255;
        }
    }, "forged sample count");
}
} // namespace

int main(int argc, char** argv) {
    // CTest 在构建目录中复用三样本数据，训练和评估都包含一个尾批。
    if (argc == 3 && std::string_view{argv[1]} == "--write-fixture") {
        const fs::path dir{argv[2]};
        fs::create_directories(dir);
        write_file(dir / "train-images-idx3-ubyte", images());
        write_file(dir / "train-labels-idx1-ubyte", labels());
        write_file(dir / "t10k-images-idx3-ubyte", images());
        write_file(dir / "t10k-labels-idx1-ubyte", labels());
        return EXIT_SUCCESS;
    }
    check(argc == 1, "unexpected arguments");
    static const TestDirectory dir;
    const auto cpu = take(CpuEngine::create());
    test_loading(cpu, dir.path);
    test_errors(cpu, dir.path);
}
