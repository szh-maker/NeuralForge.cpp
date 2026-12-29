#include <neuralforge/nn/layer_norm.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/engine/gpu_engine.h>

#include "layer_norm_checks.h"

namespace {

// GPU 能存储的类型不一定能执行归一化，两种构造方式应有相同的精度约束。
template<typename T>
concept CreatesMetalLayerNorm = requires(const neuralforge::GpuEngine& gpu) {
    neuralforge::LayerNorm<T>::create(gpu, 3);
};

static_assert(CreatesMetalLayerNorm<float>);
static_assert(!CreatesMetalLayerNorm<double>);
static_assert(!CreatesMetalLayerNorm<neuralforge::f16>);

void test_simd_row(const neuralforge::GpuEngine& gpu, std::size_t width) {
    using namespace layer_norm_test;
    const auto layer = take(LayerNorm<float>::create(gpu, width, 0.25f));
    // 行首和行尾偏离均值 ±1。宽度 33 时，两者由同一 SIMD lane 读取。
    std::vector<float> data(width + 1, 1e6f);
    data[0] = 0.f;
    data[1] += 1.f;
    data.back() -= 1.f;
    const auto padded = take(gpu.from_host<float>(shape({1, width + 1}), data));
    const auto x = take(gpu.slice_view(padded, 1, 1, width));
    const auto pass = take(layer.forward_train(gpu, x));
    const auto y = read(gpu, pass.output);
    const auto inference = read(gpu, take(layer.forward(gpu, x)));

    // 减去首项后梯度和溢出，缩放重算后的 dX 和参数梯度均可表示。
    constexpr float peak = 0x1p125f;
    std::vector<float> upstream(width);
    upstream.front() = peak;
    const auto dy = take(gpu.from_host<float>(shape({1, width}), upstream));
    const auto g = take(layer.backward(gpu, pass, dy));
    const auto dx = read(gpu, g.dx);
    const auto dg = read(gpu, g.dparams[0]);
    const auto db = read(gpu, g.dparams[1]);
    const auto count = static_cast<double>(width);
    const double inv = 1. / std::sqrt(0.25 + 2. / count);
    for (std::size_t i = 0; i < width; ++i) {
        const double z = i == 0 ? inv : i + 1 == width ? -inv : 0.;
        const double derivative = ((i == 0 ? 1. : 0.) - (1. + z * inv) / count) * inv;
        check(std::abs(y[i] - z) < 2e-6 && std::abs(inference[i] - z) < 2e-6, "normalize the entire offset row");
        check(std::abs(dx[i] / peak - derivative) < 2e-6, "retry an overflowing gradient reduction");
        check(std::abs(dg[i] / peak - (i == 0 ? inv : 0.)) < 2e-6 && db[i] == upstream[i], "training cache and affine gradients");
    }
}

void test_cache_offset(const neuralforge::GpuEngine& gpu) {
    using namespace layer_norm_test;
    const auto layer = take(LayerNorm<float>::create(gpu, 2));
    const auto padded = take(gpu.from_host<float>(shape({1, 4}), std::array{17.f, -0.5f, 0.5f, 2.f}));
    const auto cache = take(gpu.slice_view(padded, 1, 1, 3));
    const auto dy = take(gpu.from_host<float>(shape({1, 2}), std::array{2.f, 0.f}));
    const auto g = take(gpu.layer_norm_backward(cache, layer.gamma(), dy));
    check(read(gpu, g.dx) == std::vector{1.5f, -1.5f} && read(gpu, g.dparams[0]) == std::vector{-1.f, 0.f},
          "both backward kernels honor the cache offset");
    const auto aliased = gpu.layer_norm_backward(cache, layer.gamma(), layer.gamma());
    check(!aliased && aliased.error().code == EngineErrorCode::invalid_argument, "reject duplicate Metal backward inputs");
    const auto shared = gpu.layer_norm_parameter_gradients(cache, take(gpu.slice_view(cache, 1, 0, 2)));
    check(!shared && shared.error().code == EngineErrorCode::invalid_argument, "reject shared cache and gradient buffers");
}

} // namespace

int main() {
    using namespace layer_norm_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_gradients<float>(*gpu, 1e-5);
    test_wide_rows(*gpu);
    test_parameter_gradients(*gpu);
    test_boundaries(*gpu);
    test_extremes<float>(*gpu);
    test_simd_row(*gpu, 33);
    test_simd_row(*gpu, 256);
    test_cache_offset(*gpu);
    const auto packed = take(gpu->zeros<float>(shape({2, 3})));
    const auto scale = take(gpu->slice_view(packed, 0, 0, 1));
    const auto shift = take(gpu->slice_view(packed, 0, 1, 1));
    const auto invalid = LayerNorm<float>::create(*gpu, scale, shift);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_argument, "reject shared Metal parameter buffers at construction");
    const auto layer = take(LayerNorm<float>::create(*gpu, 3));
    const auto aliased = layer.forward(*gpu, layer.gamma());
    check(!aliased && aliased.error().code == EngineErrorCode::invalid_argument, "reject duplicate Metal input bindings");
}
