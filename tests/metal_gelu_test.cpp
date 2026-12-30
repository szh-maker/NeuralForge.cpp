#include <neuralforge/nn/gelu.h>

#include <cstdio>

#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/engine/gpu_engine.h>
#include <neuralforge/engine/tensor.h>

#include "gelu_checks.h"

namespace {

template<typename T>
concept SupportsMetalGELU = requires(const neuralforge::GpuEngine& gpu, const neuralforge::Tensor<T>& x) {
    neuralforge::GELU<T>{}.forward(gpu, x);
    neuralforge::GELU<T>{}.backward(gpu, x, x);
};

static_assert(SupportsMetalGELU<float>);
static_assert(!SupportsMetalGELU<double>);
static_assert(!SupportsMetalGELU<neuralforge::f16>);

} // namespace

int main() {
    using namespace gelu_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_gradients<float>(*gpu, 2e-6);
    test_extremes<float>(*gpu);
    test_inputs(*gpu);

    const auto unit = take(gpu->zeros<float>(shape({1, 1})));
    const auto huge = take(gpu->broadcast_view(unit, shape({65536, 32768})));
    const auto y = gpu->gelu(huge);
    const auto dx = gpu->gelu_backward(huge, huge);
    check(!y && !dx && y.error().code == EngineErrorCode::size_overflow && dx.error().code == y.error().code,
          "reject oversized Metal outputs before allocation");
}
