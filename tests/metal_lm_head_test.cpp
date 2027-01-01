#include <neuralforge/nn/lm_head.h>

#include <cstdio>

#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/engine/gpu_engine.h>

#include "lm_head_checks.h"

namespace {

template<typename T>
concept CreatesMetalLMHead = requires(const neuralforge::GpuEngine& engine) {
    neuralforge::LMHead<T>::create(engine, 5, 4);
};

static_assert(CreatesMetalLMHead<float>);
static_assert(!CreatesMetalLMHead<double>);
static_assert(!CreatesMetalLMHead<neuralforge::f16>);

} // namespace

int main() {
    using namespace lm_head_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_projection<float>(*gpu);
    test_tied_update(*gpu);
    test_validation(*gpu, take(neuralforge::GpuEngine::create(gpu->device())));
}
