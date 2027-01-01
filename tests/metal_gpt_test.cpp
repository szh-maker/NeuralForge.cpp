#include <neuralforge/model/gpt.h>

#include <cstdio>

#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/engine/gpu_engine.h>
#include <neuralforge/model/gpt_config.h>

#include "gpt_checks.h"

namespace {

template<typename T>
concept CreatesMetalGPT = requires(const neuralforge::GpuEngine& engine, neuralforge::GPTConfig config) {
    neuralforge::GPT<T>::create(engine, config);
};

static_assert(CreatesMetalGPT<float>);
static_assert(!CreatesMetalGPT<double>);
static_assert(!CreatesMetalGPT<neuralforge::f16>);

} // namespace

int main() {
    using namespace gpt_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_training<float>(*gpu, true, 5e-5);
    test_training<float>(*gpu, false, 5e-5);
    test_validation(*gpu, take(neuralforge::GpuEngine::create(gpu->device())));
}
