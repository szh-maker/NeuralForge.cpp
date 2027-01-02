#include <neuralforge/inference/generation.h>

#include <cstdio>

#include <neuralforge/core/device.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/gpu_engine.h>

#include "generation_checks.h"

int main() {
    using namespace generation_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == neuralforge::EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_generation<float>(*gpu, true);
    test_generation<float>(*gpu, false);
}
