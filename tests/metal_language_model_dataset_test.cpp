#include <neuralforge/data/language_model_dataset.h>

#include <cstdio>

#include <neuralforge/core/device.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/gpu_engine.h>

#include "language_model_dataset_checks.h"

int main() {
    using namespace language_model_dataset_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == neuralforge::EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_windows(*gpu);
    test_text_training(*gpu);
}
