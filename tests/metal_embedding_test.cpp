#include <neuralforge/nn/embedding.h>

#include <cstdio>

#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/engine/gpu_engine.h>

#include "embedding_checks.h"

namespace {

template<typename T>
concept CreatesMetalEmbedding = requires(const neuralforge::GpuEngine& gpu) {
    neuralforge::Embedding<T>::create(gpu, 4, 2);
};

static_assert(CreatesMetalEmbedding<float>);
static_assert(!CreatesMetalEmbedding<double>);
static_assert(!CreatesMetalEmbedding<neuralforge::f16>);

} // namespace

int main() {
    using namespace embedding_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_lookup<float>(*gpu);
    test_transformer_input(*gpu);
    test_collisions<float>(*gpu);
    test_mixed_groups(*gpu);
    test_special_values(*gpu);
    test_cached_validation(*gpu, take(neuralforge::GpuEngine::create(gpu->device())));
    test_invalid_ids(*gpu);
}
