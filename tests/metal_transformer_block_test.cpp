#include <neuralforge/model/transformer_block.h>

#include <cstdio>

#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/engine/gpu_engine.h>

#include "transformer_block_checks.h"

namespace {

template<typename T>
concept CreatesMetalBlock = requires(const neuralforge::GpuEngine& gpu) {
    neuralforge::TransformerBlock<T>::create(gpu, 4, 2);
};

static_assert(CreatesMetalBlock<float>);
static_assert(!CreatesMetalBlock<double>);
static_assert(!CreatesMetalBlock<neuralforge::f16>);

} // namespace

int main() {
    using namespace transformer_block_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_gradients<float>(*gpu, 1e-5);
}
