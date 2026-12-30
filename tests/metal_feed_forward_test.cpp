#include <neuralforge/nn/feed_forward.h>

#include <cstdio>

#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/engine/gpu_engine.h>

#include "feed_forward_checks.h"

namespace {

template<typename T>
concept CreatesMetalFeedForward = requires(const neuralforge::GpuEngine& engine) {
    neuralforge::FeedForward<T>::create(engine, 4);
};

static_assert(CreatesMetalFeedForward<float>);
static_assert(!CreatesMetalFeedForward<double>);
static_assert(!CreatesMetalFeedForward<neuralforge::f16>);

} // namespace

int main() {
    using namespace feed_forward_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_gradients<float>(*gpu, 2e-6);
}
