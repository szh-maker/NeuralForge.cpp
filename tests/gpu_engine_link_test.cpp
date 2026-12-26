#include <neuralforge/engine/gpu_engine.h>

#include <expected>

#include <neuralforge/backend/gpu/gpu_context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace gpu_engine_test {

#ifdef NEURALFORGE_WITH_METAL
#error "The core-only consumer must compile without the Metal adapter"
#endif

bool metal_linked() noexcept {
    return neuralforge::detail::GpuContext::metal_linked();
}

// 只链接核心的翻译单元也必须使用最终程序选择的工厂和分配路径。
neuralforge::EngineResult<neuralforge::Tensor<float>> make_scalar(neuralforge::DeviceInfo device) {
    auto engine = neuralforge::GpuEngine::create(device);
    if (!engine) {
        return std::unexpected(engine.error());
    }
    return engine->zeros<float>(neuralforge::Shape{});
}

} // namespace gpu_engine_test
