#include <neuralforge/nn/embedding.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <optional>
#include <vector>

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

void test_snapshot_lifetime(const neuralforge::GpuEngine& gpu) {
    using namespace embedding_test;
    std::array<std::size_t, 256> indices{};
    for (std::size_t i = 0; i < indices.size(); ++i) {
        indices[i] = i % 2 ? 2 : (i / 2) % 2;
    }
    const auto ids = take(gpu.from_host<std::size_t>(shape({2, 128}), indices));
    const auto weight = take(gpu.zeros<float>(shape({3, 1})));
    const auto dy = take(gpu.generate<float>(shape({2, 128, 1}), [] { return 1.f; }));
    std::optional snapshot{take(gpu.prepare_embedding_ids(weight, ids))};
    std::optional<Tensor<float>> result;
    const auto status = gpu.with_command_batch([&]() -> EngineResult<void> {
        result.emplace(take(gpu.embedding_backward(weight, *snapshot, dy)));
        // 提交前释放最后一份快照，命令缓冲区仍须保留分组索引。
        snapshot.reset();
        return {};
    });
    check(status && result && read(gpu, *result) == std::vector<float>{64.f, 64.f, 128.f},
          "encoded backward retains the index after the snapshot expires");
}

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
    test_snapshot_lifetime(*gpu);
    test_special_values(*gpu);
    test_cached_validation(*gpu, take(neuralforge::GpuEngine::create(gpu->device())));
    test_invalid_ids(*gpu);
}
