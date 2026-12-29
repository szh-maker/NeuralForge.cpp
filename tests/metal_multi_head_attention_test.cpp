#include <neuralforge/nn/multi_head_attention.h>

#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/engine/gpu_engine.h>

#include "multi_head_attention_checks.h"

namespace {

void test_head_offsets(const neuralforge::GpuEngine& gpu) {
    using namespace multi_head_attention_test;
    const auto input = [&](std::size_t start) {
        float value = 0.f;
        const auto data = take(gpu.generate<float>(shape({start + 1, 2, 2, 1}), [&] { return value++; }));
        return take(gpu.slice_view(data, 0, start, 1));
    };
    const auto q = input(1), k = input(2), v = input(3);
    check(read(gpu, take(gpu.merge_heads(q))) == std::vector{4.f, 6.f, 5.f, 7.f}, "merge with an input offset");
    check(read(gpu, take(gpu.pack_qkv(q, k, v))) ==
          std::vector{4.f, 8.f, 12.f, 6.f, 10.f, 14.f, 5.f, 9.f, 13.f, 7.f, 11.f, 15.f}, "pack three independent offsets");
    for (const auto& shared : {gpu.pack_qkv(q, q, v), gpu.pack_qkv(q, k, q), gpu.pack_qkv(q, k, k)}) {
        check(!shared && shared.error().code == EngineErrorCode::invalid_argument, "reject aliased Metal inputs");
    }
    const auto empty = take(gpu.slice_view(q, 0, 0, 0));
    const auto packed = take(gpu.pack_qkv(empty, empty, empty));
    check(packed.layout().shape() == shape({0, 2, 6}), "empty batches require no bindings");
}

} // namespace

int main() {
    using namespace multi_head_attention_test;
    const auto gpu = neuralforge::GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_head_offsets(*gpu);
    test_projection<float>(*gpu, 5e-6);
}
