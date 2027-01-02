#include <neuralforge/optim/adamw.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <utility>
#include <vector>

#include <backend/metal/adamw_probe.h>
#include <backend/metal/command_probe.h>
#include <neuralforge/core/device.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/gpu_engine.h>
#include <neuralforge/nn/parameter.h>

#include "adamw_integration_checks.h"

namespace {

using namespace adamw_test;
using neuralforge::EngineResult;
using neuralforge::GpuEngine;
using neuralforge::detail::metal::AdamWKernel;
using neuralforge::detail::metal::AdamWProbe;
using neuralforge::detail::metal::CommandProbe;

using Parameters = std::array<Parameter<float>, 3>;
using Gradients = std::array<Tensor<float>, 3>;
constexpr std::size_t width = 1027;

Parameters make_parameters(const GpuEngine& gpu, const Tensor<float>& storage) {
    const auto small = [&] { return take(Parameter<float>::from_host(gpu, shape({2, 1}), std::array{1.f, -2.f})); };
    const auto value = take(gpu.slice_view(storage, 1, 2, width));
    return {take(Parameter<float>::from_matrix(gpu, value)), small(), small()};
}

Gradients make_gradients(const GpuEngine& gpu, float scale) {
    const auto padded = take(gpu.generate<float>(shape({1, width + 2}), [scale, i = 0u]() mutable {
        return scale * (static_cast<float>(i++ % 13) - 6.f) * .125f;
    }));
    const auto shared = take(gpu.from_host<float>(shape({2, 1}), std::array{scale, -.5f * scale}));
    return {take(gpu.slice_view(padded, 1, 1, width)), shared, shared};
}

void compare(const GpuEngine& gpu, const Parameters& params, const Parameters& control) {
    for (std::size_t i = 0; i < params.size(); ++i) {
        const auto actual = read(gpu, params[i].value());
        const auto expected = read(gpu, control[i].value());
        for (std::size_t j = 0; j < expected.size(); ++j) {
            check(std::abs(actual[j] - expected[j]) < 1e-6f, "match the per-tensor AdamW baseline");
        }
        check(read(gpu, params[i].grad()) == read(gpu, control[i].grad()), "preserve accumulated gradients");
    }
}

void test_rejection(const GpuEngine& gpu, AdamW<float>& optimizer, const Parameters& params) {
    const auto before = optimizer.step_count();
    auto bad = make_gradients(gpu, -2.f);
    bad.back() = take(gpu.reshape_view(bad.front(), shape({width, 1})));
    reject(optimizer.step(gpu, bad), EngineErrorCode::shape_mismatch);
    bad.back() = params[1].value();
    reject(optimizer.step(gpu, bad), EngineErrorCode::overlapping_write);

    const auto scores = take(gpu.zeros<float>(shape({2, 1})));
    const auto invalid = take(gpu.from_host<int>(shape({1, 1}), std::array{2}));
    const auto status = gpu.with_deferred_metrics([&]() -> EngineResult<void> {
        const auto gradient = take(gpu.enqueue_log_softmax_batch(scores, invalid));
        return optimizer.step(gpu, Gradients{bad.front(), gradient, gradient});
    });
    reject(status, EngineErrorCode::invalid_argument);
    check(optimizer.step_count() == before, "failed validation must not advance the step");
}

bool test_fusion(const GpuEngine& gpu) {
    const auto dims = shape({1, width + 4});
    const std::vector<float> initial(width + 4, 2.f);
    const auto storage = take(gpu.from_host<float>(dims, initial));
    auto params = make_parameters(gpu, storage);
    auto control = make_parameters(gpu, take(gpu.from_host<float>(dims, initial)));
    constexpr std::array<std::size_t, 1> no_decay{1};
    AdamWConfig config{.learning_rate = .125, .beta1 = .5, .beta2 = .75, .epsilon = .125, .weight_decay = .25};
    auto reference = take(AdamW<float>::create(gpu, control, config, no_decay));
    AdamWProbe probe{AdamWKernel::scalar};
    config.fuse_parameters = true;
    auto optimizer = take(AdamW<float>::create(gpu, params, config, no_decay));
    if (!probe.fused()) {
        return false;
    }
    check(probe.valid() && probe.threadgroup() <= probe.max_threadgroup(), "select a supported fused threadgroup");
    {
        AdamWProbe invalid{AdamWKernel::scalar, probe.max_threadgroup() + 1};
        reject(AdamW<float>::create(gpu, params, config, no_decay), EngineErrorCode::invalid_argument);
        check(!invalid.valid() && !invalid.fused(), "reject an excessive width before preparing the fused plan");
    }

    // 绑定完成后才写入累计梯度。两个小张量共享相同的只读输入，仅中间一项免衰减。
    const auto bound = make_gradients(gpu, .25f);
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(params[i].accumulate_grad(gpu, bound[i]) && control[i].accumulate_grad(gpu, bound[i]), "set bound gradients");
    }
    auto direct = std::array{make_gradients(gpu, 1.f), make_gradients(gpu, -2.f),
                             make_gradients(gpu, 1.f), make_gradients(gpu, -2.f)};
    // 参数 0 未使用的前缀可作为另两项的只读梯度，底层分配已按可写资源登记。
    const auto padding = take(gpu.slice_view(storage, 1, 0, 2));
    direct[1][1] = take(gpu.reshape_view(padding, shape({2, 1})));
    direct[1][2] = direct[1][1];
    const auto shared = direct.back()[1];
    const auto shared_input = read(gpu, shared);
    {
        AdamWProbe baseline{AdamWKernel::scalar};
        for (std::size_t i = 0; i < direct.size(); ++i) {
            if (i == 2) {
                check(reference.step(gpu).has_value(), "reference bound step");
            }
            check(reference.step(gpu, direct[i]).has_value(), "reference direct step");
        }
        check(baseline.valid() && !baseline.fused(), "use the per-tensor kernel for the reference");
    }

    // 每步结束时销毁临时梯度，命令提交时必须仍使用各步的资源和偏移。
    {
        std::array<double, 1> device{}, wait{};
        CommandProbe timing{0, 5, device, wait};
        const auto result = gpu.with_command_batch([&]() -> EngineResult<void> {
            for (std::size_t i = 0; i < direct.size(); ++i) {
                if (i == 2) {
                    if (auto status = optimizer.step(gpu); !status) {
                        return status;
                    }
                }
                const auto gradients = std::move(direct[i]);
                if (auto status = optimizer.step(gpu, gradients); !status) {
                    return status;
                }
            }
            return {};
        });
        check(result && timing.complete() && timing.dispatches_per_sample() == 5 &&
              timing.commits_per_sample() == 1 && timing.waits_per_sample() == 1, "one fused dispatch per step and one wait per batch");
    }
    check(optimizer.step_count() == 5 && read(gpu, shared) == shared_input, "preserve reused direct gradients");
    compare(gpu, params, control);
    const auto updated = read(gpu, storage);
    check(updated[0] == 2.f && updated[1] == 2.f && updated[2] != 2.f &&
          updated[width + 2] == 2.f && updated[width + 3] == 2.f, "update the original parameter slice and preserve padding");
    check(read(gpu, params[1].value()) != read(gpu, params[2].value()), "respect per-parameter weight decay");

    test_rejection(gpu, optimizer, params);
    compare(gpu, params, control);
    check(optimizer.step(gpu) && optimizer.step_count() == 6, "resume from the last valid step");
    {
        AdamWProbe baseline{AdamWKernel::scalar};
        check(reference.step(gpu).has_value(), "resume the per-tensor reference");
    }
    compare(gpu, params, control);
    return true;
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    if (!test_fusion(*gpu)) {
        std::puts("SKIP: Fused AdamW is unavailable on this Metal device");
        return 77;
    }
    AdamWProbe probe{AdamWKernel::scalar};
    test_gpt_training(*gpu, true);
    check(probe.fused(), "fuse both GPT layers and the tied token table");
}
