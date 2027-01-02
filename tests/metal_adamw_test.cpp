#include <neuralforge/optim/adamw.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <span>
#include <vector>

#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/gpu_engine.h>
#include <neuralforge/nn/parameter.h>

#include "adamw_integration_checks.h"

namespace {

using namespace adamw_test;
using neuralforge::GpuEngine;

template<typename T>
concept CreatesMetalAdamW = requires(const GpuEngine& engine, std::span<const Parameter<T>> params) {
    AdamW<T>::create(engine, params);
};

static_assert(CreatesMetalAdamW<float>);
static_assert(!CreatesMetalAdamW<double>);
static_assert(!CreatesMetalAdamW<neuralforge::f16>);

void test_command_batch(const GpuEngine& gpu) {
    const auto dims = shape({1, 1, 257});
    const std::vector<float> values(257, 2.f);
    const std::array params{take(Parameter<float>::from_host(gpu, dims, values))};
    const std::array gradients{take(gpu.from_host<float>(dims, values))};
    const AdamWConfig config{.learning_rate = .125, .beta1 = .5, .beta2 = .75, .epsilon = .125, .weight_decay = .25};
    auto optimizer = take(AdamW<float>::create(gpu, params, config));
    const auto status = gpu.with_command_batch([&]() -> neuralforge::EngineResult<void> {
        if (auto first = optimizer.step(gpu, gradients); !first) {
            return first;
        }
        return optimizer.step(gpu);
    });
    check(status && optimizer.step_count() == 2, "encode two dependent steps in one command batch");
    const double first = 2. * .96875 - .125 * 2. / (2. + .125);
    const double expected = first * .96875 - .125 * (2. / 3.) / (std::sqrt(12. / 7.) + .125);
    for (const auto x : read(gpu, params[0].value())) {
        check(std::abs(x - expected) < 1e-6, "batched update reads the previous moments and covers the final thread");
    }
}

void test_deferred_validation(const GpuEngine& gpu) {
    const auto dims = shape({2, 1});
    const auto scores = take(gpu.zeros<float>(dims));
    const auto label = take(gpu.from_host<int>(shape({1, 1}), std::array{1}));
    const auto invalid = take(gpu.from_host<int>(shape({1, 1}), std::array{2}));
    const auto make_params = [&] { return std::array{take(Parameter<float>::from_host(gpu, dims, std::array{1.f, 2.f}))}; };
    const auto params = make_params();
    const auto control = make_params();
    auto optimizer = take(AdamW<float>::create(gpu, params));
    auto reference = take(AdamW<float>::create(gpu, control));
    const neuralforge::CrossEntropyLoss<float> loss;
    const auto train = [&](const Tensor<int>& target) {
        return gpu.with_deferred_metrics([&]() -> neuralforge::EngineResult<void> {
            const auto gradient = take(loss.backward_deferred(gpu, scores, target));
            return optimizer.step(gpu, std::array{gradient});
        });
    };
    reject(train(invalid), EngineErrorCode::invalid_argument);
    check(optimizer.step_count() == 0 && read(gpu, params[0].value()) == read(gpu, control[0].value()),
          "reject invalid labels before updating weights or advancing the step");
    const auto totals = take(train(label));
    const auto gradient = take(loss.forward_backward(gpu, scores, label)).gradient;
    check(reference.step(gpu, std::array{gradient}) && totals.total == 1 && optimizer.step_count() == 1,
          "count the valid step and collect metrics once");
    check(read(gpu, params[0].value()) == read(gpu, control[0].value()), "retry uses the original moments");
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_steps<float>(*gpu, 1e-6);
    test_command_batch(*gpu);
    test_no_decay(*gpu);
    const auto other = take(GpuEngine::create(gpu->device()));
    test_validation(*gpu, other);
    test_engine_update(*gpu, other);
    test_deferred_validation(*gpu);
    test_gpt_training(*gpu);
    test_gpt_training(*gpu, true);
}
