#include <neuralforge/inference/generation.h>

#include <cstddef>
#include <limits>
#include <random>
#include <utility>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/model/gpt.h>

#include "generation_checks.h"

namespace {

using namespace generation_test;
using neuralforge::CpuEngine;

void test_validation(const CpuEngine& cpu) {
    std::mt19937_64 rng{42};
    auto model = take(GPT<float>::create(cpu, {5, 3, 1, 2, 4}, rng));
    const auto initial = rng;
    const auto reject = [&](const auto& result, EngineErrorCode code = EngineErrorCode::invalid_argument) {
        check(!result && result.error().code == code && rng == initial, "reject generation without advancing RNG");
    };
    const Tokens prompt{1};
    reject(generate(cpu, model, {}, 1, rng));
    reject(generate(cpu, model, Tokens{0, 5}, 0, rng));
    reject(generate(cpu, model, Tokens{5, 1, 2, 3}, 1, rng));
    reject(generate(cpu, model, prompt, 1, rng, {.temperature = -1}));
    reject(generate(cpu, model, prompt, 1, rng, {.top_k = 6}));
    reject(generate(cpu, model, prompt, std::numeric_limits<std::size_t>::max(), rng), EngineErrorCode::size_overflow);
    reject(generate(take(CpuEngine::create()), model, prompt, 1, rng), EngineErrorCode::device_mismatch);
    reject(model.forward_last(cpu, take(cpu.zeros<std::size_t>(shape({1, 0})))), EngineErrorCode::empty_reduction);
    reject(model.forward_last(cpu, take(cpu.zeros<std::size_t>(shape({1, 4})))), EngineErrorCode::shape_mismatch);
    const auto moved = std::move(model);
    reject(generate(cpu, model, prompt, 1, rng));

    // 第二个位置的非有限值只影响第二步。整次生成失败时，第一步消耗的随机数也应恢复。
    const auto params = take(moved.make_parameters(cpu));
    auto positions = params[1].value();
    auto values = read(cpu, positions);
    values[moved.config().embed_dim] = std::numeric_limits<float>::quiet_NaN();
    check(cpu.write(positions, values).has_value(), "inject non-finite second position");
    auto probe = rng;
    check(generate(cpu, moved, prompt, 1, probe).has_value() && probe != rng, "first sampling step succeeds");
    check(!generate(cpu, moved, prompt, 2, rng) && rng == initial, "restore RNG after a later step fails");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_generation<float>(cpu, true);
    test_generation<double>(cpu, false);
    test_generation<neuralforge::f16>(cpu, true);
    test_validation(cpu);
}
