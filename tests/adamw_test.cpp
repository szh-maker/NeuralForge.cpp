#include <neuralforge/optim/adamw.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/parameter.h>

#include "adamw_integration_checks.h"

namespace {

using namespace adamw_test;
using neuralforge::AdamWBinding;
using neuralforge::AdamWPlan;
using neuralforge::CpuEngine;
using neuralforge::f16;

static_assert(neuralforge::detail::SupportsAdamWPlan<CpuEngine, float>);
static_assert(std::is_move_constructible_v<AdamWPlan<float>> && !std::is_copy_constructible_v<AdamWPlan<float>>);

void test_cpu_plan(const CpuEngine& cpu, const CpuEngine& other) {
    // 两个参数和共享梯度来自同一分配中的三个不重叠切片。
    const auto source = take(cpu.from_host<float>(shape({5}), std::array{9.f, 2.f, 2.f, 2.f, -9.f}));
    const auto slice = [&](std::size_t offset) { return take(cpu.slice_view(source, 0, offset, 1)); };
    const auto first = slice(1);
    const auto second = slice(2);
    const auto shared = slice(3);
    const std::array bindings{AdamWBinding<float>{first, shared}, AdamWBinding<float>{second, shared, false}};
    reject(cpu.prepare_adamw<float>({}, true), EngineErrorCode::invalid_argument);
    auto invalid = bindings;
    invalid.back().gradient = first;
    reject(cpu.prepare_adamw<float>(invalid, true), EngineErrorCode::overlapping_write);
    invalid.back().gradient = take(cpu.reshape_view(shared, Shape{}));
    reject(cpu.prepare_adamw<float>(invalid, true), EngineErrorCode::shape_mismatch);

    auto prepared = take(cpu.prepare_adamw<float>(bindings, true));
    auto plan = std::move(prepared);
    check(plan.size() == 2, "keep all bindings when moving the plan");
    auto bad_update = first_update;
    bad_update.correction1 = 0;
    reject(cpu.adamw_multi_inplace(plan, {}, bad_update), EngineErrorCode::invalid_argument);
    reject(other.adamw_multi_inplace(plan, {}, first_update), EngineErrorCode::device_mismatch);
    reject(cpu.adamw_multi_inplace(plan, std::array{shared}, first_update), EngineErrorCode::element_count_mismatch);
    reject(cpu.adamw_multi_inplace(plan, std::array{shared, first}, first_update), EngineErrorCode::overlapping_write);
    check(read(cpu, source) == std::vector{9.f, 2.f, 2.f, 2.f, -9.f}, "preflight every binding before writing");

    check(cpu.adamw_multi_inplace(plan, {}, first_update).has_value(), "apply the CPU plan with bound gradients");
    const auto result = read(cpu, source);
    const auto delta = .125f * 2.f / 2.25f;
    check(std::abs(result[1] - (1.75f - delta)) < 1e-6f && std::abs(result[2] - (2.f - delta)) < 1e-6f,
          "retain zero moments and per-parameter decay after rejection");
    check(result[0] == 9.f && result[3] == 2.f && result[4] == -9.f, "preserve shared gradient and padding");
}

template<typename T>
void test_fused_parameters(const CpuEngine& cpu, const std::vector<std::size_t>& widths) {
    const auto size = std::accumulate(widths.begin(), widths.end(), std::size_t{2});
    const auto baseline = take(cpu.generate<T>(shape({1, size}), [i = 0]() mutable {
        return static_cast<T>(static_cast<float>(i++ % 17 - 8) * .125f);
    }));
    const auto initial = read(cpu, baseline);
    const auto fused = take(cpu.from_host<T>(shape({1, size}), initial));
    const auto source = take(cpu.from_host<T>(shape({1, size}), initial));
    std::vector<Parameter<T>> reference_params, fused_params;
    std::vector<Tensor<T>> gradients;
    std::vector<std::size_t> no_decay;
    std::size_t offset = 1;
    for (std::size_t i = 0; i < widths.size(); ++i) {
        const auto slice = [&](const Tensor<T>& buffer, std::size_t start) {
            return take(cpu.slice_view(buffer, 1, start, widths[i]));
        };
        reference_params.push_back(take(Parameter<T>::from_matrix(cpu, slice(baseline, offset))));
        fused_params.push_back(take(Parameter<T>::from_matrix(cpu, slice(fused, offset))));
        // 相同形状的小张量共享只读梯度，其余梯度切片也允许部分重叠。
        gradients.push_back(slice(source, i % 2 == 0 ? 2 : 0));
        if (i % 3 == 1) {
            no_decay.push_back(i);
        }
        offset += widths[i];
    }
    AdamWConfig config{.learning_rate = .125, .beta1 = .5, .beta2 = .75, .epsilon = .25, .weight_decay = .125};
    auto reference = take(AdamW<T>::create(cpu, reference_params, config, no_decay));
    config.fuse_parameters = true;
    auto optimizer = take(AdamW<T>::create(cpu, fused_params, config, no_decay));
    const auto bound_gradient = [&](std::size_t i) { return take(cpu.slice_view(source, 1, 1, widths[i])); };
    for (std::size_t i = 0; i < widths.size(); ++i) {
        const auto bound = bound_gradient(i);
        check(reference_params[i].accumulate_grad(cpu, bound) && fused_params[i].accumulate_grad(cpu, bound),
              "populate bound gradients after plan creation");
    }
    for (std::size_t step = 0; step < 4; ++step) {
        if (step == 2) {
            auto invalid = gradients;
            invalid.back() = fused_params.back().value();
            reject(optimizer.step(cpu, invalid), EngineErrorCode::overlapping_write);
            check(optimizer.step_count() == step && read(cpu, fused) == read(cpu, baseline), "reject the last gradient before updating");
        }
        if (step % 2 == 0) {
            check(reference.step(cpu, gradients) && optimizer.step(cpu, gradients), "update with shared direct gradients");
        } else {
            check(reference.step(cpu) && optimizer.step(cpu), "resume with bound gradients");
        }
        check(optimizer.step_count() == step + 1, "advance once per successful group update");
        const auto actual = read(cpu, fused);
        check(actual == read(cpu, baseline), "match per-parameter updates across block boundaries");
        check(actual.front() == initial.front() && actual.back() == initial.back(), "preserve CPU plan padding");
        check(read(cpu, source) == initial, "leave shared direct gradients unchanged");
    }
    for (std::size_t i = 0; i < widths.size(); ++i) {
        check(read(cpu, fused_params[i].grad()) == read(cpu, bound_gradient(i)), "leave bound gradients unchanged");
    }
}

void test_config(const CpuEngine& cpu) {
    const std::array params{take(Parameter<float>::from_host(cpu, Shape{}, std::array{1.f}))};
    const auto invalid = [&](AdamWConfig config) {
        reject(AdamW<float>::create(cpu, params, config), EngineErrorCode::invalid_argument);
    };
    for (const auto field : {&AdamWConfig::learning_rate, &AdamWConfig::beta1, &AdamWConfig::beta2,
                             &AdamWConfig::epsilon, &AdamWConfig::weight_decay}) {
        for (const double value : {-0.01, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
            AdamWConfig config;
            config.*field = value;
            invalid(config);
        }
    }
    for (const auto rate : {0., 1e-60, 1e60}) {
        invalid({.learning_rate = rate});
        invalid({.epsilon = rate});
    }
    for (const auto beta : {1., 1.5, 1. - 1e-12}) {
        invalid({.beta1 = beta});
        invalid({.beta2 = beta});
    }
    auto optimizer = take(AdamW<float>::create(cpu, params, {.beta1 = 0., .beta2 = 0., .weight_decay = 0.}));
    check(optimizer.step(cpu) && read(cpu, params[0].value()) == std::vector<float>{1.f}, "accept zero betas and decay");
}

template<typename T>
void test_state(const CpuEngine& cpu, bool fused) {
    using Acc = accumulator_t<T>;
    const auto make_params = [&](const auto& a, const auto& b) {
        return std::array{take(Parameter<T>::from_host(cpu, shape({1, 2}), a)), take(Parameter<T>::from_host(cpu, Shape{}, b))};
    };
    const auto params = make_params(std::array<T, 2>{1, 2}, std::array<T, 1>{-1});
    const std::array values{params.front().value(), params.back().value()};
    const AdamWConfig config{.learning_rate = .0100001, .beta1 = .5, .beta2 = .75, .weight_decay = .3, .fuse_parameters = fused};
    auto source = take(AdamW<T>::create(cpu, params, config, std::array<std::size_t, 1>{1}));
    const auto zero = take(source.state(cpu, values));
    check(zero.step == 0 && zero.moments == std::vector<Acc>(6), "zero initial moments");
    const std::array grads{take(cpu.from_host<T>(shape({1, 2}), std::array<T, 2>{-1, 2})),
                           take(cpu.from_host<T>(Shape{}, std::array<T, 1>{3}))};
    check(source.step(cpu, grads).has_value(), "step before exporting AdamW state");
    auto snapshot = take(source.state(cpu, values));
    check(snapshot.step == 1 && snapshot.no_decay == std::vector<std::size_t>{1} &&
          snapshot.moments == std::vector<Acc>{-.5, 1, 1.5, .25, 1, 2.25}, "first moments followed by second moments");
    const auto resumed_params = make_params(read(cpu, values[0]), read(cpu, values[1]));
    const std::array resumed_values{resumed_params[0].value(), resumed_params[1].value()};
    auto resumed = take(AdamW<T>::from_state(cpu, resumed_params, snapshot));
    check(resumed.step_count() == 1 && resumed.config().learning_rate == config.learning_rate &&
          resumed.config().fuse_parameters == fused, "preserve exact configuration and step count");
    snapshot.moments.clear();
    check(source.step(cpu) && resumed.step(cpu), "resume with zero gradients and independent moments");
    const auto expected = take(source.state(cpu, values));
    const auto actual = take(resumed.state(cpu, resumed_values));
    check(actual.step == 2 && expected.no_decay == actual.no_decay && expected.moments == actual.moments &&
          read(cpu, values[0]) == read(cpu, resumed_values[0]) && read(cpu, values[1]) == read(cpu, resumed_values[1]),
          "restored state reproduces the next update");
}

void test_invalid_state(const CpuEngine& cpu, const CpuEngine& other) {
    const auto source = take(cpu.from_host<float>(shape({1, 4}), std::array{1.f, 2.f, 3.f, 4.f}));
    const auto slice = [&](std::size_t offset) { return take(cpu.slice_view(source, 1, offset, 2)); };
    const std::array values{slice(0), slice(2)};
    const std::array params{take(Parameter<float>::from_matrix(cpu, values[0])), take(Parameter<float>::from_matrix(cpu, values[1]))};
    const auto optimizer = take(AdamW<float>::create(cpu, params));
    reject(optimizer.state(cpu, {}), EngineErrorCode::element_count_mismatch);
    reject(optimizer.state(other, values), EngineErrorCode::device_mismatch);
    reject(optimizer.state(cpu, std::array{values[1], values[0]}), EngineErrorCode::invalid_argument);
    reject(optimizer.state(cpu, std::array{values[0], slice(1)}), EngineErrorCode::invalid_argument);
    reject(optimizer.state(cpu, std::array{take(cpu.clone(values[0])), values[1]}), EngineErrorCode::invalid_argument);
    reject(optimizer.state(cpu, std::array{values[0], take(cpu.reshape_view(values[1], shape({2, 1})))}), EngineErrorCode::shape_mismatch);

    const auto original = take(optimizer.state(cpu, values));
    const auto invalid = [&](auto change, EngineErrorCode code = EngineErrorCode::invalid_argument) {
        auto snapshot = original;
        change(snapshot);
        reject(AdamW<float>::from_state(cpu, params, snapshot), code);
    };
    invalid([](auto& s) { s.moments.pop_back(); }, EngineErrorCode::element_count_mismatch);
    invalid([](auto& s) { s.moments.push_back(0.f); }, EngineErrorCode::element_count_mismatch);
    invalid([](auto& s) { s.no_decay = {2}; });
    invalid([](auto& s) { s.no_decay = {0, 0}; });
    invalid([](auto& s) { s.no_decay = {1, 0}; });
    invalid([](auto& s) { s.config.beta1 = 1; });
    invalid([](auto& s) { s.moments.front() = 1; });
    invalid([](auto& s) { s.step = 1; s.moments.front() = std::numeric_limits<float>::quiet_NaN(); });
    invalid([](auto& s) { s.step = 1; s.moments.back() = std::numeric_limits<float>::infinity(); });
    invalid([](auto& s) { s.step = 1; s.moments.back() = -1; });
    check(read(cpu, source) == std::vector<float>{1, 2, 3, 4}, "rejected restores preserve the model");
}

void test_half_precision_moments(const CpuEngine& cpu) {
    // 最小 f16 次正规数的半值和平方都无法用 f16 保存，第二步仍应保留两项历史。
    const std::array params{take(Parameter<f16>::from_host(cpu, Shape{}, std::array{f16{1}}))};
    const std::array grads{take(cpu.from_host<f16>(Shape{}, std::array{f16::min_subnormal()}))};
    const AdamWConfig config{.learning_rate = 1., .beta1 = .5, .beta2 = .5, .epsilon = 0x1p-24, .weight_decay = 0.};
    auto optimizer = take(AdamW<f16>::create(cpu, params, config));
    check(optimizer.step(cpu, grads) && read(cpu, params[0].value()).front() == f16{.5f}, "use float moments for f16");
    const auto expected = f16{.5f - 1.f / (3.f + std::sqrt(3.f))};
    check(optimizer.step(cpu) && read(cpu, params[0].value()).front() == expected, "preserve float moments between steps");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create(4));
    test_config(cpu);
    test_steps<double>(cpu, 1e-14);
    test_steps<float>(cpu, 1e-6);
    test_steps<f16>(cpu, 0.);
    test_half_precision_moments(cpu);
    test_no_decay(cpu);
    const auto other = take(CpuEngine::create());
    test_state<float>(cpu, false);
    test_state<float>(cpu, true);
    test_state<f16>(cpu, true);
    test_state<double>(cpu, true);
    test_invalid_state(cpu, other);
    test_validation(cpu, other);
    test_engine_update(cpu, other);
    test_cpu_plan(cpu, other);
    // 同时覆盖恰好落在分块边界、跨多个分块以及大量小张量共用的最后一个短块。
    std::vector<std::size_t> widths{2047, 1, 8193, 6143, 16383};
    widths.insert(widths.end(), 96, 3);
    test_fused_parameters<float>(cpu, {2051});
    test_fused_parameters<float>(other, widths);
    test_fused_parameters<float>(cpu, widths);
    test_fused_parameters<double>(cpu, widths);
    test_fused_parameters<f16>(cpu, widths);
    test_gpt_training(cpu);
    test_gpt_training(cpu, true);
}
