#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <source_location>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/parameter.h>
#include <neuralforge/optim/adamw.h>

#include "attention_test_support.h"

namespace adamw_test {

using namespace attention_test_support;
using neuralforge::AdamW;
using neuralforge::AdamWConfig;
using neuralforge::Parameter;
using neuralforge::accumulator_t;

inline void reject(const auto& result, EngineErrorCode code, std::source_location where = std::source_location::current()) {
    check(!result && result.error().code == code, "AdamW validation error", where);
}

template<typename T, typename Engine>
void test_steps(const Engine& engine, double tolerance) {
    static_assert(!std::is_copy_constructible_v<AdamW<T>> && std::is_move_constructible_v<AdamW<T>>);
    constexpr AdamWConfig config{.learning_rate = 0.125, .beta1 = 0.5, .beta2 = 0.75, .epsilon = 0.25, .weight_decay = 0.125};
    constexpr std::array<std::array<double, 4>, 4> history{{
        {1, -2, 0, 3}, {-2, 1, 0, 0}, {0, 0, 0, 0}, {0.25, -0.5, 2, -1}
    }};
    std::array<double, 4> weights{1, 2, -3, -1};
    const auto buffer = take(engine.template from_host<T>(shape({1, 5}), std::array<T, 5>{11, 1, 2, -3, 22}));
    auto matrix = take(Parameter<T>::from_matrix(engine, take(engine.slice_view(buffer, 1, 1, 3))));
    auto scalar = take(Parameter<T>::from_host(engine, Shape{}, std::array<T, 1>{-1}));
    // 绑定后原参数列表可以销毁。更新仍应反映在外部的参数和切片上。
    auto optimizer = take(AdamW<T>::create(engine, std::array{matrix, scalar}, config));
    check(optimizer.step_count() == 0, "start at step zero");
    for (std::size_t step = 0; step < history.size(); ++step) {
        const auto& row = history[step];
        const auto convert = [](double x) { return static_cast<T>(static_cast<accumulator_t<T>>(x)); };
        const std::array<T, 4> padded{99, convert(row[0]), convert(row[1]), convert(row[2])};
        const auto source = take(engine.template from_host<T>(shape({1, 4}), padded));
        const auto dw = take(engine.slice_view(source, 1, 1, 3));
        const auto db = take(engine.template from_host<T>(Shape{}, std::array<T, 1>{convert(row[3])}));
        if (step == 0) {
            check(matrix.accumulate_grad(engine, dw) && scalar.accumulate_grad(engine, db), "store first gradients");
            check(optimizer.step(engine).has_value(), "step with accumulated gradients");
        } else {
            check(optimizer.step(engine, std::array{dw, db}).has_value(), "step with direct gradients");
            std::array<T, 4> actual{};
            check(engine.read(source, actual) && actual == padded && read(engine, db).front() == convert(row[3]),
                  "direct gradients are read-only");
        }
        check(optimizer.step_count() == step + 1, "advance once for the whole group");
        check(read(engine, matrix.grad()) == std::vector<T>{1, -2, 0} && read(engine, scalar.grad()) == std::vector<T>{3},
              "accumulated gradients are preserved");
        const auto updated = read(engine, buffer);
        check(updated.front() == T{11} && updated.back() == T{22}, "update only the bound slice");
        const auto bias = read(engine, scalar.value()).front();
        for (std::size_t i = 0; i < weights.size(); ++i) {
            // 从完整历史直接计算两个加权平均，独立核对递推中的偏差修正与步数。
            double m = 0, v = 0, mass1 = 0, mass2 = 0;
            for (std::size_t j = 0; j <= step; ++j) {
                const auto a = std::pow(config.beta1, static_cast<double>(step - j));
                const auto b = std::pow(config.beta2, static_cast<double>(step - j));
                m += a * history[j][i];
                v += b * history[j][i] * history[j][i];
                mass1 += a;
                mass2 += b;
            }
            const auto direction = (m / mass1) / (std::sqrt(v / mass2) + config.epsilon);
            const auto next = weights[i] - config.learning_rate * (direction + config.weight_decay * weights[i]);
            weights[i] = static_cast<accumulator_t<T>>(convert(next));
            const auto actual = i == 3 ? bias : updated[i + 1];
            check(std::abs(static_cast<accumulator_t<T>>(actual) - weights[i]) <= tolerance, "AdamW weighted mean reference");
        }
    }
}

template<typename Engine>
void test_no_decay(const Engine& engine) {
    const auto make_param = [&] { return take(Parameter<float>::from_host(engine, Shape{}, std::array{2.f})); };
    const std::array params{make_param(), make_param(), make_param()};
    const AdamWConfig config{.learning_rate = .25, .beta1 = 0., .beta2 = 0., .epsilon = 1., .weight_decay = .5};
    reject(AdamW<float>::create(engine, params, config, std::array{params.size()}), EngineErrorCode::invalid_argument);
    auto optimizer = take(AdamW<float>::create(engine, params, config, std::array<std::size_t, 1>{1}));
    check(optimizer.step(engine).has_value(), "zero gradient applies only weight decay");
    for (std::size_t i = 0; i < params.size(); ++i) {
        check(read(engine, params[i].value()).front() == (i == 1 ? 2.f : 1.75f), "exclude only the middle parameter");
    }
    const auto g = take(engine.template from_host<float>(Shape{}, std::array{1.f}));
    check(optimizer.step(engine, std::array{g, g, g}).has_value(), "share read-only gradients across parameters");
    for (std::size_t i = 0; i < params.size(); ++i) {
        const auto expected = i == 1 ? 2.f - .125f : 1.75f * .875f - .125f;
        check(std::abs(read(engine, params[i].value()).front() - expected) < 1e-6f, "no_decay still applies the adaptive step");
    }
}

template<typename Engine>
void test_storage_intervals(const Engine& engine) {
    using Binding = neuralforge::AdamWBinding<float>;
    // 权重 [1,4)、[4,7)、[12,17) 乱序绑定，中间的 [7,12) 供多个梯度交叠读取。
    const std::vector<float> initial{9, 2, 2, 2, 2, 2, 2, 1, -1, 1, 1, 1, 2, 2, 2, 2, 2, 9, 9};
    const auto storage = take(engine.template from_host<float>(shape({initial.size()}), initial));
    const auto separate = take(engine.template zeros<float>(shape({3})));
    const auto slice = [&](std::size_t start, std::size_t size) { return take(engine.slice_view(storage, 0, start, size)); };
    const std::array bindings{Binding{slice(12, 5), slice(7, 5)}, Binding{slice(1, 3), slice(7, 3)},
                              Binding{separate, slice(8, 3)}, Binding{slice(4, 3), slice(9, 3)}};
    auto invalid = bindings;
    for (const auto start : {2u, 13u}) {
        invalid[1].value = slice(start, 3);
        reject(engine.template prepare_adamw<float>(invalid), EngineErrorCode::overlapping_write);
    }
    invalid = bindings;
    invalid.back().gradient = slice(10, 3);
    reject(engine.template prepare_adamw<float>(invalid), EngineErrorCode::overlapping_write);
    invalid.back().gradient = slice(7, 0);
    reject(engine.template prepare_adamw<float>(invalid), EngineErrorCode::shape_mismatch);

    auto prepared = take(engine.template prepare_adamw<float>(bindings));
    auto plan = std::move(prepared);
    constexpr neuralforge::AdamWUpdate<float> update{.5f, .75f, .5f, .25f, .25f, 1.f, 1.f};
    std::array gradients{slice(7, 5), slice(9, 3), slice(8, 3), slice(7, 3)};
    // 空梯度没有地址区间，已移走的张量也不能读取布局。
    gradients.back() = std::move(*invalid.back().gradient);
    reject(engine.template prepare_adamw<float>(invalid), EngineErrorCode::invalid_tensor);
    reject(engine.adamw_multi_inplace(plan, gradients, update), EngineErrorCode::shape_mismatch);
    invalid.back().gradient = std::move(gradients.back());
    reject(engine.adamw_multi_inplace(plan, gradients, update), EngineErrorCode::invalid_tensor);
    // 末项分别从左侧、内部、右侧碰到第一项的权重。
    for (const auto start : {10u, 13u, 16u}) {
        gradients.back() = slice(start, 3);
        reject(engine.adamw_multi_inplace(plan, gradients, update), EngineErrorCode::overlapping_write);
    }
    check(read(engine, storage) == initial && read(engine, separate) == std::vector<float>(3), "preflight all storage intervals");
    gradients.back() = slice(7, 3);
    check(engine.adamw_multi_inplace(plan, gradients, update).has_value(), "retry a moved plan with overlapping read-only slices");
    constexpr float down = 1.875f, up = 2.125f;
    const std::vector<float> expected{9, down, down, down, down, up, down, 1, -1, 1, 1, 1, down, up, down, down, down, 9, 9};
    check(read(engine, storage) == expected && read(engine, separate) == std::vector{.125f, -.125f, -.125f},
          "preserve binding order, gradients and gaps after rejecting overlapping writes");
}

template<typename Engine>
void test_direct(const Engine& engine, const Engine& other) {
    using Optimizer = AdamW<float>;
    using Binding = neuralforge::AdamWBinding<float>;
    const auto square = shape({2, 2});
    const auto make_value = [&] { return take(engine.template from_host<float>(square, std::array{1.f, 2.f, 3.f, 4.f})); };
    const std::array values{make_value(), make_value()};
    const auto gradient = make_value();
    reject(Optimizer::create_direct(engine, {}), EngineErrorCode::invalid_argument);
    reject(Optimizer::create_direct(other, values), EngineErrorCode::device_mismatch);
    reject(Optimizer::create_direct(engine, std::array{values[0], values[0]}), EngineErrorCode::overlapping_write);
    reject(Optimizer::create_direct(engine, std::array{take(engine.transpose_view(values[0]))}), EngineErrorCode::unsupported_layout);
    const std::array mixed{Binding{values[0]}, Binding{values[1], gradient}};
    reject(engine.template prepare_adamw<float>(mixed), EngineErrorCode::invalid_argument);
    auto moved = values;
    auto live = std::move(moved.back());
    reject(Optimizer::create_direct(engine, moved), EngineErrorCode::invalid_tensor);

    const std::array gradients{gradient, live};
    constexpr std::array<std::size_t, 1> no_decay{1};
    for (bool fused : {false, true}) {
        const AdamWConfig config{.learning_rate = .125, .weight_decay = .5, .fuse_parameters = fused};
        const std::array weights{make_value(), make_value()};
        auto optimizer = take(Optimizer::create_direct(engine, weights, config, no_decay));
        const std::array control{take(Parameter<float>::from_matrix(engine, make_value())),
                                 take(Parameter<float>::from_matrix(engine, make_value()))};
        auto reference = take(Optimizer::create(engine, control, config, no_decay));
        check(optimizer.step(engine, gradients) && reference.step(engine, gradients), "update both binding modes");
        const auto before = take(optimizer.state(engine, weights));
        reject(optimizer.step(engine), EngineErrorCode::invalid_argument);
        reject(optimizer.step(engine, std::array{gradient, weights[0]}), EngineErrorCode::overlapping_write);
        const auto after = take(optimizer.state(engine, weights));
        check(after.step == 1 && before.moments == after.moments && std::ranges::equal(after.no_decay, no_decay),
              "rejected direct steps preserve optimizer state");
        for (std::size_t i = 0; i < weights.size(); ++i) {
            check(read(engine, weights[i]) == read(engine, control[i].value()), "direct and bound weights agree");
        }
    }
}

template<typename Engine>
void test_validation(const Engine& engine, const Engine& other) {
    test_direct(engine, other);
    test_storage_intervals(engine);
    using Optimizer = AdamW<float>;
    using Param = Parameter<float>;
    const auto square = shape({2, 2});
    const auto make_params = [&] {
        const auto storage = take(engine.template from_host<float>(shape({4, 2}), std::array{0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f}));
        return std::array{take(Param::from_matrix(engine, take(engine.slice_view(storage, 0, 0, 2)))),
                          take(Param::from_matrix(engine, take(engine.slice_view(storage, 0, 2, 2))))};
    };
    const auto params = make_params();
    reject(Optimizer::create(engine, {}), EngineErrorCode::invalid_argument);
    const auto empty = take(Param::from_host(engine, shape({0, 2}), {}));
    reject(Optimizer::create(engine, std::array{empty}), EngineErrorCode::invalid_argument);
    reject(Optimizer::create(other, params), EngineErrorCode::device_mismatch);
    reject(Optimizer::create(engine, std::array{params[0], params[0]}), EngineErrorCode::overlapping_write);
    const auto alias = take(Param::from_matrix(engine, params[0].grad()));
    reject(Optimizer::create(engine, std::array{params[0], alias}), EngineErrorCode::overlapping_write);
    reject(Optimizer::create(engine, std::array{alias, params[0]}), EngineErrorCode::overlapping_write);

    const auto control = make_params();
    auto optimizer = take(Optimizer::create(engine, params));
    auto reference = take(Optimizer::create(engine, control));
    const auto a = take(engine.template from_host<float>(square, std::array{1.f, 2.f, 3.f, 4.f}));
    const auto b = take(engine.template from_host<float>(square, std::array{-1.f, -2.f, -3.f, -4.f}));
    const std::array gradients{a, b};
    check(optimizer.step(engine, gradients) && reference.step(engine, gradients), "prime both sets of moments");

    // 将错误放在最后一项，确保校验完整批次后再更改第一项。
    reject(optimizer.step(other), EngineErrorCode::device_mismatch);
    reject(optimizer.step(engine, {}), EngineErrorCode::element_count_mismatch);
    reject(optimizer.step(engine, std::span{gradients}.first(1)), EngineErrorCode::element_count_mismatch);
    const auto wrong = take(engine.reshape_view(b, shape({1, 4})));
    reject(optimizer.step(engine, std::array{b, wrong}), EngineErrorCode::shape_mismatch);
    const auto strided = take(engine.transpose_view(b));
    reject(optimizer.step(engine, std::array{b, strided}), EngineErrorCode::unsupported_layout);
    const auto foreign = take(other.template zeros<float>(square));
    reject(optimizer.step(engine, std::array{b, foreign}), EngineErrorCode::device_mismatch);
    reject(optimizer.step(engine, std::array{b, params[0].value()}), EngineErrorCode::overlapping_write);
    reject(optimizer.step(engine, std::array{params[1].value(), a}), EngineErrorCode::overlapping_write);
    const auto unchanged = [&] {
        for (std::size_t i = 0; i < params.size(); ++i) {
            check(read(engine, params[i].value()) == read(engine, control[i].value()), "no partial weight or moment updates");
        }
    };
    check(optimizer.step_count() == 1, "rejected steps do not advance the counter");
    unchanged();
    auto moved = std::move(optimizer);
    const std::array next{b, a};
    check(moved.step(engine, next) && reference.step(engine, next) && moved.step_count() == 2, "resume with original moments");
    unchanged();
}

} // namespace adamw_test
