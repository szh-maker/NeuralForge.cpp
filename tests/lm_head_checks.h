#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <random>
#include <source_location>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/engine/engine_result.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/nn/embedding.h>
#include <neuralforge/nn/lm_head.h>
#include <neuralforge/optim/sgd.h>

#include "attention_test_support.h"

namespace lm_head_test {

using namespace attention_test_support;
using neuralforge::LMHead;

inline void reject(const auto& result, EngineErrorCode code, std::source_location where = std::source_location::current()) {
    check(!result && result.error().code == code, "LMHead validation error", where);
}

template<typename T, typename Engine>
void test_projection(const Engine& engine) {
    // X、W 和 dY 均带非零偏移。所有点积和梯度都能由 f16 精确表示。
    const auto offset = [&](const Shape& dims, std::vector<T> values) {
        values.insert(values.begin(), T{17});
        const auto padded = take(engine.template from_host<T>(shape({values.size()}), values));
        return take(engine.reshape_view(take(engine.slice_view(padded, 0, 1, dims.numel())), dims));
    };
    const auto x = offset(shape({2, 3, 2}), {1, 0, -1, 1, 1, -1, 2, 1, -1, -2, 2, -2});
    const auto weight = offset(shape({3, 2}), {1, 2, -2, 1, 0, -1});
    const auto dy = offset(shape({2, 3, 3}), {0, 1, 2, -1, 2, -1, 3, -1, 1, 1, -1, 0, 0, 1, 0, -1, 0, -1});
    const std::vector<T> expected{1, -2, 0, 1, 3, -1, -1, -3, 1, 4, -3, -1, -5, 0, 2, -2, -6, 2};
    const auto head = take(LMHead<T>::create(engine, weight));
    auto pass = take(head.forward_train(engine, x));
    const auto output = std::move(pass.output);
    const auto inference = take(head.forward(engine, x));
    for (const auto* result : {&inference, &output}) {
        check(result->layout().shape() == dy.layout().shape() && result->layout().is_contiguous() &&
              engine.check_disjoint(*result, x) && read(engine, *result) == expected, "project each token onto vocabulary rows");
    }

    const auto columns = take(head.logits_view(engine, output));
    check(columns.layout().shape() == shape({3, 6}) &&
          read(engine, columns) == std::vector<T>{1, 1, -1, 4, -5, -2, -2, 3, -3, -3, 0, -6, 0, -1, 1, -1, 2, 2},
          "one column per token in batch-major order");
    reject(engine.check_disjoint(take(engine.transpose_view(columns)), output), EngineErrorCode::overlapping_write);
    const auto labels = take(engine.template from_host<int>(shape({1, 6}), std::array{0, 1, 2, 0, 2, 2}));
    const auto batch = take(neuralforge::CrossEntropyLoss<T>{}.forward_backward(engine, columns, labels));
    check(batch.correct == 6, "cross entropy reads the strided vocabulary view");

    const auto verify = [&](const auto& gradients) {
        check(gradients.dx.layout().shape() == x.layout().shape() && gradients.dx.layout().is_contiguous() &&
              read(engine, gradients.dx) == std::vector<T>{-2, -1, -5, 1, 5, 4, 3, 1, -2, 1, -1, -1}, "dX = dY W");
        check(gradients.dw.layout().shape() == weight.layout().shape() && gradients.dw.layout().is_contiguous() &&
              engine.check_disjoint(gradients.dw, weight) && read(engine, gradients.dw) == std::vector<T>{4, -1, -5, 0, 2, 0},
              "dW sums contributions across batch and sequence");
    };
    const auto copy = head;
    verify(take(copy.backward(engine, pass, dy)));
    const auto strided = take(head.logits_view(engine, dy));
    verify(take(head.backward_columns(engine, pass, strided)));
    const auto dense = offset(shape({3, 6}), read(engine, strided));
    verify(take(head.backward_columns(engine, pass, dense)));

    // 用负步长和广播视图分别验证列顺序与重复列的梯度累加。
    const auto reversed = offset(shape({3, 6}), read(engine, take(engine.slice_view(dense, 1, 5, 6, -1))));
    verify(take(head.backward_columns(engine, pass, take(engine.slice_view(reversed, 1, 5, 6, -1)))));
    const auto ones = take(engine.broadcast_view(offset(shape({1, 1}), {1}), shape({3, 6})));
    const auto repeated = take(head.backward_columns(engine, pass, ones));
    check(read(engine, repeated.dx) == std::vector<T>{-1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2} &&
          read(engine, repeated.dw) == std::vector<T>{4, -3, 4, -3, 4, -3}, "broadcast column gradients");

    for (const auto& dims : {shape({0, 3, 2}), shape({2, 0, 2})}) {
        const auto empty = take(head.forward_train(engine, take(engine.template zeros<T>(dims))));
        const auto matrix = take(head.logits_view(engine, empty.output));
        check(empty.output.layout().shape() == shape({dims.dimensions()[0], dims.dimensions()[1], 3}) &&
              matrix.layout().shape() == shape({3, 0}), "empty token dimensions");
        const auto gradients = take(head.backward(engine, empty, empty.output));
        const auto flat = take(head.backward_columns(engine, empty, matrix));
        check(gradients.dx.layout().shape() == dims && flat.dx.layout().shape() == dims &&
              read(engine, gradients.dw) == std::vector<T>(6) && read(engine, flat.dw) == std::vector<T>(6),
              "empty tokens give zero weight gradient");
    }
}

template<typename Engine>
void test_tied_update(const Engine& engine) {
    // 两个位置引用同一行，查表和词表投影分别贡献一份梯度。
    const std::vector<float> initial{1, 0, 0, 1, -1, 0};
    const auto weight = take(engine.template from_host<float>(shape({3, 2}), initial));
    const auto embedding = take(neuralforge::Embedding<float>::create(engine, weight));
    const auto head = take(LMHead<float>::tie(engine, embedding));
    auto params = take(embedding.make_parameters(engine));
    const auto ids = take(engine.template from_host<std::size_t>(shape({1, 2}), std::array<std::size_t, 2>{1, 1}));
    const auto labels = take(engine.template from_host<int>(shape({1, 2}), std::array{0, 2}));
    const auto tokens = take(embedding.forward_train(engine, ids));
    const auto pass = take(head.forward_train(engine, tokens.output));
    const auto columns = take(head.logits_view(engine, pass.output));
    const auto batch = take(neuralforge::CrossEntropyLoss<float>{}.forward_backward(engine, columns, labels));
    const auto projected = take(head.backward_columns(engine, pass, batch.gradient));
    const auto lookup = take(embedding.backward(engine, tokens, projected.dx));
    check(params[0].accumulate_grad(engine, projected.dw) && params[0].accumulate_grad(engine, lookup), "accumulate tied gradients");
    const auto optimizer = take(neuralforge::SGD<float>::create(0.25f));
    check(optimizer.step(engine, params[0]).has_value(), "update the embedding parameter once");
    const auto after = read(engine, head.weight());
    check(after != initial && after == read(engine, embedding.weight()), "both layers observe the update");
    const auto a = read(engine, projected.dw), b = read(engine, lookup);
    // 两个位置的得分均为 [0,1,0]，标签均不选第 1 行。两条路径在 W[1,1] 的导数均为 p₁。
    const auto probability = 1.f / (1.f + 2.f * std::exp(-1.f));
    check(std::abs(a[3] - probability) < 1e-6f && std::abs(b[3] - probability) < 1e-6f, "both paths contribute to W[1,1]");
    for (std::size_t i = 0; i < after.size(); ++i) {
        check(std::abs(after[i] - (initial[i] - 0.25f * (a[i] + b[i]))) < 1e-6f, "apply both contributions exactly once");
    }
}

template<typename Engine>
void test_validation(const Engine& engine, const Engine& other) {
    using Head = LMHead<float>;
    static_assert(!std::is_copy_constructible_v<Head::TrainingPass>);
    std::mt19937_64 rng{37};
    const auto head = take(Head::create(engine, 5, 4, rng));
    const auto x = take(engine.template zeros<float>(shape({2, 3, 4})));
    auto original = take(head.forward_train(engine, x));
    const auto pass = std::move(original);
    const auto& dy = pass.output;
    const auto columns = take(head.logits_view(engine, dy));
    reject(head.backward(engine, original, dy), EngineErrorCode::invalid_argument);
    reject(head.backward_columns(engine, original, columns), EngineErrorCode::invalid_argument);
    const auto second = take(Head::create(engine, head.weight()));
    reject(second.backward(engine, pass, dy), EngineErrorCode::invalid_argument);
    reject(second.backward_columns(engine, pass, columns), EngineErrorCode::invalid_argument);
    reject(Head::create(engine, take(engine.template zeros<float>(shape({0, 4})))), EngineErrorCode::invalid_argument);
    reject(Head::create(engine, take(engine.transpose_view(head.weight()))), EngineErrorCode::unsupported_layout);
    reject(head.forward(engine, columns), EngineErrorCode::layout_error);
    reject(head.forward(engine, dy), EngineErrorCode::shape_mismatch);
    reject(head.forward_train(engine, take(engine.slice_view(x, 1, 2, 3, -1))), EngineErrorCode::unsupported_layout);
    reject(head.logits_view(engine, x), EngineErrorCode::shape_mismatch);
    reject(head.backward(engine, pass, columns), EngineErrorCode::layout_error);
    reject(head.backward(engine, pass, take(engine.reshape_view(dy, shape({3, 2, 5})))), EngineErrorCode::shape_mismatch);
    reject(head.backward(engine, pass, take(engine.slice_view(dy, 1, 2, 3, -1))), EngineErrorCode::unsupported_layout);
    reject(head.backward_columns(engine, pass, dy), EngineErrorCode::layout_error);
    reject(head.backward_columns(engine, pass, take(engine.transpose_view(columns))), EngineErrorCode::shape_mismatch);
    reject(Head::create(other, head.weight()), EngineErrorCode::device_mismatch);
    reject(head.make_parameters(other), EngineErrorCode::device_mismatch);
    reject(head.forward(other, x), EngineErrorCode::device_mismatch);
    reject(head.logits_view(other, dy), EngineErrorCode::device_mismatch);
    const auto foreign = take(other.template zeros<float>(dy.layout().shape()));
    reject(head.logits_view(other, foreign), EngineErrorCode::device_mismatch);
    reject(head.backward(engine, pass, foreign), EngineErrorCode::device_mismatch);
    reject(head.backward_columns(engine, pass, take(other.template zeros<float>(columns.layout().shape()))), EngineErrorCode::device_mismatch);

    auto source = take(neuralforge::Embedding<float>::create(engine, head.weight()));
    const auto embedding = std::move(source);
    reject(Head::tie(engine, source), EngineErrorCode::invalid_argument);
    reject(Head::tie(other, embedding), EngineErrorCode::device_mismatch);
    const auto tied = take(Head::tie(engine, embedding));
    check(tied.tied() && !head.tied(), "explicit tie distinguishes shared training parameters");
    reject(tied.make_parameters(engine), EngineErrorCode::invalid_argument);
    reject(engine.check_disjoint(tied.weight(), embedding.weight()), EngineErrorCode::overlapping_write);
}

} // namespace lm_head_test
