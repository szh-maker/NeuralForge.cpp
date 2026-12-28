#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <vector>

#include <neuralforge/core/tensor_layout.h>

#include "attention_test_support.h"

namespace causal_softmax_test {

using namespace attention_test_support;

template<typename Engine>
void test_attention_chain(const Engine& engine) {
    // 单头 D = 1。最后一个键的分数很大，只有最后一个查询能看到它。
    const auto dims = shape({1, 1, 3, 1});
    const auto q = take(engine.template from_host<float>(dims, std::array{1.f, 1.f, 0.f}));
    const auto k = take(engine.template from_host<float>(dims, std::array{0.f, 1.f, 90.f}));
    const auto v = take(engine.template from_host<float>(dims, std::array{2.f, 4.f, 6.f}));
    const auto kt = take(engine.permute_view(k, {0, 1, 3, 2}));
    const auto scores = take(engine.batched_matmul(q, kt));
    const auto p = take(engine.causal_softmax(scores, 1.f));
    const auto output = take(engine.batched_matmul(p, v));
    const auto values = read(engine, output);
    check(output.layout().shape() == dims && values[0] == 2.f
          && std::abs(values[1] - (2. + 2. / (1. + std::exp(-1.)))) < 1e-6
          && std::abs(values[2] - 4.f) < 1e-6, "Q K^T, causal softmax and P V use the same key axis");
}

template<typename Engine>
void test_views(const Engine& engine) {
    constexpr std::size_t batches = 2, heads = 3, tokens = 5;
    constexpr float scale = 0.5f;
    const auto dims = shape({batches, heads, tokens, tokens});
    std::vector<float> data(3 * dims.numel(), std::numeric_limits<float>::quiet_NaN());
    std::vector<double> probabilities(dims.numel()), gradients(dims.numel());

    // 按 [B,T,H,3T] 交错存放分数、参考概率和上游梯度，前两段按键逆序存放。
    // 用去掉公共偏移的双精度指数直接求参考值，未来位置保留 NaN。
    for (std::size_t row = 0; row < dims.numel(); row += tokens) {
        const auto query = row / tokens % tokens;
        const auto head = row / (tokens * tokens);
        const auto base = ((head / heads * tokens + query) * heads + head % heads) * (3 * tokens);
        double sum = 0., weighted = 0.;
        for (std::size_t j = 0; j <= query; ++j) {
            const float score = static_cast<float>(((head + 1) * j + query) % 11);
            const float dy = static_cast<float>((head + j * j + query) % 7) - 3.f;
            data[base + tokens - 1 - j] = 10000.f + score;
            data[base + 2 * tokens + j] = dy;
            probabilities[row + j] = std::exp(0.5 * score);
            sum += probabilities[row + j];
            weighted += probabilities[row + j] * dy;
        }
        for (std::size_t j = 0; j <= query; ++j) {
            probabilities[row + j] /= sum;
            const double p = probabilities[row + j];
            data[base + 2 * tokens - 1 - j] = static_cast<float>(p);
            gradients[row + j] = scale * p * (data[base + 2 * tokens + j] - weighted / sum);
        }
    }
    const auto packed = take(engine.template from_host<float>(shape({batches, tokens, heads, 3 * tokens}), data));
    const auto view = take(engine.permute_view(packed, {0, 2, 1, 3}));
    const auto x = take(engine.slice_view(view, 3, tokens - 1, tokens, -1));
    const auto saved = take(engine.slice_view(view, 3, 2 * tokens - 1, tokens, -1));
    const auto dy = take(engine.slice_view(view, 3, 2 * tokens, tokens));
    const auto p = take(engine.causal_softmax(x, scale));
    const auto dx = take(engine.causal_softmax_backward(p, dy, scale));
    const auto shared = take(engine.causal_softmax_backward(saved, dy, scale));
    for (const auto* output : {&p, &dx, &shared}) {
        check(output->layout().shape() == dims && output->layout().is_contiguous()
              && engine.check_disjoint(*output, packed), "independent contiguous per-head output");
    }
    const auto values = read(engine, p);
    const auto grad = read(engine, dx);
    const auto alias = read(engine, shared);
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i % tokens > i / tokens % tokens) {
            check(values[i] == 0.f && grad[i] == 0.f && alias[i] == 0.f, "masked entries are exactly zero");
        } else {
            check(std::abs(values[i] - probabilities[i]) < 2e-6, "normalize each visible prefix independently");
            check(std::abs(grad[i] - gradients[i]) < 2e-6 && std::abs(alias[i] - gradients[i]) < 2e-6,
                  "include scale in the score gradient for separate and shared operands");
        }
    }
}

template<typename T = float, typename Engine>
void test_symmetric_gradient(const Engine& engine) {
    constexpr T limit = std::numeric_limits<T>::max();
    for (const std::size_t n : {3u, 7u, 8u, 101u}) {
        const auto dims = shape({1, 2, n, n});
        const auto scale = static_cast<T>(n);
        const auto x = take(engine.template zeros<T>(dims));
        const auto p = take(engine.causal_softmax(x, scale));
        const auto row = n * (n - 1);
        const auto shifted = row + n * n;
        std::vector<T> upstream(dims.numel(), 0.f);
        upstream[row] = limit;
        upstream[row + 1] = -limit;
        for (std::size_t i = 0; i < n; ++i) {
            upstream[shifted + i] = 2.f;
        }
        upstream[shifted + 1] = 1.f;
        upstream[shifted + 2] = 3.f;
        const auto dy = take(engine.template from_host<T>(dims, upstream));
        const auto dx = read(engine, take(engine.causal_softmax_backward(p, dy, scale)));
        // 末行每项概率为 1/n，scale 抵消该系数，导数恰为去均值后的上游梯度。
        for (std::size_t i = 0; i < n; ++i) {
            check(dx[row + i] == upstream[row + i], "uniform probabilities preserve opposite extreme gradients");
            check(dx[shifted + i] == upstream[shifted + i] - 2.f, "center gradients independently of key order");
        }
    }
}

template<typename Engine>
void test_extremes(const Engine& engine) {
    constexpr float limit = std::numeric_limits<float>::max(), tiny = std::numeric_limits<float>::min();
    const auto dims = shape({1, 1, 2, 2});
    const auto x = take(engine.template from_host<float>(dims, std::array{limit, 0.f, limit, limit}));
    const auto dy = take(engine.template from_host<float>(dims, std::array{-limit, limit, limit, -limit}));
    const auto p = take(engine.causal_softmax(x, 2.f));
    const auto dx = take(engine.causal_softmax_backward(p, dy, 2.f));
    check(read(engine, p) == std::vector<float>{1.f, 0.f, 0.5f, 0.5f}, "shift before scaling equal extreme scores");
    check(read(engine, dx) == std::vector<float>{0.f, 0.f, limit, -limit}, "center opposite extremes without overflowing");
    // 原始得分相减会溢出，缩放后的差接近 8，较小项仍应有非零概率。
    const auto values = read(engine, take(engine.causal_softmax(dy, tiny)));
    const auto expected = 1. / (1. + std::exp(2. * limit * tiny));
    check(std::abs(values[3] - expected) < 1e-8, "retain finite scaled differences between opposite extremes");

    // 极小上游梯度与极小概率的乘积会下溢，乘入 scale 后的最终结果仍可表示。
    constexpr float scale = 1e30f;
    const auto three = shape({1, 2, 3, 3});
    constexpr float inf = std::numeric_limits<float>::infinity();
    const auto logits = take(engine.template from_host<float>(three, std::array{
        0.f, 0.f, 0.f, 0.f, -60.f / scale, 0.f, 0.f, -60.f / scale, -inf,
        0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, -60.f / scale}));
    const auto upstream = take(engine.template from_host<float>(three, std::array{
        0.f, 0.f, 0.f, 0.f, 1.f / scale, 0.f, 0.f, 1.f / scale, 1.f,
        0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f / scale}));
    const auto saved = take(engine.causal_softmax(logits, scale));
    const auto grad = read(engine, take(engine.causal_softmax_backward(saved, upstream, scale)));
    const double tail = std::exp(-60.);
    check(std::abs(grad[3] / tail + 1.) < 1e-5 && std::abs(grad[4] / tail - 1.) < 1e-5, "recover small scaled gradients");
    check(grad[6] == grad[3] && grad[7] == grad[4] && grad[8] == 0.f, "zero probabilities do not affect gradient scaling");
    check(std::abs(grad[15] / tail + 0.25) < 1e-5 && grad[16] == grad[15] && std::abs(grad[17] / tail - 0.5) < 1e-5,
          "tied peaks retain gradients from a tiny probability");
}

template<typename Engine>
void test_nonfinite(const Engine& engine) {
    constexpr float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const auto dims = shape({1, 1, 4, 4});
    const std::array data{nan, 0.f, 0.f, 0.f, -inf, -inf, 0.f, 0.f, 0.f, inf, 0.f, 0.f, -inf, 0.f, -inf, 0.f};
    const auto x = take(engine.template from_host<float>(dims, data));
    const auto p = take(engine.causal_softmax(x, 1.f));
    const auto dy = take(engine.template zeros<float>(dims));
    const auto values = read(engine, p);
    const auto grad = read(engine, take(engine.causal_softmax_backward(p, dy, 1.f)));
    for (std::size_t i = 0; i < 12; ++i) {
        if (i % 4 <= i / 4) {
            check(std::isnan(values[i]) && std::isnan(grad[i]), "invalid scores affect their visible prefix");
        } else {
            check(values[i] == 0.f && grad[i] == 0.f, "invalid rows still mask future entries");
        }
    }
    for (std::size_t i = 12; i < 16; ++i) {
        check(values[i] == (i % 2 ? 0.5f : 0.f) && grad[i] == 0.f, "finite scores coexist with negative infinity");
    }
    const auto zero = read(engine, take(engine.causal_softmax_backward(dy, x, 1.f)));
    check(zero == std::vector<float>(dims.numel()), "zero probability rows ignore nonfinite upstream values");
}

template<typename Engine>
void test_inputs(const Engine& engine) {
    const auto zeros = [&](std::initializer_list<std::size_t> dims) { return take(engine.template zeros<float>(shape(dims))); };
    const auto x = zeros({2, 1, 2, 2});
    for (float scale : {0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        const auto p = engine.causal_softmax(x, scale);
        const auto dx = engine.causal_softmax_backward(x, x, scale);
        check(!p && !dx && p.error().code == EngineErrorCode::invalid_argument && dx.error().code == p.error().code,
              "require a positive finite scale");
    }
    for (const auto& empty : {zeros({0, 2, 3, 3}), zeros({2, 0, 3, 3})}) {
        const auto p = take(engine.causal_softmax(empty, 1.f));
        const auto dx = take(engine.causal_softmax_backward(p, empty, 1.f));
        check(p.layout().shape() == empty.layout().shape() && dx.layout().shape() == empty.layout().shape(),
              "preserve empty batches and heads");
    }
    const auto reject = [&](const auto& bad, EngineErrorCode code) {
        const auto p = engine.causal_softmax(bad, 1.f);
        const auto dx = engine.causal_softmax_backward(bad, bad, 1.f);
        check(!p && !dx && p.error().code == code && dx.error().code == code, "reject invalid attention shapes");
        if (code == EngineErrorCode::layout_error) {
            check(p.error().layout == neuralforge::LayoutError::rank_mismatch && dx.error().layout == p.error().layout,
                  "preserve rank mismatch");
        }
    };
    reject(zeros({1, 2, 2}), EngineErrorCode::layout_error);
    reject(zeros({1, 1, 1, 2, 2}), EngineErrorCode::layout_error);
    reject(zeros({1, 1, 2, 3}), EngineErrorCode::shape_mismatch);
    reject(zeros({1, 1, 0, 0}), EngineErrorCode::empty_reduction);
    const auto mismatch = engine.causal_softmax_backward(x, zeros({1, 2, 2, 2}), 1.f);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "compare batch and head dimensions");
    const auto rank = engine.causal_softmax_backward(x, zeros({2, 2, 2}), 1.f);
    check(!rank && rank.error().layout == neuralforge::LayoutError::rank_mismatch, "validate upstream rank");
}

} // namespace causal_softmax_test
