#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/nn/scaled_dot_product_attention.h>

#include "attention_test_support.h"

namespace attention_test {

using namespace attention_test_support;
using neuralforge::ScaledDotProductAttention;

// 每个头有两个位置。第二行的两个注意力权重可直接由一个 sigmoid 给出。
// 参考值读取原始 [B,T,H,2D+2Dv] 数组，独立于张量的视图、矩阵乘法和 Softmax。
template<typename Engine>
void test_interleaved(const Engine& engine) {
    constexpr std::size_t batches = 2, heads = 3, width = 4, values = 3;
    constexpr std::size_t stride = 2 * width + 2 * values;
    std::array<float, batches * 2 * heads * stride> data{};
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(static_cast<int>((7 * i + i % 3) % 23) - 11) / 8.f;
    }
    const auto packed = take(engine.template from_host<float>(shape({batches, 2, heads, stride}), data));
    const auto view = take(engine.permute_view(packed, {0, 2, 1, 3}));
    const auto q = take(engine.slice_view(view, 3, 0, width));
    const auto k = take(engine.slice_view(view, 3, 2 * width - 1, width, -1));
    const auto v = take(engine.slice_view(view, 3, 2 * width, values));
    const auto dy = take(engine.slice_view(view, 3, 2 * width + values, values));
    const ScaledDotProductAttention<float> attention;
    const auto y = take(attention.forward(engine, q, k, v));
    const auto pass = take(attention.forward_train(engine, q, k, v));
    const auto g = take(attention.backward(engine, pass, dy));
    for (const auto* result : {&y, &pass.output, &g.dq, &g.dk, &g.dv}) {
        const auto& expected = result == &g.dq || result == &g.dk ? q : v;
        check(result->layout().shape() == expected.layout().shape() && result->layout().is_contiguous()
              && engine.check_disjoint(*result, packed), "attention returns independent contiguous tensors");
    }
    const auto output = read(engine, pass.output);
    check(read(engine, y) == output, "inference and training agree");
    const auto dq = read(engine, g.dq);
    const auto dk = read(engine, g.dk);
    const auto dv = read(engine, g.dv);
    const auto close = [](float x, double expected) { return std::abs(x - expected) < 3e-6; };
    const double scale = 1. / std::sqrt(static_cast<double>(width));
    for (std::size_t h = 0; h < batches * heads; ++h) {
        const auto first = (h / heads * 2 * heads + h % heads) * stride;
        const auto last = first + heads * stride;
        const auto key_delta = [&](std::size_t d) {
            const auto offset = 2 * width - 1 - d;
            return data[last + offset] - data[first + offset];
        };
        double score_delta = 0.;
        for (std::size_t d = 0; d < width; ++d) {
            score_delta += data[last + d] * key_delta(d);
        }
        const double p = 1. / (1. + std::exp(-scale * score_delta));
        double dp = 0.;
        for (std::size_t d = 0; d < values; ++d) {
            const auto i = 2 * h * values + d;
            const auto offset = 2 * width + d;
            const auto a = data[first + offset], b = data[last + offset];
            const auto da = data[first + offset + values], db = data[last + offset + values];
            check(output[i] == a && close(output[i + values], a + p * (b - a)), "causal weighted value");
            check(close(dv[i], da + (1. - p) * db) && close(dv[i + values], p * db), "value gradient");
            dp += (b - a) * db;
        }
        const double ds = dp * p * (1. - p) * scale;
        for (std::size_t d = 0; d < width; ++d) {
            const auto i = 2 * h * width + d;
            check(dq[i] == 0.f && close(dq[i + width], ds * key_delta(d)), "query gradient");
            check(close(dk[i], -ds * data[last + d]) && close(dk[i + width], ds * data[last + d]), "key gradient");
        }
    }
}

// Q、K 为零时，每行输出都是可见值的均值。概率舍入不应使凸组合溢出。
template<typename Engine, typename T>
void test_value_range(const Engine& engine, std::size_t length, T maximum) {
    constexpr float tolerance = std::is_same_v<T, float> ? 2e-6f : 5e-4f;
    const float limit = static_cast<float>(maximum);
    const ScaledDotProductAttention<T> attention;
    const auto dims = shape({1, 1, length, 1});
    const auto qk = take(engine.template zeros<T>(dims));
    const auto constant = take(engine.template from_host<T>(dims, std::vector<T>(length, maximum)));
    const auto y = read(engine, take(attention.forward(engine, qk, qk, constant)));
    for (const auto value : y) {
        check(std::abs(static_cast<float>(value) / limit - 1.f) < tolerance, "finite attention at maximum value");
    }

    std::vector<T> data;
    for (std::size_t i = 0; i < length; ++i) {
        data.insert(data.end(), {-limit, 0.125f, i % 2 == 0 ? limit : -limit});
    }
    const auto v = take(engine.template from_host<T>(shape({1, 1, length, 3}), data));
    const auto pass = take(attention.forward_train(engine, qk, qk, v));
    const auto output = read(engine, pass.output);
    for (std::size_t i = 0; i < length; ++i) {
        const float mean = i % 2 == 0 ? 1.f / static_cast<float>(i + 1) : 0.f;
        check(std::abs(static_cast<float>(output[3 * i]) / limit + 1.f) < tolerance, "finite negative maximum");
        check(std::abs(static_cast<float>(output[3 * i + 1]) - 0.125f) < 0.125f * tolerance, "preserve small constants");
        check(std::abs(static_cast<float>(output[3 * i + 2]) / limit - mean) < tolerance, "average opposite extremes");
    }

    // dV = Pᵀ dY 的首行系数和为 1.5，真实溢出应与普通矩阵乘法一致。
    const auto pair = shape({1, 1, 2, 1});
    const auto zero = take(engine.template zeros<T>(pair));
    const auto dy = take(engine.template from_host<T>(pair, std::array{maximum, maximum}));
    const auto pt = take(engine.template from_host<T>(shape({1, 1, 2, 2}), std::array<T, 4>{1, 0.5f, 0, 0.5f}));
    const auto product = read(engine, take(engine.batched_matmul(pt, dy)));
    const auto saved = take(attention.forward_train(engine, zero, zero, zero));
    const auto g = take(attention.backward(engine, saved, dy));
    check(static_cast<float>(product[0]) == std::numeric_limits<float>::infinity()
          && static_cast<float>(product[1]) == limit * 0.5f, "ordinary matrix products retain overflow");
    check(read(engine, g.dv) == product, "value gradients retain overflow");
}

template<typename Engine>
void test_inputs(const Engine& engine) {
    const ScaledDotProductAttention<float> attention;
    const auto zeros = [&](std::initializer_list<std::size_t> dims) { return take(engine.template zeros<float>(shape(dims))); };
    const auto x = zeros({2, 1, 3, 2});
    const auto v = zeros({2, 1, 3, 1});
    const auto reject = [&](const auto& q, const auto& k, const auto& value, EngineErrorCode code) {
        const auto out = attention.forward(engine, q, k, value);
        const auto pass = attention.forward_train(engine, q, k, value);
        check(!out && !pass && out.error().code == code && pass.error().code == code, "reject invalid attention inputs");
        if (code == EngineErrorCode::layout_error) {
            check(out.error().layout == neuralforge::LayoutError::rank_mismatch && pass.error().layout == out.error().layout,
                  "preserve rank mismatch");
        }
    };
    reject(zeros({2, 3, 2}), x, v, EngineErrorCode::layout_error);
    reject(x, zeros({2, 1, 3, 1}), v, EngineErrorCode::shape_mismatch);
    reject(x, x, zeros({1, 2, 3, 1}), EngineErrorCode::shape_mismatch);
    reject(x, x, zeros({2, 1, 4, 1}), EngineErrorCode::shape_mismatch);
    const auto empty = zeros({2, 1, 0, 2});
    reject(empty, empty, empty, EngineErrorCode::empty_reduction);
    const auto narrow = zeros({2, 1, 3, 0});
    reject(narrow, narrow, v, EngineErrorCode::invalid_argument);
    reject(x, x, narrow, EngineErrorCode::invalid_argument);
    const auto pass = take(attention.forward_train(engine, x, x, v));
    const auto mismatch = attention.backward(engine, pass, x);
    const auto rank = attention.backward(engine, pass, zeros({2, 3, 1}));
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "upstream width follows V");
    check(!rank && rank.error().layout == neuralforge::LayoutError::rank_mismatch, "reject wrong upstream rank");
    for (const auto& input : {zeros({0, 2, 3, 1}), zeros({2, 0, 3, 1})}) {
        const auto saved = take(attention.forward_train(engine, input, input, input));
        const auto g = take(attention.backward(engine, saved, input));
        for (const auto* result : {&saved.output, &g.dq, &g.dk, &g.dv}) {
            check(result->layout().shape() == input.layout().shape(), "preserve empty batches and heads");
        }
    }
}

} // namespace attention_test
