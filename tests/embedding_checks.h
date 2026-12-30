#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <random>
#include <source_location>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/model/transformer_block.h>
#include <neuralforge/nn/embedding.h>

#include "attention_test_support.h"

namespace embedding_test {

using namespace attention_test_support;
using neuralforge::Embedding;
using neuralforge::EmbeddingIds;
using neuralforge::EngineResult;

static_assert(std::is_copy_constructible_v<EmbeddingIds> && !std::is_aggregate_v<EmbeddingIds>);
static_assert(!std::is_constructible_v<EmbeddingIds, Tensor<std::size_t>>);
static_assert(!std::is_constructible_v<EmbeddingIds, Tensor<std::size_t>, std::size_t>);
static_assert(!std::is_constructible_v<EmbeddingIds, std::shared_ptr<const Tensor<std::size_t>>, std::size_t>);
static_assert(!std::is_constructible_v<EmbeddingIds, std::shared_ptr<const neuralforge::detail::EmbeddingSnapshot>>);
static_assert(!std::is_convertible_v<const EmbeddingIds&, const Tensor<std::size_t>&>);

inline void reject(const auto& result, EngineErrorCode code, std::source_location where = std::source_location::current()) {
    check(!result && result.error().code == code, "embedding validation error", where);
}

template<typename T, typename Engine>
void test_lookup(const Engine& engine) {
    // 权重、索引和上游梯度均有非零偏移，索引的前缀故意越界。
    const auto offset = [&]<typename U>(const Shape& dims, std::vector<U> data) {
        data.insert(data.begin(), U{17});
        const auto padded = take(engine.template from_host<U>(shape({data.size()}), data));
        return take(engine.reshape_view(take(engine.slice_view(padded, 0, 1, dims.numel())), dims));
    };
    const std::vector<T> table{-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const auto weight = offset(shape({4, 3}), table);
    const auto layer = take(Embedding<T>::create(engine, weight));
    auto ids = offset(shape({2, 3}), std::vector<std::size_t>{3, 1, 3, 0, 3, 1});
    const auto dims = shape({2, 3, 3});
    const std::vector<T> upstream{1, 2, 3, 4, 5, 6, -1, 1, -4, 0, 2, 1, -7, 0, 1, 1, -1, -1};
    const auto dy = offset(dims, upstream);
    const std::vector<T> output{7, 8, 9, 1, 2, 3, 7, 8, 9, -2, -1, 0, 7, 8, 9, 1, 2, 3};
    const std::vector<T> gradient{0, 2, 1, 5, 4, 5, 0, 0, 0, -7, 3, 0};
    const auto inference = take(layer.forward(engine, ids));
    check(inference.layout().shape() == dims && inference.layout().is_contiguous() && engine.check_disjoint(inference, weight)
          && read(engine, inference) == output, "gather rows in token order");
    const auto direct = take(engine.embedding_backward(weight, ids, dy));
    check(read(engine, direct) == gradient, "sum repeated indices across batches");
    auto prepared = take(engine.prepare_embedding_ids(weight, ids));
    const auto snapshot = prepared;
    const auto cached = take(layer.forward_train(engine, prepared));
    auto pass = take(layer.forward_train(engine, ids));
    const auto moved = std::move(pass.output);
    check(read(engine, moved) == output && engine.zero_inplace(ids), "reuse ID storage after forward");
    check(read(engine, cached.output) == output && read(engine, take(layer.forward(engine, snapshot))) == output,
          "cached lookup survives valid changes to the original IDs");
    prepared = take(engine.prepare_embedding_ids(weight, ids));
    check(read(engine, take(engine.embedding(weight, prepared))) == read(engine, take(layer.forward(engine, ids))),
          "fresh snapshot sees the new IDs");
    check(engine.write(ids, std::array<std::size_t, 6>{0, 0, 0, 0, 0, 4}).has_value(), "overwrite last ID");
    reject(layer.forward(engine, ids), EngineErrorCode::invalid_argument);
    reject(layer.forward_train(engine, ids), EngineErrorCode::invalid_argument);
    reject(engine.embedding_backward(weight, ids, dy), EngineErrorCode::invalid_argument);
    check(read(engine, take(engine.embedding(weight, snapshot))) == output &&
          read(engine, take(layer.backward(engine, cached, dy))) == gradient,
          "snapshot copies and training records survive invalid changes to the original IDs");
    const auto copy = layer;
    const auto dw = take(copy.backward(engine, pass, dy));
    check(dw.layout().shape() == weight.layout().shape() && dw.layout().is_contiguous() && engine.check_disjoint(dw, weight)
          && read(engine, dw) == gradient, "backward uses the original ID snapshot");
    check(read(engine, dy) == upstream && read(engine, weight) == table, "preserve weight and upstream gradient");
    check(read(engine, take(layer.backward(engine, pass, dy))) == gradient, "reuse a training record");

    for (const auto& empty : {shape({0, 3}), shape({2, 0})}) {
        const auto empty_ids = take(engine.template zeros<std::size_t>(empty));
        const auto saved = take(layer.forward_train(engine, empty_ids));
        check(saved.output.layout().shape() == shape({empty.dimensions()[0], empty.dimensions()[1], 3}), "empty sequence layout");
        const auto zero = take(layer.backward(engine, saved, saved.output));
        check(read(engine, zero) == std::vector<T>(table.size()), "all rows unused for empty input");
        const auto empty_pass = take(layer.forward_train(engine, take(engine.prepare_embedding_ids(weight, empty_ids))));
        check(empty_pass.output.layout().shape() == saved.output.layout().shape() &&
              read(engine, take(layer.backward(engine, empty_pass, empty_pass.output))) == read(engine, zero),
              "empty snapshot retains both axes and produces zero gradient");
    }
}

// 两个表独立训练。相同词在不同位置出现，同一位置在不同样本上共享参数。
template<typename Engine>
void test_transformer_input(const Engine& engine) {
    std::mt19937_64 rng{37};
    const auto tokens = take(Embedding<float>::create(engine, 3, 4, rng));
    const auto positions = take(Embedding<float>::create(engine, 2, 4, rng));
    const auto block = take(neuralforge::TransformerBlock<float>::create(engine, 4, 2, rng));
    const auto ids = take(engine.template from_host<std::size_t>(shape({2, 2}), std::array<std::size_t, 4>{2, 0, 0, 1}));
    const auto offsets = take(engine.template from_host<std::size_t>(shape({2, 2}), std::array<std::size_t, 4>{0, 1, 0, 1}));
    auto word = take(tokens.forward_train(engine, ids));
    const auto pos = take(positions.forward_train(engine, offsets));
    auto input = std::move(word.output);
    check(engine.add_inplace(input, pos.output).has_value(), "combine token and position embeddings");
    const auto pass = take(block.forward_train(engine, input));
    const auto grad = take(block.backward(engine, pass, pass.output));
    const auto dx = read(engine, grad.dx);
    const auto dw = read(engine, take(tokens.backward(engine, word, grad.dx)));
    const auto dp = read(engine, take(positions.backward(engine, pos, grad.dx)));
    for (std::size_t c = 0; c < 4; ++c) {
        check(dw[c] == dx[4 + c] + dx[8 + c] && dw[4 + c] == dx[12 + c] && dw[8 + c] == dx[c],
              "accumulate Transformer gradients by token ID");
        check(dp[c] == dx[c] + dx[8 + c] && dp[4 + c] == dx[4 + c] + dx[12 + c],
              "accumulate Transformer gradients by sequence position");
    }
}

template<typename T, typename Engine>
void test_collisions(const Engine& engine) {
    // 整数和能精确表示，任意执行顺序都必须保留全部 4096 次更新。逐次 f16 舍入会停在 2048。
    const auto weight = take(engine.template zeros<T>(shape({257, 65})));
    const auto ids = take(engine.template generate<std::size_t>(shape({4, 1024}), [] { return std::size_t{256}; }));
    std::size_t i = 0;
    const auto dy = take(engine.template generate<T>(shape({4, 1024, 65}), [&] { return ++i % 65 ? T{1} : T{-1}; }));
    std::vector<T> expected(257 * 65);
    std::fill_n(expected.begin() + 256 * 65, 64, T{4096});
    expected.back() = T{-4096};
    check(read(engine, take(engine.embedding_backward(weight, ids, dy))) == expected, "colliding tokens lose no updates");
    const auto prepared = take(engine.prepare_embedding_ids(weight, ids));
    const auto zeros = take(engine.template zeros<T>(dy.layout().shape()));
    std::vector<Tensor<T>> outputs;
    // 延后读回，避免在回调内强制提交每次反向。第二轮用零梯度检查缓存复用前已清零。
    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto run = [&]() -> EngineResult<void> {
            outputs.push_back(take(engine.embedding_backward(weight, prepared, dy)));
            outputs.push_back(take(engine.embedding_backward(weight, prepared, repeat == 0 ? dy : zeros)));
            outputs.push_back(take(engine.embedding_backward(weight, prepared, dy)));
            return {};
        };
        if constexpr (requires { engine.with_command_batch(run); }) {
            check(engine.with_command_batch(run).has_value(), "embedding backward in command batch");
        } else {
            check(run().has_value(), "embedding backward");
        }
        check(outputs.size() == 3 && engine.check_disjoint(outputs[0], outputs[2]) &&
              read(engine, outputs[0]) == expected && read(engine, outputs[2]) == expected &&
              read(engine, outputs[1]) == (repeat == 0 ? expected : std::vector<T>(expected.size())),
              "independent cached reductions clear and accumulate all outputs");
        outputs.clear();
    }
}

template<typename Engine>
void test_mixed_groups(const Engine& engine) {
    // 255 个位置中有 128 个指向同一行。复用快照时更换特征宽度，并从带偏移的视图读取 dy。
    constexpr std::size_t tokens = 255, rows = 9, width = 33;
    std::vector<std::size_t> indices(tokens);
    std::vector<float> values(1 + tokens * width, -999.f);
    std::vector<float> expected(rows * width);
    for (std::size_t i = 0; i < tokens; ++i) {
        indices[i] = i % 2 == 0 ? rows - 1 : i % 7;
        for (std::size_t c = 0; c < width; ++c) {
            const auto v = static_cast<float>((i * 11 + c) % 23) - 11.f;
            values[1 + i * width + c] = v;
            expected[indices[i] * width + c] += v;
        }
    }
    auto ids = take(engine.template from_host<std::size_t>(shape({3, 85}), indices));
    const auto prepared = take(engine.prepare_embedding_ids(take(engine.template zeros<float>(shape({rows, 1}))), ids));
    check(engine.zero_inplace(ids).has_value(), "reuse source IDs after grouping");
    const auto weight = take(engine.template zeros<float>(shape({rows, width})));
    const auto padded = take(engine.template from_host<float>(shape({values.size()}), values));
    const auto dy = take(engine.reshape_view(take(engine.slice_view(padded, 0, 1, tokens * width)), shape({3, 85, width})));
    check(read(engine, take(engine.embedding_backward(weight, prepared, dy))) == expected,
          "mixed groups preserve positions, feature tails and unused rows across tables");
}

template<typename Engine>
void test_special_values(const Engine& engine) {
    constexpr std::uint32_t payload = 0x7fc00017u;
    const auto weight = take(engine.template from_host<float>(shape({2, 2}), std::array{1.f, 2.f, -0.f, std::bit_cast<float>(payload)}));
    const auto ids = take(engine.template from_host<std::size_t>(shape({1, 2}), std::array<std::size_t, 2>{1, 1}));
    const auto y = take(engine.embedding(weight, ids));
    const auto values = read(engine, y);
    check(std::signbit(values[0]) && values[0] == 0.f && std::bit_cast<std::uint32_t>(values[1]) == payload,
          "gather preserves negative zero and NaN payloads");
    const auto dw = read(engine, take(engine.embedding_backward(weight, ids, y)));
    check(dw[0] == 0.f && dw[1] == 0.f && dw[2] == 0.f && std::isnan(dw[3]), "NaN propagation stays within one element");
}

template<typename Engine>
void test_cached_validation(const Engine& engine, const Engine& other) {
    const auto weight = take(engine.template zeros<float>(shape({4, 2})));
    const auto ids = take(engine.template zeros<std::size_t>(shape({2, 3})));
    const auto dy = take(engine.template zeros<float>(shape({2, 3, 2})));
    reject(engine.prepare_embedding_ids(weight, take(engine.transpose_view(ids))), EngineErrorCode::unsupported_layout);
    reject(engine.prepare_embedding_ids(weight, take(other.template zeros<std::size_t>(ids.layout().shape()))), EngineErrorCode::device_mismatch);
    auto prepared = take(engine.prepare_embedding_ids(weight, ids));
    const auto cached = std::move(prepared);
    reject(engine.embedding(weight, prepared), EngineErrorCode::invalid_tensor);
    reject(engine.embedding_backward(weight, prepared, dy), EngineErrorCode::invalid_tensor);
    const auto second = take(engine.template generate<float>(shape({4, 1}), [] { return 7.f; }));
    check(read(engine, take(engine.embedding(second, cached))) == std::vector<float>(6, 7.f),
          "moved ID snapshot works with another table of the same vocabulary size");
    // 即使本次实际 ID 都落在较小词表内，也必须核对校验时绑定的词表大小和上下文。
    const auto smaller = take(engine.template zeros<float>(shape({3, 2})));
    reject(engine.embedding(smaller, cached), EngineErrorCode::invalid_argument);
    reject(engine.embedding_backward(smaller, cached, dy), EngineErrorCode::invalid_argument);
    reject(engine.embedding_backward(weight, cached, take(engine.reshape_view(dy, shape({3, 2, 2})))), EngineErrorCode::shape_mismatch);
    const auto foreign = take(other.template zeros<float>(weight.layout().shape()));
    reject(other.embedding(foreign, cached), EngineErrorCode::device_mismatch);
    reject(other.embedding_backward(foreign, cached, take(other.template zeros<float>(dy.layout().shape()))), EngineErrorCode::device_mismatch);
}

template<typename Engine>
void test_invalid_ids(const Engine& engine) {
    const auto weight = take(engine.template zeros<float>(shape({3, 2})));
    const auto dy = take(engine.template zeros<float>(shape({1, 2, 2})));
    constexpr auto max_id = std::numeric_limits<std::size_t>::max();
    for (const auto invalid : {std::size_t{3}, max_id / 2 + 1, max_id}) {
        const auto ids = take(engine.template from_host<std::size_t>(shape({1, 2}), std::array<std::size_t, 2>{1, invalid}));
        reject(engine.prepare_embedding_ids(weight, ids), EngineErrorCode::invalid_argument);
        reject(engine.embedding(weight, ids), EngineErrorCode::invalid_argument);
        reject(engine.embedding_backward(weight, ids, dy), EngineErrorCode::invalid_argument);
    }
}

} // namespace embedding_test
