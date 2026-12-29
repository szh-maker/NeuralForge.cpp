#include <neuralforge/engine/cpu_engine.h>

#include <cstddef>
#include <limits>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/tensor_layout.h>

#include "attention_test_support.h"

namespace {

using namespace attention_test_support;
using neuralforge::CpuEngine;

template<typename T>
void test_layout(const CpuEngine& cpu) {
    constexpr std::size_t batches = 2, heads = 3, tokens = 4, width = 2;
    constexpr auto batch_size = heads * tokens * width;
    // 三个输入从不同批次偏移开始。每个元素的值直接编码它在原存储中的位置。
    const auto input = [&](std::size_t start) {
        std::size_t i = 0;
        const auto data = take(cpu.generate<T>(shape({start + batches, heads, tokens, width}), [&] {
            return T{static_cast<float>(i++)};
        }));
        return take(cpu.slice_view(data, 0, start, batches));
    };
    const auto q = input(1);
    const auto k = input(2);
    const auto v = input(3);
    const auto merged = take(cpu.merge_heads(q));
    const auto packed = take(cpu.pack_qkv(q, k, v));
    check(merged.layout().shape() == shape({batches, tokens, heads * width}) && merged.layout().is_contiguous()
          && cpu.check_disjoint(q, merged), "merge heads into independent contiguous tokens");
    check(packed.layout().shape() == shape({batches, tokens, 3 * heads * width}) && packed.layout().is_contiguous()
          && cpu.check_disjoint(q, packed) && cpu.check_disjoint(k, packed) && cpu.check_disjoint(v, packed),
          "pack QKV into independent contiguous tokens");
    const auto y = read(cpu, merged);
    const auto qkv = read(cpu, packed);
    for (std::size_t i = 0; i < y.size(); ++i) {
        const auto b = i / batch_size;
        const auto t = i / (heads * width) % tokens;
        const auto h = i / width % heads;
        const auto d = i % width;
        const auto src = (((b + 1) * heads + h) * tokens + t) * width + d;
        check(y[i] == T{static_cast<float>(src)}, "merge in token, head, feature order");
        for (std::size_t part = 0; part < 3; ++part) {
            const auto dst = (i / width * 3 + part) * width + d;
            check(qkv[dst] == T{static_cast<float>(src + part * batch_size)}, "interleave Q, K, V within each head");
        }
    }
}

void test_boundaries(const CpuEngine& cpu) {
    const auto empty = take(cpu.zeros<float>(shape({0, 3, 4, 2})));
    const auto merged = take(cpu.merge_heads(empty));
    const auto packed = take(cpu.pack_qkv(empty, empty, empty));
    check(merged.layout().shape() == shape({0, 4, 6}) && packed.layout().shape() == shape({0, 4, 18}), "preserve empty batches");

    // 即使总元素数为零，输出的特征维也必须能由 size_t 表示。
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    const auto wide = take(cpu.zeros<float>(shape({0, max / 2 + 1, 1, 2})));
    const auto large = take(cpu.zeros<float>(shape({0, max / 3 + 1, 1, 1})));
    const auto bad_width = cpu.merge_heads(wide);
    const auto bad_pack = cpu.pack_qkv(large, large, large);
    check(!bad_width && bad_width.error().code == EngineErrorCode::size_overflow, "reject H * D overflow");
    check(!bad_pack && bad_pack.error().code == EngineErrorCode::size_overflow, "reject H * D * 3 overflow");

    const auto x = take(cpu.zeros<float>(shape({1, 2, 3, 2})));
    const auto y = take(cpu.zeros<float>(shape({1, 3, 2, 2})));
    const auto rank = cpu.merge_heads(merged);
    check(!rank && rank.error().code == EngineErrorCode::layout_error && rank.error().layout == neuralforge::LayoutError::rank_mismatch,
          "reject rank-three input");
    const auto mismatch = cpu.pack_qkv(x, y, x);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "check every axis, not just element count");
    const auto view = take(cpu.permute_view(y, {0, 2, 1, 3}));
    const auto layout = cpu.pack_qkv(x, x, view);
    check(!layout && layout.error().code == EngineErrorCode::unsupported_layout, "reject noncontiguous values");
    const auto other = take(CpuEngine::create());
    const auto foreign = cpu.pack_qkv(x, x, take(other.zeros<float>(x.layout().shape())));
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch, "reject foreign values");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_layout<float>(cpu);
    test_layout<neuralforge::f16>(cpu);
    test_boundaries(cpu);
}
