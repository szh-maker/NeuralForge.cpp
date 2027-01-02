#include <backend/metal/adamw_probe.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <vector>

#include <backend/adamw_formula.h>
#include <neuralforge/core/device.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/gpu_engine.h>

#include "attention_test_support.h"

namespace {

using namespace attention_test_support;
using neuralforge::AdamWMoments;
using neuralforge::AdamWUpdate;
using neuralforge::GpuEngine;
using neuralforge::detail::AdamWFormula;
using neuralforge::detail::AdamWFormulaProbe;
using neuralforge::detail::metal::AdamWKernel;
using neuralforge::detail::metal::AdamWProbe;

// 参数、梯度、一阶矩、二阶矩的偏移和分配编号均按此顺序排列。
using Indices = std::array<std::size_t, 4>;
constexpr Indices independent{0, 1, 2, 3};
constexpr Indices aligned{4, 8, 12, 16};
constexpr Indices disjoint{4, 16, 28, 40};

std::size_t test_update(
    const GpuEngine& gpu, std::size_t count, Indices offsets, AdamWKernel requested, AdamWKernel expected,
    Indices slots = independent, std::size_t width = 0, AdamWFormula formula = AdamWFormula::original
) {
    const auto size = *std::max_element(offsets.begin(), offsets.end()) + count + 4;
    const auto allocations = *std::max_element(slots.begin(), slots.end()) + 1;
    constexpr float sentinel = -99.f;
    std::vector initial(allocations, std::vector<float>(size, sentinel));
    for (std::size_t i = 0; i < count; ++i) {
        initial[slots[0]][offsets[0] + i] = .125f * static_cast<float>(i % 13) - .75f;
        initial[slots[1]][offsets[1] + i] = .25f * static_cast<float>(i % 11) - 1.25f;
        initial[slots[2]][offsets[2] + i] = .125f * static_cast<float>(i % 7) - .25f;
        initial[slots[3]][offsets[3] + i] = .0625f * static_cast<float>(i % 5 + 1);
    }

    std::vector<Tensor<float>> buffers;
    for (const auto& input : initial) {
        buffers.push_back(take(gpu.from_host<float>(shape({size}), input)));
    }
    const auto slice = [&](std::size_t i) { return take(gpu.slice_view(buffers[slots[i]], 0, offsets[i], count)); };
    auto value = slice(0);
    const auto gradient = slice(1);
    AdamWMoments<float> moments{slice(2), slice(3)};
    constexpr std::array steps{
        AdamWUpdate<float>{.5f, .75f, .5f, .25f, .125f, .25f, .875f},
        AdamWUpdate<float>{.5f, .75f, .75f, .4375f, .125f, .25f, .875f},
        AdamWUpdate<float>{.5f, .75f, .875f, .578125f, .125f, .25f, .875f},
        AdamWUpdate<float>{.5f, .75f, .9375f, .68359375f, .125f, .25f, .875f}
    };
    AdamWProbe probe{requested, width};
    const auto status = gpu.with_command_batch([&]() -> neuralforge::EngineResult<void> {
        for (const auto& step : steps) {
            if (auto result = gpu.adamw_inplace(value, gradient, moments, step); !result) {
                return result;
            }
        }
        return {};
    });
    check(status.has_value(), "run dependent AdamW updates");
    check(probe.valid() && probe.selected() == expected, "select the expected AdamW kernel on every step");
    check(probe.threadgroup() > 0 && probe.threadgroup() <= probe.max_threadgroup(), "report a supported threadgroup");
    check(width == 0 || probe.threadgroup() == width, "use the requested threadgroup width");

    // 独立计算双精度参考值。读取整个分配，检测尾部多写以及梯度被改写的情况。
    auto reference = initial;
    for (std::size_t i = 0; i < count; ++i) {
        double w = initial[slots[0]][offsets[0] + i];
        const double g = initial[slots[1]][offsets[1] + i];
        double m = initial[slots[2]][offsets[2] + i];
        double v = initial[slots[3]][offsets[3] + i];
        for (const auto& step : steps) {
            if (formula == AdamWFormula::memory) {
                const auto next = w + g;
                w = m;
                m = v;
                v = next;
                continue;
            }
            m = step.beta1 * m + (1. - step.beta1) * g;
            v = step.beta2 * v + (1. - step.beta2) * g * g;
            w = w * step.decay_factor - step.learning_rate * (m / step.correction1) / (std::sqrt(v / step.correction2) + step.epsilon);
        }
        reference[slots[0]][offsets[0] + i] = static_cast<float>(w);
        reference[slots[2]][offsets[2] + i] = static_cast<float>(m);
        reference[slots[3]][offsets[3] + i] = static_cast<float>(v);
    }
    for (std::size_t slot = 0; slot < allocations; ++slot) {
        const auto actual = read(gpu, buffers[slot]);
        for (std::size_t i = 0; i < size; ++i) {
            const bool input = slot == slots[1] && i >= offsets[1] && i < offsets[1] + count;
            if (input || initial[slot][i] == sentinel) {
                check(actual[i] == initial[slot][i], "preserve input gradients and padding");
            } else {
                check(std::abs(actual[i] - reference[slot][i]) < 1e-6f, "match reference parameters and moments");
            }
        }
    }
    return probe.max_threadgroup();
}

void test_selection(const GpuEngine& gpu) {
    using enum AdamWKernel;
    for (const auto count : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 127u, 128u, 129u, 130u, 131u, 1023u, 1024u, 1025u}) {
        test_update(gpu, count, aligned, float4, count < 4 ? scalar : float4);
    }
    test_update(gpu, 131, {}, float4, float4);
    test_update(gpu, 131, aligned, scalar, scalar);
    test_update(gpu, 131, aligned, automatic, scalar);
    for (std::size_t i = 0; i < aligned.size(); ++i) {
        auto offsets = aligned;
        offsets[i] += 1 + i % 3;
        test_update(gpu, 131, offsets, float4, scalar);
    }

    test_update(gpu, 7, disjoint, float4, scalar, {0, 0, 1, 2});
    test_update(gpu, 7, disjoint, float4, scalar, {0, 1, 2, 2});
    test_update(gpu, 7, disjoint, float4, scalar, {0, 1, 0, 1});
    test_update(gpu, 7, disjoint, float4, scalar, {0, 0, 0, 0});
}

void test_formulas(const GpuEngine& gpu) {
    using enum AdamWKernel;
    using enum AdamWFormula;
    for (const auto formula : {original, precomputed, memory}) {
        for (const auto kernel : {scalar, float4}) {
            AdamWFormulaProbe probe{formula};
            test_update(gpu, 131, aligned, kernel, kernel, independent, 0, formula);
            check(probe.valid() && probe.selected() == formula, "use requested formula for four independent buffers");
        }
        for (const auto slots : {Indices{0, 0, 0, 0}, Indices{0, 1, 0, 1}, Indices{0, 1, 2, 2}}) {
            AdamWFormulaProbe probe{formula};
            test_update(gpu, 7, disjoint, float4, scalar, slots);
            check(probe.valid() == (formula == original) && probe.selected() == original, "shared buffers use original AdamW");
        }
    }

    const auto dims = shape({5});
    auto value = take(gpu.zeros<float>(dims));
    const auto gradient = take(gpu.from_host<float>(dims, std::vector<float>(5, 1.f)));
    AdamWMoments<float> moments{take(gpu.zeros<float>(dims)), take(gpu.zeros<float>(dims))};
    AdamWProbe kernel{float4};
    AdamWFormulaProbe probe{precomputed};
    const AdamWUpdate<float> update{.5f, .75f, .5f, .25f, .125f, std::numeric_limits<float>::min(), 1.f};
    check(gpu.adamw_inplace(value, gradient, moments, update).has_value(), "fall back on epsilon underflow");
    check(kernel.valid() && kernel.selected() == float4 && probe.selected() == original && !probe.valid(),
          "retain the vector kernel when falling back to the original formula");
    check(read(gpu, value) == std::vector<float>(5, -.125f), "apply the fallback to the full vector and the tail");
}

void test_over_limit(const GpuEngine& gpu, AdamWKernel kernel, std::size_t limit) {
    const auto dims = shape({4});
    const std::vector weights{1.f, 2.f, 3.f, 4.f};
    const std::vector gradients{.25f, .5f, .75f, 1.f};
    const std::vector<float> zeros(4);
    auto value = take(gpu.from_host<float>(dims, weights));
    const auto gradient = take(gpu.from_host<float>(dims, gradients));
    AdamWMoments<float> moments{take(gpu.zeros<float>(dims)), take(gpu.zeros<float>(dims))};
    AdamWProbe probe{kernel, limit + 1};
    const auto result = gpu.adamw_inplace(value, gradient, moments, {.5f, .75f, .5f, .25f, .125f, .25f, .875f});
    check(!result && result.error().code == EngineErrorCode::invalid_argument, "reject width exceeding the pipeline limit");
    check(!probe.valid() && probe.max_threadgroup() == limit, "report the limit on a rejected launch");
    check(read(gpu, value) == weights && read(gpu, gradient) == gradients &&
          read(gpu, moments.first) == zeros && read(gpu, moments.second) == zeros, "reject before any buffer changes");
}

void test_threadgroups(const GpuEngine& gpu) {
    using enum AdamWKernel;
    for (const auto kernel : {scalar, float4}) {
        // 两条管线的上限可以不同。覆盖完整线程组以及需要下一组处理的尾部。
        const auto limit = test_update(gpu, 131, aligned, kernel, kernel);
        for (const std::size_t width : {32u, 64u, 128u, 256u, 512u}) {
            if (width > limit) {
                continue;
            }
            const auto group = width * (kernel == float4 ? 4u : 1u);
            for (const auto count : {group - 1, group, group + 1, group + 2, group + 3}) {
                check(test_update(gpu, count, aligned, kernel, kernel, independent, width) == limit,
                      "pipeline limit is independent of threadgroup and input size");
            }
        }
        test_over_limit(gpu, kernel, limit);
    }
}

} // namespace

int main() {
    const auto gpu = GpuEngine::create({neuralforge::BackendKind::metal, 0});
    if (!gpu && gpu.error().code == EngineErrorCode::backend_unavailable) {
        std::puts("SKIP: No default Metal device is available");
        return 77;
    }
    check(gpu.has_value(), "create Metal engine");
    test_selection(*gpu);
    test_threadgroups(*gpu);
    test_formulas(*gpu);
}
