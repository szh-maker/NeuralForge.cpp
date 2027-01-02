#include <backend/adamw_formula.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <vector>

#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine.h>

#include "attention_test_support.h"

namespace {

using namespace attention_test_support;
using neuralforge::AdamWBinding;
using neuralforge::AdamWMoments;
using neuralforge::AdamWUpdate;
using neuralforge::CpuEngine;
using neuralforge::detail::AdamWFormula;
using neuralforge::detail::AdamWFormulaProbe;

void test_formula(const CpuEngine& cpu, AdamWFormula formula) {
    // 超过并行阈值，最后一个分块只剩三个元素。
    constexpr std::size_t count = 16384 + 3;
    const auto dims = shape({count});
    std::vector<float> weights(count), gradients(count);
    for (std::size_t i = 0; i < count; ++i) {
        weights[i] = static_cast<float>(i % 17) * .125f - 1.f;
    }
    auto value = take(cpu.from_host<float>(dims, weights));
    AdamWMoments<float> moments{take(cpu.zeros<float>(dims)), take(cpu.zeros<float>(dims))};
    std::vector<double> w(weights.begin(), weights.end()), m(count), v(count);
    AdamWFormulaProbe probe{formula};
    check(AdamWFormulaProbe::active() == &probe && !probe.valid() && !probe.selected(), "wait for an actual dispatch");
    for (std::size_t step = 1; step <= 4; ++step) {
        for (std::size_t i = 0; i < count; ++i) {
            gradients[i] = .25f * static_cast<float>((i + 3 * step) % 11) - 1.25f;
        }
        const auto gradient = take(cpu.from_host<float>(dims, gradients));
        const auto t = static_cast<float>(step);
        const AdamWUpdate<float> update{.5f, .75f, 1.f - std::pow(.5f, t), 1.f - std::pow(.75f, t), .125f, .25f, .875f};
        check(cpu.adamw_inplace(value, gradient, moments, update).has_value(), "run CPU AdamW formula");
        check(probe.valid() && probe.selected() == formula, "dispatch the requested formula on every step");
        check(read(cpu, gradient) == gradients, "preserve every input gradient");
        const auto actual_w = read(cpu, value);
        const auto actual_m = read(cpu, moments.first);
        const auto actual_v = read(cpu, moments.second);
        for (std::size_t i = 0; i < count; ++i) {
            const double g = gradients[i];
            if (formula == AdamWFormula::memory) {
                const double next = w[i] + g;
                w[i] = m[i];
                m[i] = v[i];
                v[i] = next;
            } else {
                m[i] = .5 * m[i] + .5 * g;
                v[i] = .75 * v[i] + .25 * g * g;
                w[i] = .875 * w[i] - .125 * (m[i] / update.correction1) / (std::sqrt(v[i] / update.correction2) + .25);
            }
            check(actual_m[i] == m[i] && actual_v[i] == v[i], "update both moments across block boundaries");
            check(std::abs(actual_w[i] - w[i]) < 1e-6, "match the independent reference for every weight");
        }
    }
}

void test_fallback(const CpuEngine& cpu, AdamWUpdate<float> update) {
    auto value = take(cpu.zeros<float>(Shape{}));
    const auto gradient = take(cpu.from_host<float>(Shape{}, std::array{1.f}));
    AdamWMoments<float> moments{take(cpu.zeros<float>(Shape{})), take(cpu.zeros<float>(Shape{}))};
    AdamWFormulaProbe probe{AdamWFormula::precomputed};
    check(cpu.adamw_inplace(value, gradient, moments, update).has_value(), "fall back when rescaling is unsafe");
    check(!probe.valid() && probe.selected() == AdamWFormula::original, "report the actual fallback");
    check(read(cpu, value).front() == -update.learning_rate / (1.f + update.epsilon), "use the original correction factors");
    check(cpu.adamw_inplace(value, gradient, moments, {.5f, .75f, .5f, .25f, .125f, .25f, .875f}) && !probe.valid(),
          "a later matching dispatch does not hide a previous fallback");
}

void test_fusion_probe(const CpuEngine& cpu) {
    const auto gradient = take(cpu.zeros<float>(shape({8192})));
    const auto binding = [&] { return AdamWBinding<float>{take(cpu.zeros<float>(shape({8192}))), gradient}; };
    const std::array bindings{binding(), binding()};
    auto fused = take(cpu.prepare_adamw<float>(bindings, true));
    auto separate = take(cpu.prepare_adamw<float>(bindings));
    const AdamWUpdate<float> update{.5f, .75f, .5f, .25f, .125f, .25f, .875f};
    AdamWFormulaProbe probe{AdamWFormula::original};
    check(cpu.adamw_multi_inplace(fused, {}, update) && probe.valid() && probe.fused(), "observe a fused update");
    check(cpu.adamw_multi_inplace(separate, {}, update) && !probe.valid(), "detect mixed execution within one measurement");
    AdamWFormulaProbe other{AdamWFormula::precomputed};
    check(cpu.adamw_multi_inplace(fused, {}, update) && !other.valid() && other.selected() == AdamWFormula::original,
          "report the actual fused formula");
}

void test_probes(const CpuEngine& cpu) {
    using enum AdamWFormula;
    AdamWFormulaProbe outer{original};
    test_fusion_probe(cpu);
    for (auto formula : {original, precomputed, memory}) {
        test_formula(cpu, formula);
        check(AdamWFormulaProbe::active() == &outer && !outer.selected(), "restore the outer formula probe");
    }
    // 分别覆盖 epsilon 缩放下溢，以及学习率缩放下溢和上溢。
    constexpr auto min = std::numeric_limits<float>::min();
    test_fallback(cpu, {.5f, .75f, .5f, .25f, .125f, min, 1.f});
    test_fallback(cpu, {0.f, .75f, 1.f, .25f, min, 2.f * min, 1.f});
    test_fallback(cpu, {.75f, .75f, .25f, .25f, std::numeric_limits<float>::max(), 1.f, 1.f});
}

} // namespace

int main() {
    test_probes(take(CpuEngine::create(4)));
    check(!AdamWFormulaProbe::active(), "restore inactive probe");
}
