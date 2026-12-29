#include <backend/metal/layer_norm_probe.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>

namespace {

using neuralforge::detail::metal::LayerNormKernel;
using neuralforge::detail::metal::LayerNormOperation;
using neuralforge::detail::metal::LayerNormParamsKernel;
using neuralforge::detail::metal::LayerNormProbe;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_measurement() {
    std::array<double, 2> samples{};
    LayerNormProbe probe{std::nullopt, 1, 2, samples};
    check(LayerNormProbe::active() == &probe && !probe.requested(), "automatic selection");
    {
        std::array<double, 1> nested{};
        LayerNormProbe inner{LayerNormKernel::simdgroup, 0, 1, nested};
        check(LayerNormProbe::active() == &inner && inner.requested() == LayerNormKernel::simdgroup, "explicit kernel");
        inner.dispatched(LayerNormKernel::threadgroup);
        inner.completed(1., 1.125);
        check(inner.complete() && inner.selected() == LayerNormKernel::threadgroup && nested[0] == 125., "report actual fallback");
    }
    check(LayerNormProbe::active() == &probe, "restore previous measurement");
    const auto group = [&](double duration) {
        probe.dispatched(LayerNormKernel::simdgroup);
        probe.dispatched(LayerNormKernel::simdgroup);
        probe.completed(1., 1. + duration);
    };
    group(0.);
    group(0.25);
    check(!probe.complete(), "discard warmup");
    group(0.125);
    check(probe.complete() && probe.selected() == LayerNormKernel::simdgroup && samples == std::array{250., 125.},
          "record command time in milliseconds before dividing by operations");
    group(0.5);
    check(!probe.complete(), "reject extra samples");
}

void test_gradient_measurement() {
    std::array<double, 1> sample{};
    LayerNormProbe backward{LayerNormKernel::simdgroup, 1, 2, sample, LayerNormOperation::backward, LayerNormParamsKernel::tiled};
    check(backward.requested_params() == LayerNormParamsKernel::tiled, "explicit parameter kernel");
    for (int group = 0; group < 2; ++group) {
        for (int op = 0; op < 2; ++op) {
            backward.dispatched(LayerNormKernel::threadgroup);
            backward.dispatched_params(LayerNormParamsKernel::column);
        }
        backward.completed(1., group == 0 ? 1.5 : 1.25);
    }
    check(backward.complete() && sample[0] == 250. && backward.selected() == LayerNormKernel::threadgroup &&
          backward.selected_params() == LayerNormParamsKernel::column, "count backward pairs once and record both fallbacks");

    LayerNormProbe params{std::nullopt, 0, 2, sample, LayerNormOperation::params};
    params.dispatched_params(LayerNormParamsKernel::tiled);
    params.dispatched_params(LayerNormParamsKernel::tiled);
    params.completed(1., 1.125);
    check(params.complete() && !params.selected() && params.selected_params() == LayerNormParamsKernel::tiled &&
          sample[0] == 125., "measure only parameter gradients");
}

void test_invalid_gradients() {
    std::array<double, 1> sample{};
    LayerNormProbe missing{std::nullopt, 0, 1, sample, LayerNormOperation::backward};
    missing.dispatched(LayerNormKernel::simdgroup);
    missing.completed(1., 1.25);
    check(!missing.complete(), "reject missing parameter gradients");

    LayerNormProbe reversed{std::nullopt, 0, 1, sample, LayerNormOperation::backward};
    reversed.dispatched_params(LayerNormParamsKernel::column);
    reversed.dispatched(LayerNormKernel::threadgroup);
    reversed.completed(1., 1.25);
    check(!reversed.complete(), "reject out-of-order gradient dispatches");

    LayerNormProbe mixed{std::nullopt, 0, 2, sample, LayerNormOperation::params};
    mixed.dispatched_params(LayerNormParamsKernel::column);
    mixed.dispatched_params(LayerNormParamsKernel::tiled);
    mixed.completed(1., 1.25);
    check(!mixed.complete(), "reject mixed parameter kernels");

    LayerNormProbe extra{std::nullopt, 0, 1, sample, LayerNormOperation::params};
    extra.dispatched(LayerNormKernel::threadgroup);
    extra.dispatched_params(LayerNormParamsKernel::column);
    extra.completed(1., 1.25);
    check(!extra.complete(), "reject dX in params-only measurements");
}

void test_invalid_measurements() {
    std::array<double, 1> sample{};
    LayerNormProbe partial{std::nullopt, 0, 2, sample};
    partial.dispatched(LayerNormKernel::threadgroup);
    partial.completed(1., 2.);
    check(!partial.complete(), "reject incomplete groups");

    LayerNormProbe mixed{std::nullopt, 0, 2, sample};
    mixed.dispatched(LayerNormKernel::threadgroup);
    mixed.dispatched(LayerNormKernel::simdgroup);
    mixed.completed(1., 2.);
    check(!mixed.complete(), "reject mixed kernels");

    LayerNormProbe forced{LayerNormKernel::threadgroup, 0, 1, sample};
    forced.dispatched(LayerNormKernel::simdgroup);
    forced.completed(1., 2.);
    check(!forced.complete(), "reject unexpected kernel");

    std::array<double, 3> invalid{};
    LayerNormProbe timestamps{std::nullopt, 0, 1, invalid};
    for (const double end : {0., 1., std::numeric_limits<double>::infinity()}) {
        timestamps.dispatched(LayerNormKernel::threadgroup);
        timestamps.completed(1., end);
    }
    check(timestamps.complete() && invalid == std::array{-1., -1., -1.}, "missing timestamps do not invalidate kernel selection");
}

} // namespace

int main() {
    test_measurement();
    test_gradient_measurement();
    test_invalid_gradients();
    test_invalid_measurements();
    check(!LayerNormProbe::active(), "leave no active probe");
}
