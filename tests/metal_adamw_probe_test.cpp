#include <backend/metal/adamw_probe.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

namespace {

using neuralforge::detail::metal::AdamWKernel;
using neuralforge::detail::metal::AdamWProbe;
using neuralforge::detail::metal::adamw_plan;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_plan() {
    constexpr std::array<std::size_t, 4> offsets{0, 4, 12, 20};
    constexpr auto vector = AdamWKernel::float4;
    constexpr auto scalar = AdamWKernel::scalar;
    static_assert(adamw_plan(AdamWKernel::automatic, 1048576, 4, offsets).kernel == scalar);
    static_assert(adamw_plan(scalar, 1048576, 4, offsets).threads == 1048576);
    static_assert(adamw_plan(vector, 1048576, 4, offsets).threads == 262144);
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    static_assert(adamw_plan(vector, max, 4, offsets).threads == max / 4 + 1);
    for (std::size_t n = 0; n <= 513; ++n) {
        const auto plan = adamw_plan(vector, n, 4, offsets);
        check(plan.kernel == (n < 4 ? scalar : vector), "use float4 only for at least one full vector");
        check(plan.threads == (n < 4 ? n : (n + 3) / 4), "cover each full vector and a possible scalar tail");
    }
    for (std::size_t buffers = 1; buffers < 4; ++buffers) {
        const auto shared = adamw_plan(vector, 129, buffers, offsets);
        check(shared.kernel == scalar && shared.threads == 129, "shared storage needs a scalar entry point");
    }
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        for (std::size_t delta = 1; delta < 4; ++delta) {
            auto unaligned = offsets;
            unaligned[i] += delta;
            const auto plan = adamw_plan(vector, 127, 4, unaligned);
            check(plan.kernel == scalar && plan.threads == 127, "unaligned slice must not use vector loads");
        }
    }
}

void test_probe() {
    using enum AdamWKernel;
    AdamWProbe outer{automatic};
    check(AdamWProbe::active() == &outer && !outer.valid() && !outer.selected(), "require an actual dispatch");
    check(outer.dispatched(scalar, 32, 512) == 32 && outer.threadgroup() == 32 && outer.max_threadgroup() == 512,
          "auto uses the pipeline width and records the limit");
    check(!outer.fused(), "a scalar dispatch alone does not imply parameter fusion");
    outer.prepared_fusion();
    check(outer.fused() && outer.valid(), "record the prepared fusion plan");
    {
        AdamWProbe inner{float4, 128};
        check(AdamWProbe::active() == &inner && inner.requested() == float4 && !inner.fused(), "scope the override and fusion flag");
        check(inner.dispatched(scalar, 32, 256) == 128 && inner.valid() && inner.selected() == scalar &&
              inner.threadgroup() == 128 && inner.max_threadgroup() == 256, "record the actual fallback and explicit width");
        check(inner.dispatched(float4, 32, 256) == 0 && inner.dispatched(scalar, 32, 256) == 0 && !inner.valid(),
              "reject mixed kernels permanently");
    }
    check(AdamWProbe::active() == &outer && outer.dispatched(scalar, 32, 512) == 32 && outer.valid() && outer.fused(),
          "restore the previous selection, threadgroup and fusion flag");
    check(outer.dispatched(automatic, 32, 512) == 0 && !outer.valid(), "auto is not a resolved kernel");
}

void test_threadgroups() {
    using enum AdamWKernel;
    for (const auto kernel : {scalar, float4}) {
        for (const auto width : {32u, 64u, 128u, 256u, 512u}) {
            AdamWProbe probe{kernel, width};
            check(probe.dispatched(kernel, 32, 512) == width && probe.dispatched(kernel, 32, 512) == width &&
                  probe.valid() && probe.threadgroup() == width && probe.max_threadgroup() == 512,
                  "honor supported widths including the pipeline limit");
        }
    }
    AdamWProbe too_wide{float4, 512};
    check(too_wide.dispatched(float4, 32, 256) == 0 && !too_wide.valid() && too_wide.max_threadgroup() == 256,
          "report the pipeline limit even when the first request exceeds it");
    check(too_wide.dispatched(float4, 32, 512) == 0 && !too_wide.valid(), "do not recover from a rejected request");

    AdamWProbe mixed{scalar};
    check(mixed.dispatched(scalar, 32, 512) == 32 && mixed.dispatched(scalar, 64, 512) == 0 &&
          mixed.dispatched(scalar, 32, 512) == 0 && !mixed.valid(), "reject inconsistent automatic widths permanently");
    AdamWProbe missing_width{scalar};
    check(missing_width.dispatched(scalar, 0, 512) == 0 && !missing_width.valid(), "reject zero automatic width");
    AdamWProbe missing_limit{scalar};
    check(missing_limit.dispatched(scalar, 32, 0) == 0 && !missing_limit.valid(), "reject zero pipeline limit");
    AdamWProbe invalid_width{scalar};
    check(invalid_width.dispatched(scalar, 64, 32) == 0 && !invalid_width.valid(), "reject excessive automatic width");
}

} // namespace

int main() {
    test_plan();
    test_probe();
    test_threadgroups();
    check(!AdamWProbe::active(), "restore inactive probe");
}
