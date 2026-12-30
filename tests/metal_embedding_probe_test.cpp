#include <backend/metal/embedding_probe.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

using neuralforge::detail::metal::EmbeddingKernel;
using neuralforge::detail::metal::EmbeddingPreparationProbe;
using neuralforge::detail::metal::EmbeddingProbe;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_preparation() {
    EmbeddingPreparationProbe outer{EmbeddingKernel::automatic};
    check(outer.requested() == EmbeddingKernel::automatic && !outer.group_count() && outer.group_ms() == 0.,
          "preparation starts without a group index");
    {
        EmbeddingPreparationProbe inner{EmbeddingKernel::grouped};
        check(EmbeddingPreparationProbe::active() == &inner && inner.requested() == EmbeddingKernel::grouped,
              "override only the nested preparation");
        inner.prepared(5, 192, 0.125);
        check(inner.group_count() == 5 && inner.max_frequency() == 192 && inner.group_ms() == 0.125,
              "record construction and upload time once");
    }
    check(EmbeddingPreparationProbe::active() == &outer && !outer.max_frequency(), "restore outer preparation");
}

void test_kernel() {
    std::array<double, 1> gpu{}, wait{};
    for (const auto kernel : {EmbeddingKernel::atomic, EmbeddingKernel::grouped}) {
        EmbeddingProbe probe{1, 1, gpu, wait};
        for (int i = 0; i < 2; ++i) {
            probe.dispatched(kernel);
            probe.submitted();
            probe.completed(1., 1.125, true, 1.);
        }
        check(probe.complete() && probe.selected() == kernel, "report the actual backward kernel");
    }
    EmbeddingProbe mixed{0, 2, gpu, wait};
    mixed.dispatched(EmbeddingKernel::atomic);
    mixed.dispatched(EmbeddingKernel::grouped);
    check(!mixed.measuring(), "reject mixed backward kernels");
    EmbeddingProbe forward{0, 2, gpu, wait};
    forward.dispatched();
    forward.dispatched(EmbeddingKernel::atomic);
    check(!forward.measuring() && !forward.selected(), "forward has no backward kernel");
    EmbeddingProbe unresolved{0, 1, gpu, wait};
    unresolved.dispatched(EmbeddingKernel::automatic);
    check(!unresolved.measuring(), "auto must resolve before dispatch");
}

void test_grouping() {
    std::array<double, 2> gpu{}, wait{};
    EmbeddingProbe probe{1, 2, gpu, wait};
    {
        std::array<double, 1> inner_gpu{}, inner_wait{};
        EmbeddingProbe inner{0, 1, inner_gpu, inner_wait};
        check(EmbeddingProbe::active() == &inner && inner.measuring(), "activate nested measurement");
        inner.dispatched();
        inner.submitted();
        inner.completed(1., 1.25, true, 30.);
        check(inner.complete() && !inner.measuring() && inner_gpu[0] == 250. && inner_wait[0] == 30., "immediate command");
    }
    check(EmbeddingProbe::active() == &probe && !probe.measuring(), "restore previous probe in warmup");
    for (int i = 0; i < 3; ++i) {
        probe.dispatched();
        probe.submitted();
        probe.completed(1., 1.125, true, 20.);
        check(!probe.complete(), "wait for all commands in a sample");
        probe.dispatched();
        probe.submitted();
        probe.completed(7., i == 1 ? 7.25 : 7.125, true, 10. + i);
        check(probe.measuring() == (i != 2), "skip warmup and readback");
    }
    check(probe.complete() && probe.commits_per_sample() == 2 && probe.waits_per_sample() == 2, "one wait per lookup");
    check(gpu == std::array{375., 250.} && wait == std::array{31., 32.}, "exclude gaps between commands and discard warmup");
    probe.dispatched();
    check(!probe.complete(), "reject extra operations");
}

void test_merged() {
    std::array<double, 1> gpu{}, wait{};
    EmbeddingProbe merged{0, 3, gpu, wait};
    for (int i = 0; i < 3; ++i) {
        merged.dispatched();
    }
    merged.submitted();
    merged.completed(1., 1.125, true, 90.);
    check(merged.complete() && merged.commits_per_sample() == 1 && merged.waits_per_sample() == 1 &&
          gpu[0] == 125. && wait[0] == 90., "one wait for a batch of cached lookups");

    EmbeddingProbe split{0, 2, gpu, wait};
    for (int i = 0; i < 2; ++i) {
        split.dispatched();
        split.submitted();
    }
    split.completed(3., 3.125, true, 40.);
    check(!split.complete(), "all submitted commands must finish");
    split.completed(1., 1.125, false, 0.);
    check(split.complete() && split.commits_per_sample() == 2 && split.waits_per_sample() == 1 &&
          gpu[0] == 250. && wait[0] == 40., "only count actual waits");
}

void test_invalid() {
    std::array<double, 2> gpu{}, wait{};
    EmbeddingProbe missing{0, 2, gpu, wait};
    for (const double end : {1., std::numeric_limits<double>::infinity()}) {
        missing.dispatched();
        missing.submitted();
        missing.completed(1., end, true, 10.);
        missing.dispatched();
        missing.submitted();
        missing.completed(1., 1.25, true, 20.);
    }
    check(missing.complete() && gpu == std::array{-1., -1.} && wait == std::array{30., 30.}, "missing GPU timestamps preserve wait time");

    EmbeddingProbe mixed{0, 2, gpu, wait};
    for (int i = 0; i < 2; ++i) {
        mixed.dispatched();
        mixed.submitted();
        mixed.completed(1., 1.125, true, 1.);
    }
    mixed.dispatched();
    mixed.dispatched();
    mixed.submitted();
    mixed.completed(1., 1.125, true, 2.);
    check(!mixed.complete(), "reject inconsistent submission counts");

    std::array<double, 1> single{};
    EmbeddingProbe bad_sizes{0, 1, gpu, single};
    check(!bad_sizes.measuring() && !bad_sizes.complete(), "reject mismatched output lengths");
    EmbeddingProbe partial{0, 2, gpu, wait};
    partial.dispatched();
    partial.submitted();
    partial.completed(1., 1.25, true, 1.);
    check(!partial.complete(), "reject incomplete samples");
}

} // namespace

int main() {
    test_preparation();
    check(!EmbeddingPreparationProbe::active(), "restore inactive preparation");
    test_kernel();
    test_grouping();
    test_merged();
    test_invalid();
    check(!EmbeddingProbe::active(), "restore inactive state");
}
