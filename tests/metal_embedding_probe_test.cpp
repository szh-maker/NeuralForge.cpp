#include <backend/metal/embedding_probe.h>

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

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
    EmbeddingProbe forward;
    check(!forward.valid() && !forward.selected(), "require at least one dispatch");
    forward.dispatched();
    forward.dispatched();
    check(forward.valid() && !forward.selected(), "forward has no backward kernel");

    for (const auto kernel : {EmbeddingKernel::atomic, EmbeddingKernel::grouped}) {
        EmbeddingProbe probe;
        check(EmbeddingProbe::active() == &probe, "activate nested kernel probe");
        probe.dispatched(kernel);
        probe.dispatched(kernel);
        check(probe.valid() && probe.selected() == kernel, "report the actual backward kernel");
    }
    check(EmbeddingProbe::active() == &forward && forward.valid() && !forward.selected(), "restore outer kernel probe");
    forward.dispatched(EmbeddingKernel::atomic);
    check(!forward.valid(), "reject mixing forward and backward dispatches");

    EmbeddingProbe mixed;
    mixed.dispatched(EmbeddingKernel::atomic);
    mixed.dispatched(EmbeddingKernel::grouped);
    mixed.dispatched(EmbeddingKernel::atomic);
    check(!mixed.valid(), "reject mixed backward kernels even after a matching dispatch");

    EmbeddingProbe unresolved;
    unresolved.dispatched(EmbeddingKernel::automatic);
    check(!unresolved.valid(), "auto must resolve before dispatch");
}

} // namespace

int main() {
    test_preparation();
    check(!EmbeddingPreparationProbe::active(), "restore inactive preparation");
    test_kernel();
    check(!EmbeddingProbe::active(), "restore inactive kernel probe");
}
