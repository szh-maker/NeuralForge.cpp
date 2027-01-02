#include <backend/metal/command_probe.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

namespace {

using neuralforge::detail::metal::CommandProbe;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_grouping() {
    std::array<double, 2> gpu{}, wait{};
    CommandProbe probe{1, 2, gpu, wait};
    {
        std::array<double, 1> inner_gpu{}, inner_wait{};
        CommandProbe inner{0, 1, inner_gpu, inner_wait};
        check(CommandProbe::active() == &inner && inner.measuring() && !inner.measuring_encode(), "encode timing is opt-in");
        inner.dispatched();
        inner.submitted();
        inner.completed(1., 1.25, true, 30.);
        check(inner.complete() && !inner.measuring() && inner_gpu[0] == 250. && inner_wait[0] == 30., "immediate command");
    }
    check(CommandProbe::active() == &probe && !probe.measuring(), "restore previous probe in warmup");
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
    check(probe.complete() && probe.commits_per_sample() == 2 && probe.waits_per_sample() == 2, "one wait per submission");
    check(gpu == std::array{375., 250.} && wait == std::array{31., 32.}, "exclude gaps between commands and discard warmup");
    probe.dispatched();
    check(!probe.complete(), "reject extra operations");
}

void test_merged() {
    std::array<double, 1> gpu{}, wait{};
    CommandProbe merged{0, 3, gpu, wait};
    for (int i = 0; i < 3; ++i) {
        merged.dispatched();
    }
    merged.submitted();
    merged.completed(1., 1.125, true, 90.);
    check(merged.complete() && merged.commits_per_sample() == 1 && merged.waits_per_sample() == 1 &&
          gpu[0] == 125. && wait[0] == 90., "one wait for a batch of operations");

    CommandProbe split{0, 2, gpu, wait};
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
    CommandProbe missing{0, 2, gpu, wait};
    for (const double end : {1., std::numeric_limits<double>::infinity()}) {
        missing.dispatched();
        missing.submitted();
        missing.completed(1., end, true, 10.);
        missing.dispatched();
        missing.submitted();
        missing.completed(1., 1.25, true, 20.);
    }
    check(missing.complete() && gpu == std::array{-1., -1.} && wait == std::array{30., 30.}, "missing GPU timestamps preserve wait time");

    CommandProbe mixed{0, 2, gpu, wait};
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
    CommandProbe bad_sizes{0, 1, gpu, single};
    check(!bad_sizes.measuring() && !bad_sizes.complete(), "reject mismatched output lengths");
    CommandProbe partial{0, 2, gpu, wait};
    partial.dispatched();
    partial.submitted();
    partial.completed(1., 1.25, true, 1.);
    check(!partial.complete(), "reject incomplete samples");
}

void test_warmup() {
    std::array<double, 1> gpu{}, wait{};
    CommandProbe probe{1, 1, gpu, wait};
    probe.dispatched();
    probe.submitted();
    probe.completed(0., 0., true, 0.);
    check(probe.measuring() && !probe.complete(), "missing warmup timestamps do not invalidate measurement");
    probe.dispatched();
    probe.submitted();
    probe.completed(2., 2.125, true, 4.);
    check(probe.complete() && gpu[0] == 125. && wait[0] == 4., "only count the measured command");
}

void test_encode_samples() {
    std::array<double, 2> gpu{}, wait{}, encode{};
    CommandProbe probe{1, 6, gpu, wait, encode};
    for (int group = 0; group < 3; ++group) {
        check(probe.measuring_encode() == (group != 0), "time encoding only after warmup");
        for (int command = 0; command < 2; ++command) {
            for (int parameter = 0; parameter < 3; ++parameter) {
                probe.dispatched(group == 0 ? 999. : group * parameter);
            }
            probe.submitted();
        }
        probe.completed(2., 2.125, true, 10.);
        probe.completed(1., 1.125, false, 0.);
    }
    check(probe.complete() && !probe.measuring_encode() && probe.dispatches_per_sample() == 6 &&
          probe.commits_per_sample() == 2 && probe.waits_per_sample() == 1, "count dispatches independently of submits and waits");
    check(encode == std::array{6., 12.} && gpu == std::array{250., 250.} && wait == std::array{10., 10.},
          "accumulate encodes across commands and reset at each sample boundary");
}

void test_invalid_encoding() {
    std::array<double, 1> gpu{}, wait{}, encode{};
    std::array<double, 2> extra{};
    CommandProbe bad_sizes{0, 1, gpu, wait, extra};
    check(!bad_sizes.measuring(), "reject mismatched encoding samples");
    for (double ms : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        CommandProbe probe{0, 1, gpu, wait, encode};
        probe.dispatched(ms);
        check(!probe.measuring(), "reject negative and nonfinite encoding times");
    }
    CommandProbe overflow{0, 2, gpu, wait, encode};
    overflow.dispatched(std::numeric_limits<double>::max());
    overflow.dispatched(std::numeric_limits<double>::max());
    check(!overflow.measuring(), "reject overflow when summing encode times");

    CommandProbe missing{0, 1, gpu, wait, encode};
    missing.dispatched();
    check(!missing.measuring(), "require an encode duration for each measured dispatch");
    CommandProbe excess{0, 2, gpu, wait, encode};
    excess.dispatched(0.);
    excess.dispatched(0.);
    excess.dispatched(0.);
    check(!excess.measuring(), "reject more dispatches than expected before a command is submitted");
}

void test_invalid_events() {
    std::array<double, 1> gpu{}, wait{};
    for (double duration : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        CommandProbe probe{0, 1, gpu, wait};
        probe.dispatched();
        probe.submitted();
        probe.completed(1., 1.25, true, duration);
        check(!probe.measuring() && !probe.complete(), "reject negative or nonfinite waits");
    }

    CommandProbe unsubmitted{0, 1, gpu, wait};
    unsubmitted.dispatched();
    unsubmitted.completed(1., 1.25, true, 1.);
    check(!unsubmitted.measuring() && !unsubmitted.complete(), "reject a completion without submission");

    CommandProbe duplicate{0, 1, gpu, wait};
    duplicate.dispatched();
    duplicate.submitted();
    duplicate.submitted();
    check(!duplicate.measuring() && !duplicate.complete(), "reject another submission without new operations");

    CommandProbe empty{0, 0, gpu, wait};
    check(!empty.measuring() && !empty.complete(), "reject zero operations per sample");
    CommandProbe no_samples{0, 1, {}, {}};
    check(!no_samples.measuring() && !no_samples.complete(), "reject zero samples");
}

} // namespace

int main() {
    test_grouping();
    test_merged();
    test_invalid();
    test_warmup();
    test_encode_samples();
    test_invalid_encoding();
    test_invalid_events();
    check(!CommandProbe::active(), "restore inactive timing probe");
}
