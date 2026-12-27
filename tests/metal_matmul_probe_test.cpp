#include <backend/metal/matmul_probe.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>

#include <backend/metal/command_schedule.h>

namespace {

using neuralforge::detail::metal::MatmulEpilogue;
using neuralforge::detail::metal::MatmulKernel;
using neuralforge::detail::metal::MatmulProbe;
using neuralforge::detail::metal::MatmulProfile;
using neuralforge::detail::metal::SubmissionMode;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_scoped_measurement() {
    std::array<double, 2> samples{};
    MatmulProbe probe{std::nullopt, 1, 2, samples};
    check(MatmulProbe::active() == &probe && !probe.requested(), "automatic selection in outer scope");
    {
        std::array<double, 1> nested{};
        MatmulProbe inner{MatmulKernel::naive, 0, 1, nested};
        check(MatmulProbe::active() == &inner && inner.requested() == MatmulKernel::naive, "override within inner scope");
        inner.dispatched(MatmulKernel::naive);
        inner.submitted();
        inner.completed(1., 1.125);
        check(inner.complete() && nested[0] == 125., "measure a single operation without warmup");
    }
    check(MatmulProbe::active() == &probe, "restore outer scope");
    const auto group = [&](double duration) {
        probe.dispatched(MatmulKernel::tiled);
        probe.dispatched(MatmulKernel::tiled);
        probe.submitted();
        probe.completed(2., 2. + duration);
    };
    group(0.5);
    group(0.125);
    check(!probe.complete(), "exclude the warmup group from the sample count");
    group(0.25);
    check(probe.complete() && probe.selected() == MatmulKernel::tiled && samples == std::array{125., 250.},
          "record the selected kernel and total milliseconds per group before normalization");
    group(0.5);
    check(!probe.complete(), "reject extra command buffers");
}

void test_host_profile() {
    using namespace std::chrono_literals;
    MatmulProfile profile{};
    std::array<double, 2> samples{};
    MatmulProbe probe{std::nullopt, 1, 2, samples, MatmulEpilogue::none, &profile};
    const auto group = [&](double start) {
        for (int i = 0; i < 2; ++i) {
            if (auto* current = MatmulProbe::profile()) {
                ++current->new_buffers;
                current->allocate += 3us;
            }
            probe.dispatched(MatmulKernel::tiled);
        }
        if (auto* current = MatmulProbe::profile()) {
            current->wait += 5us;
        }
        probe.submitted();
        probe.completed(start, start + 0.125);
    };
    check(!MatmulProbe::profile(), "skip host timing during warmup");
    group(1.);
    check(MatmulProbe::profile() == &profile, "enable host timing after warmup");
    {
        std::array<double, 1> nested{};
        MatmulProbe inner{std::nullopt, 0, 1, nested};
        check(!MatmulProbe::profile(), "an unprofiled inner probe hides the outer profile");
    }
    group(0.);
    group(2.);
    check(probe.complete() && !MatmulProbe::profile(), "exclude readback after the final group");
    check(samples[0] == -1. && samples[1] == 125. && profile.new_buffers == 4 && profile.reused_buffers == 0
          && profile.allocate == 12us && profile.wait == 10us, "retain host timings for both groups even without GPU timestamps");
}

void test_schedule(SubmissionMode mode) {
    MatmulProfile profile;
    std::array<double, 2> samples{};
    const bool merged = mode == SubmissionMode::merged;
    const bool async = mode == SubmissionMode::asynchronous;
    MatmulProbe probe{std::nullopt, 1, 7, samples, MatmulEpilogue::none, &profile, {mode, 3, async ? 3u : 1u}};
    check(probe.commits_per_sample() == (merged ? 1u : 3u) && probe.waits_per_sample() == (mode == SubmissionMode::synchronous ? 3u : 1u),
          "count command buffers and waits including the partial tail");
    for (int sample = 0; sample < 3; ++sample) {
        for (int i = 1; i <= 7; ++i) {
            check((MatmulProbe::profile() != nullptr) == (sample != 0), "warmup covers the entire sample");
            probe.dispatched(MatmulKernel::simdgroup);
            if (!merged && (i == 3 || i == 6)) {
                probe.submitted();
                if (!async) {
                    probe.completed(i, sample == 2 && i == 3 ? i : i + 0.125);
                }
            }
        }
        probe.submitted();
        probe.completed(9., 9.25);
        if (async) {
            check(!probe.complete(), "the last submission alone cannot complete the sample");
            probe.completed(6., 6.125, false);
            probe.completed(3., sample == 2 ? 3. : 3.125, false);
        }
    }
    check(probe.complete() && !MatmulProbe::profile(), "finish all samples and exclude readback");
    check(samples[0] == (merged ? 250. : 500.), "sum GPU durations without idle time between commands");
    check(samples[1] == (merged ? 250. : -1.), "one invalid command timestamp invalidates the sample");
}

void test_bounded_schedule() {
    std::array<double, 1> samples{};
    MatmulProbe probe{std::nullopt, 0, 7, samples, MatmulEpilogue::none, nullptr, {SubmissionMode::asynchronous, 2, 2}};
    for (int i = 1; i <= 7; ++i) {
        probe.dispatched(MatmulKernel::simdgroup);
        if (i == 6 || i == 7) {
            probe.completed(i, i + 0.125);
            check(!probe.complete(), "retiring the oldest command does not end a sample");
        }
        if (i % 2 == 0 || i == 7) {
            probe.submitted();
        }
    }
    probe.completed(9., 9.125);
    probe.completed(8., 8.125, false);
    check(probe.complete() && samples[0] == 500., "include both retired and drained commands in the same GPU sample");

    MatmulProbe overrun{std::nullopt, 0, 2, samples, MatmulEpilogue::none, nullptr, {SubmissionMode::asynchronous, 1, 1}};
    overrun.dispatched(MatmulKernel::naive);
    overrun.submitted();
    overrun.dispatched(MatmulKernel::naive);
    overrun.submitted();
    overrun.completed(2., 3.);
    overrun.completed(1., 2.);
    check(!overrun.complete(), "reject a second submission before retiring the first at capacity one");
}

void test_invalid_schedule() {
    std::array<double, 1> samples{};
    MatmulProbe early{std::nullopt, 0, 4, samples, MatmulEpilogue::none, nullptr, {SubmissionMode::synchronous, 2, 1}};
    early.dispatched(MatmulKernel::tiled);
    early.submitted();
    early.completed(1., 2.);
    check(!early.complete(), "reject an undersized intermediate command");
    MatmulProbe async{std::nullopt, 0, 2, samples, MatmulEpilogue::none, nullptr, {SubmissionMode::asynchronous, 1, 2}};
    async.dispatched(MatmulKernel::naive);
    async.submitted();
    async.dispatched(MatmulKernel::naive);
    async.submitted();
    async.completed(3., 4.);
    async.completed(1., 2.);
    check(!async.complete(), "reject an extra wait during asynchronous submission");
}

void test_invalid_timestamps() {
    std::array<double, 5> samples{};
    MatmulProbe probe{std::nullopt, 0, 1, samples};
    const auto measure = [&](double start, double end) {
        probe.dispatched(MatmulKernel::naive);
        probe.submitted();
        probe.completed(start, end);
    };
    measure(0., 1.);
    measure(1., 1.);
    measure(2., 1.);
    measure(std::numeric_limits<double>::quiet_NaN(), 1.);
    measure(1., std::numeric_limits<double>::infinity());
    check(probe.complete(), "unavailable timestamps do not invalidate the dispatch sequence");
    for (const double sample : samples) {
        check(sample == -1., "mark invalid GPU times as unavailable");
    }
}

void test_invalid_dispatches() {
    std::array<double, 1> samples{};
    MatmulProbe partial{std::nullopt, 0, 2, samples};
    partial.dispatched(MatmulKernel::naive);
    partial.submitted();
    partial.completed(1., 2.);
    check(!partial.complete(), "reject a command buffer missing a multiplication");
    MatmulProbe mixed{std::nullopt, 0, 2, samples};
    mixed.dispatched(MatmulKernel::naive);
    mixed.dispatched(MatmulKernel::tiled);
    mixed.submitted();
    mixed.completed(1., 2.);
    check(!mixed.complete(), "reject mixed kernels in a sample");
    MatmulProbe forced{MatmulKernel::tiled, 0, 1, samples};
    forced.dispatched(MatmulKernel::naive);
    forced.submitted();
    forced.completed(1., 2.);
    check(!forced.complete(), "reject silent fallback from a forced kernel");
    MatmulProbe fused{MatmulKernel::simdgroup, 0, 2, samples, MatmulEpilogue::bias_relu};
    fused.dispatched(MatmulKernel::simdgroup, MatmulEpilogue::bias_relu);
    fused.dispatched(MatmulKernel::simdgroup, MatmulEpilogue::bias);
    fused.submitted();
    fused.completed(1., 2.);
    check(!fused.complete(), "reject a missing activation within a group");
    MatmulProbe automatic{std::nullopt, 0, 1, samples, MatmulEpilogue::bias};
    automatic.dispatched(MatmulKernel::tiled, MatmulEpilogue::bias);
    automatic.submitted();
    automatic.completed(1., 2.);
    check(automatic.complete(), "accept the expected fused operation in automatic mode");
}

} // namespace

int main() {
    test_scoped_measurement();
    check(!MatmulProbe::active(), "clear active probe on scope exit");
    test_host_profile();
    check(!MatmulProbe::profile(), "clear host profile on scope exit");
    test_schedule(SubmissionMode::synchronous);
    test_schedule(SubmissionMode::merged);
    test_schedule(SubmissionMode::asynchronous);
    test_bounded_schedule();
    test_invalid_schedule();
    test_invalid_timestamps();
    test_invalid_dispatches();
}
