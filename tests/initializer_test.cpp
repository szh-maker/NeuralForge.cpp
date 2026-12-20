#include <neuralforge/nn/initializer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>

namespace {
using namespace neuralforge;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result) {
    check(result.has_value(), "expected success");
    return std::move(*result);
}

template<TrainingValue T>
std::vector<T> sample(const CpuEngine& cpu, const Shape& shape, auto policy, std::mt19937_64& rng) {
    const auto tensor = take(initialize<T>(cpu, shape, policy, rng));
    std::vector<T> values(shape.numel());
    check(tensor.layout().shape() == shape && cpu.read(tensor, values), "read initialized tensor of requested shape");
    return values;
}

template<TrainingValue T>
void test_stream(const CpuEngine& cpu) {
    const auto s = take(Shape::create({3, 5}));
    std::mt19937_64 rng(123), replay(123);
    check(sample<T>(cpu, s, Zeros{}, rng) == std::vector<T>(s.numel(), T{}), "zeros");
    check(sample<T>(cpu, s, Ones{}, rng) == std::vector<T>(s.numel(), T{1}), "ones");
    check(rng == replay, "constant initialization leaves the random stream unchanged");

    const auto verify = [&](auto policy) {
        const auto first = sample<T>(cpu, s, policy, rng);
        const auto second = sample<T>(cpu, s, policy, rng);
        check(first != second, "successive draws advance the stream");
        check(first == sample<T>(cpu, s, policy, replay) && second == sample<T>(cpu, s, policy, replay),
              "equal seeds reproduce successive draws");
    };
    verify(Uniform{-2., 4.});
    verify(Normal{1., 2.});
    verify(HeNormal{});
    verify(HeUniform{});
    verify(XavierNormal{});
    verify(XavierUniform{});
}

void test_distributions(const CpuEngine& cpu) {
    // Weight layout [out, in] makes a swapped fan-in visible in the He variance.
    constexpr int out = 512, in = 128;
    const auto s = take(Shape::create({out, in}));
    std::mt19937_64 rng(2026);
    const auto verify = [&](auto policy, double mean, double variance, bool uniform, const char* name) {
        const auto values = sample<double>(cpu, s, policy, rng);
        double sum = 0., squares = 0., peak = 0.;
        for (double value : values) {
            const double delta = value - mean;
            sum += delta;
            squares += delta * delta;
            peak = std::max(peak, std::abs(delta));
        }
        const double count = static_cast<double>(values.size());
        const double bias = sum / count;
        const double observed = squares / count - bias * bias;
        check(std::abs(bias) < 0.03 * std::sqrt(variance) && std::abs(observed / variance - 1.) < 0.05, name);
        check(uniform ? peak <= std::sqrt(3. * variance) : peak > 3. * std::sqrt(variance), name);
    };
    verify(Uniform{-2., 4.}, 1., 3., true, "uniform interval");
    verify(Normal{1., 2.}, 1., 4., false, "normal mean and standard deviation");
    verify(HeUniform{}, 0., 2. / in, true, "He uniform");
    verify(HeNormal{}, 0., 2. / in, false, "He normal");
    verify(XavierUniform{}, 0., 2. / (in + out), true, "Xavier uniform");
    verify(XavierNormal{}, 0., 2. / (in + out), false, "Xavier normal");
}

void test_inputs(const CpuEngine& cpu) {
    std::mt19937_64 rng(42);
    const auto s = take(Shape::create({2, 3}));
    const auto reject = [&](auto policy) {
        const auto result = initialize<float>(cpu, s, policy, rng);
        check(!result && result.error().code == EngineErrorCode::invalid_argument, "invalid distribution parameters");
    };
    constexpr auto inf = std::numeric_limits<float>::infinity();
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    reject(Uniform{2., 1.});
    reject(Uniform{1., 1.});
    reject(Uniform{-inf, 1.});
    reject(Uniform{0., nan});
    reject(Uniform{0., std::numeric_limits<double>::max()});
    reject(Normal{nan, 1.});
    reject(Normal{0., inf});
    reject(Normal{0., 0.});
    reject(Normal{0., -1.});

    const auto empty = take(Shape::create({2, 0}));
    check(sample<float>(cpu, empty, Zeros{}, rng).empty() && sample<float>(cpu, empty, Ones{}, rng).empty(),
          "constants accept empty tensors");
    check(sample<float>(cpu, empty, Uniform{0., 1.}, rng).empty() &&
          sample<float>(cpu, empty, Normal{0., 1.}, rng).empty(), "ordinary distributions accept empty tensors");
    for (const auto& shape : {Shape{}, take(Shape::create({3})), take(Shape::create({1, 2, 3})),
                              empty, take(Shape::create({0, 3}))}) {
        const auto reject_shape = [&](auto policy) {
            const auto result = initialize<float>(cpu, shape, policy, rng);
            check(!result && result.error().code == EngineErrorCode::shape_mismatch, "require two positive fan sizes");
        };
        reject_shape(HeNormal{});
        reject_shape(HeUniform{});
        reject_shape(XavierNormal{});
        reject_shape(XavierUniform{});
    }
    check(rng == std::mt19937_64{42}, "invalid arguments and empty tensors do not draw samples");
    const auto overflow = initialize<f16>(cpu, s, Normal{1e6, 1.}, rng);
    check(!overflow && overflow.error().code == EngineErrorCode::invalid_argument,
          "reject out-of-range draws before converting to f16");
}
} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_stream<float>(cpu);
    test_stream<double>(cpu);
    test_stream<f16>(cpu);
    test_distributions(cpu);
    test_inputs(cpu);
}
