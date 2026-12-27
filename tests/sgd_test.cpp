#include <neuralforge/optim/sgd.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <utility>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/parameter.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::EngineErrorCode;
using neuralforge::Linear;
using neuralforge::OptimizerError;
using neuralforge::Parameter;
using neuralforge::SGD;
using neuralforge::Shape;
using neuralforge::TrainingValue;
using neuralforge::f16;

static_assert(std::is_same_v<SGD<f16>::scalar_type, float>);
static_assert(std::is_same_v<SGD<double>::scalar_type, double>);

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<TrainingValue T>
void test_step(const CpuEngine& cpu) {
    using Rate = typename SGD<T>::scalar_type;
    using Limits = std::numeric_limits<Rate>;
    for (Rate rate : std::array{Rate{0}, Rate{-1}, Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN()}) {
        auto bad = SGD<T>::create(rate);
        check(!bad && bad.error() == OptimizerError::invalid_learning_rate, "reject invalid learning rates");
    }

    const auto optimizer = SGD<T>::create(0.125);
    const auto shape = Shape::create({1, 1});
    const auto batch = Shape::create({1, 2});
    check(optimizer && shape && batch, "create optimizer and shapes");
    auto w = Parameter<T>::from_host(cpu, *shape, std::array<T, 1>{1});
    auto b = Parameter<T>::from_host(cpu, *shape, std::array<T, 1>{0});
    auto x = cpu.from_host<T>(*batch, std::array<T, 2>{1, 2});
    check(w && b && x, "create parameters and input");
    auto layer = Linear<T>::create(cpu, w->value(), b->value());
    check(layer.has_value(), "bind parameters to the layer");

    // For sum(y^2) / 2, dy = y, dw = 5 and db = 3.
    auto y = layer->forward(cpu, *x);
    check(y.has_value(), "compute initial output");
    auto grad = layer->backward(cpu, *x, *y);
    check(grad && w->accumulate_grad(cpu, grad->dw) && b->accumulate_grad(cpu, grad->db),
          "accumulate a batch of gradients");
    check(optimizer->step(cpu, *w) && optimizer->step(cpu, *b), "update both parameters");
    std::array<T, 2> output{};
    auto updated = layer->forward(cpu, *x);
    check(updated && cpu.read(*updated, output) && output == std::array<T, 2>{0, 0.375},
          "layer sees the updated parameters without a second batch average");

    std::array<T, 1> value{};
    check(cpu.read(w->grad(), value) && value[0] == T{5}, "step retains the gradient");
    check(w->accumulate_grad(cpu, grad->dw) && optimizer->step(cpu, *w) &&
          cpu.read(w->value(), value) && value[0] == T{-0.875}, "apply the accumulated gradient exactly once");
    check(b->zero_grad(cpu) && optimizer->step(cpu, *b) &&
          cpu.read(b->value(), value) && value[0] == T{-0.375}, "a cleared gradient leaves the value unchanged");
}

template<TrainingValue T>
void test_batch_gradient(const CpuEngine& cpu) {
    const auto optimizer = SGD<T>::create(0.25);
    const auto shape = Shape::create({1, 2});
    check(optimizer && shape, "create batch optimizer and shape");
    auto param = Parameter<T>::from_host(cpu, *shape, std::array<T, 2>{1, 2});
    const auto saved = cpu.from_host<T>(*shape, std::array<T, 2>{4, 8});
    const auto batch = cpu.from_host<T>(*shape, std::array<T, 2>{2, -1});
    check(param && saved && batch && param->accumulate_grad(cpu, *saved), "prepare distinct accumulated and batch gradients");

    std::array<T, 2> values{};
    check(optimizer->step(cpu, *param, *batch) && cpu.read(param->value(), values) && values == std::array<T, 2>{0.5, 2.25},
          "apply only the supplied batch gradient");
    const auto wrong = cpu.transpose_view(*batch);
    check(wrong.has_value(), "make a gradient of the wrong shape");
    const auto status = optimizer->step(cpu, *param, *wrong);
    check(!status && status.error().code == EngineErrorCode::shape_mismatch &&
          cpu.read(param->value(), values) && values == std::array<T, 2>{0.5, 2.25}, "reject a mismatched gradient before writing");
    check(cpu.read(param->grad(), values) && values == std::array<T, 2>{4, 8}, "preserve the accumulated gradient");
}

void test_context_and_precision(const CpuEngine& cpu) {
    const auto other = CpuEngine::create();
    const auto optimizer = SGD<f16>::create(5461.f / 16384.f);
    auto p = Parameter<f16>::from_host(cpu, Shape{}, std::array<f16, 1>{1});
    auto g = cpu.from_host<f16>(Shape{}, std::array<f16, 1>{3});
    check(other && optimizer && p && g && p->accumulate_grad(cpu, *g), "prepare scalar update");
    auto foreign = optimizer->step(*other, *p);
    std::array<f16, 1> value{};
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch &&
          cpu.read(p->value(), value) && value[0] == f16{1}, "reject a foreign engine before writing");
    check(optimizer->step(cpu, *p) && cpu.read(p->value(), value) && value[0] == f16{0x1p-14f},
          "retain float learning rate precision for f16");

    auto moved = std::move(*p);
    auto invalid = optimizer->step(cpu, *p);
    check(moved.value().valid() && !invalid && invalid.error().code == EngineErrorCode::invalid_tensor,
          "reject a moved-from parameter");
}

} // namespace

int main() {
    const auto cpu = CpuEngine::create();
    check(cpu.has_value(), "create CPU engine");
    test_step<float>(*cpu);
    test_step<double>(*cpu);
    test_step<f16>(*cpu);
    test_batch_gradient<float>(*cpu);
    test_batch_gradient<double>(*cpu);
    test_batch_gradient<f16>(*cpu);
    test_context_and_precision(*cpu);
}
