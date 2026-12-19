#include <neuralforge/nn/parameter.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <type_traits>
#include <utility>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/linear.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::EngineErrorCode;
using neuralforge::Linear;
using neuralforge::Parameter;
using neuralforge::Shape;
using neuralforge::Tensor;
using neuralforge::TrainingValue;
using neuralforge::f16;

static_assert(!std::is_nothrow_copy_assignable_v<Parameter<float>>);
static_assert(std::is_nothrow_move_assignable_v<Parameter<float>>);

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename Error>
T take(std::expected<T, Error> result) {
    check(result.has_value(), "expected a successful operation");
    return std::move(*result);
}

template<typename T, std::size_t N>
void check_values(const CpuEngine& cpu, const Tensor<T>& tensor,
                  const std::array<T, N>& expected, const char* message) {
    std::array<T, N> actual{};
    check(cpu.read(tensor, actual) && actual == expected, message);
}

template<TrainingValue T>
void test_linear_gradients(const CpuEngine& cpu) {
    const std::array<T, 6> weights{1, 2, 0, -1, 0, 3};
    auto w = take(Parameter<T>::from_host(cpu, take(Shape::create({2, 3})), weights));
    auto b = take(Parameter<T>::from_host(cpu, take(Shape::create({2, 1})), std::array<T, 2>{1, -2}));
    const auto layer = take(Linear<T>::create(cpu, w.value(), b.value()));
    const auto x = take(cpu.from_host<T>(take(Shape::create({3, 2})), std::array<T, 6>{1, 2, 3, 4, 5, 6}));
    const auto dy = take(cpu.from_host<T>(take(Shape::create({2, 2})), std::array<T, 4>{1, 2, 3, 4}));
    const auto alias = w.grad();
    check_values(cpu, alias, std::array<T, 6>{}, "gradient starts at zero");

    for (int i = 0; i < 2; ++i) {
        auto y = take(layer.forward(cpu, x));
        check_values(cpu, y, std::array<T, 4>{8, 11, 12, 14}, "forward uses parameter values");
        auto grad = take(layer.backward(cpu, x, dy));
        check(w.accumulate_grad(cpu, grad.dw) && b.accumulate_grad(cpu, grad.db), "accumulate layer gradients");
    }
    check_values(cpu, alias, std::array<T, 6>{10, 22, 34, 22, 50, 78}, "sum two weight gradients in place");
    check_values(cpu, b.grad(), std::array<T, 2>{6, 14}, "sum two bias gradients");
    check(w.zero_grad(cpu).has_value(), "reset weight gradient");
    check_values(cpu, alias, std::array<T, 6>{}, "reset is visible to existing aliases");
    check_values(cpu, w.value(), weights, "gradient updates preserve the weights");

    auto transposed = take(cpu.transpose_view(x));
    check(w.accumulate_grad(cpu, transposed).has_value(), "restart with a transposed gradient");
    auto reversed = take(cpu.slice_view(w.grad(), 1, 2, 3, -1));
    check(w.accumulate_grad(cpu, reversed).has_value(), "accumulate a reversed alias");
    check_values(cpu, alias, std::array<T, 6>{6, 6, 6, 8, 8, 8}, "read the reversed gradient before updating it");
}

template<TrainingValue T>
void test_apply_update(const CpuEngine& cpu) {
    const auto shape = take(Shape::create({1, 1}));
    auto w = take(Parameter<T>::from_host(cpu, shape, std::array<T, 1>{1}));
    auto b = take(Parameter<T>::from_host(cpu, shape, std::array<T, 1>{0}));
    const auto layer = take(Linear<T>::create(cpu, w.value(), b.value()));
    const auto x = take(cpu.from_host<T>(take(Shape::create({1, 2})), std::array<T, 2>{1, 2}));

    const auto y = take(layer.forward(cpu, x));
    const auto grad = take(layer.backward(cpu, x, y));
    check(w.accumulate_grad(cpu, grad.dw) && b.accumulate_grad(cpu, grad.db), "accumulate gradients");
    check(w.apply_update(cpu, w.grad(), -0.125) && b.apply_update(cpu, b.grad(), -0.125),
          "apply scaled updates to both parameters");
    check_values(cpu, w.value(), std::array<T, 1>{0.375}, "updated weight");
    check_values(cpu, b.value(), std::array<T, 1>{-0.375}, "updated bias");
    check_values(cpu, w.grad(), std::array<T, 1>{5}, "weight gradient retained");
    check_values(cpu, b.grad(), std::array<T, 1>{3}, "bias gradient retained");
    check_values(cpu, take(layer.forward(cpu, x)), std::array<T, 2>{0, 0.375},
                 "existing layer observes the updated values");

    check(w.zero_grad(cpu) && w.apply_update(cpu, grad.dw, 0.125), "apply an independent direction");
    check_values(cpu, w.value(), std::array<T, 1>{1}, "use the supplied direction after clearing the gradient");
}

void test_assignment(const CpuEngine& cpu) {
    auto source = take(Parameter<float>::from_host(cpu, take(Shape::create({2})), std::array{2.f, 3.f}));
    auto target = take(Parameter<float>::from_host(cpu, Shape{}, std::array{7.f}));
    check(target.accumulate_grad(cpu, target.value()).has_value(), "accumulate a scalar gradient");
    const auto old_grad = target.grad();
    target = source;
    check(target.accumulate_grad(cpu, target.value()) && target.accumulate_grad(cpu, target.grad()),
          "accumulate and double a gradient");
    check_values(cpu, source.grad(), std::array{4.f, 6.f}, "assignment shares the new gradient");
    check_values(cpu, old_grad, std::array{7.f}, "assignment leaves the old storage intact");
    check_values(cpu, target.value(), std::array{2.f, 3.f}, "assignment replaces the value and gradient together");
}

void test_errors_and_empty(const CpuEngine& cpu) {
    const auto shape = take(Shape::create({1, 2}));
    auto p = take(Parameter<float>::from_host(cpu, shape, std::array{3.f, 5.f}));
    check(p.accumulate_grad(cpu, p.value()).has_value(), "seed a nonzero gradient");
    const auto other = take(CpuEngine::create());
    auto mismatch = p.accumulate_grad(cpu, take(cpu.transpose_view(p.value())));
    auto foreign = p.accumulate_grad(cpu, take(other.zeros<float>(shape)));
    auto reset = p.zero_grad(other);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "equal element counts need equal shapes");
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch, "reject a foreign gradient");
    check(!reset && reset.error().code == EngineErrorCode::device_mismatch, "reject a foreign engine");

    auto wrong_shape = p.apply_update(cpu, take(cpu.transpose_view(p.grad())), -1.f);
    auto wrong_context = p.apply_update(cpu, take(other.zeros<float>(shape)), -1.f);
    check(!wrong_shape && wrong_shape.error().code == EngineErrorCode::shape_mismatch, "reject a wrong update shape");
    check(!wrong_context && wrong_context.error().code == EngineErrorCode::device_mismatch, "reject a foreign update");
    check_values(cpu, p.value(), std::array{3.f, 5.f}, "failed updates preserve the value");
    check_values(cpu, p.grad(), std::array{3.f, 5.f}, "failed operations preserve the gradient");

    auto empty = take(Parameter<float>::from_host(cpu, take(Shape::create({0, 3})), {}));
    check(empty.accumulate_grad(cpu, empty.grad()) && empty.zero_grad(cpu), "allow empty gradients");
    check(empty.apply_update(cpu, empty.grad(), -1.f).has_value(), "allow empty updates");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create());
    test_linear_gradients<float>(cpu);
    test_linear_gradients<double>(cpu);
    test_linear_gradients<f16>(cpu);
    test_apply_update<float>(cpu);
    test_apply_update<double>(cpu);
    test_apply_update<f16>(cpu);
    test_assignment(cpu);
    test_errors_and_empty(cpu);
}
