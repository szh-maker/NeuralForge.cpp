#include "tensor_engine_design.h"

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

namespace {

using neuralforge::LayoutError;
using neuralforge::Shape;
using neuralforge::f16;
using neuralforge::design::CpuEngine;
using neuralforge::design::EngineErrorCode;
using neuralforge::design::EngineResult;
using neuralforge::design::Tensor;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<class T, class Error>
T take(std::expected<T, Error> result) {
    check(result.has_value(), "setup operation succeeds");
    return std::move(*result);
}

Shape shape(std::initializer_list<std::size_t> dimensions) {
    return take(Shape::create(dimensions));
}

template<class T>
void error_is(const EngineResult<T>& result, EngineErrorCode code) {
    check(!result && result.error().code == code, "expected engine error");
}

template<std::size_t N>
void values_are(const CpuEngine& cpu, const Tensor<float>& tensor, const std::array<float, N>& expected) {
    std::array<float, N> actual{};
    check(cpu.read<float>(tensor, actual).has_value(), "read succeeds");
    check(actual == expected, "logical values match independent reference");
}

Tensor<float> matrix(const CpuEngine& cpu) {
    const std::array<float, 6> values{1, 2, 3, 4, 5, 6};
    return take(cpu.from_host<float>(shape({2, 3}), values));
}

void test_sharing_and_lifetime() {
    static_assert(!std::is_default_constructible_v<Tensor<float>>);
    static_assert(std::is_nothrow_move_constructible_v<Tensor<float>>);
    static_assert(!std::is_nothrow_copy_constructible_v<Tensor<float>>);
    static_assert(!std::is_nothrow_copy_assignable_v<Tensor<float>>);

    auto cpu = take(CpuEngine::create());
    auto original = matrix(cpu);
    auto alias = original;
    check(original.layout().shape().dimensions().data() != alias.layout().shape().dimensions().data(),
          "Tensor copies own independent metadata");
    auto view = take(cpu.transpose_view(original));
    auto clone = take(cpu.clone(view));
    const std::array<float, 6> updated{10, 20, 30, 40, 50, 60};
    check(cpu.write<float>(alias, updated).has_value(), "write through an alias");
    values_are(cpu, original, updated);
    values_are(cpu, view, std::array<float, 6>{10, 40, 20, 50, 30, 60});
    values_are(cpu, clone, std::array<float, 6>{1, 4, 2, 5, 3, 6});
    check(clone.layout().is_contiguous() && clone.layout().offset() == 0, "clone packs its input");

    auto moved = std::move(original);
    check(!original.valid() && moved.valid(), "move invalidates source");
    auto* self = &moved;
    moved = *self;
    moved = std::move(*self);
    values_are(cpu, moved, updated);
    original = moved;
    values_are(cpu, original, updated);

    auto retained = [&] {
        auto temporary_engine = cpu; // Shared context, independently owned facade.
        return matrix(temporary_engine);
    }();
    values_are(cpu, retained, std::array<float, 6>{1, 2, 3, 4, 5, 6});

    auto orphan = [] {
        auto temporary_engine = take(CpuEngine::create());
        return matrix(temporary_engine);
    }();
    check(orphan.valid() && orphan.layout().shape() == shape({2, 3}),
          "tensor remains valid after its only engine facade is destroyed");
    auto unrelated = take(CpuEngine::create());
    error_is(unrelated.clone(orphan), EngineErrorCode::device_mismatch);
}

void test_layouts_and_write_boundaries() {
    auto cpu = take(CpuEngine::create());
    auto input = matrix(cpu);
    auto reverse = take(cpu.slice_view(input, 1, 2, 3, -1));
    values_are(cpu, reverse, std::array<float, 6>{3, 2, 1, 6, 5, 4});
    auto strided = take(cpu.slice_view(input, 1, 0, 2, 2));
    values_are(cpu, take(cpu.clone(strided)), std::array<float, 4>{1, 3, 4, 6});
    auto composed = take(cpu.transpose_view(reverse));
    values_are(cpu, composed, std::array<float, 6>{3, 6, 2, 5, 1, 4});

    auto row = take(cpu.slice_view(input, 0, 1, 1));
    check(row.layout().offset() == 3 && row.layout().is_contiguous(), "offset row is writable");
    const std::array<float, 3> updated{7, 8, 9};
    check(cpu.write<float>(row, updated).has_value(), "write contiguous offset slice");
    values_are(cpu, input, std::array<float, 6>{1, 2, 3, 7, 8, 9});

    auto flat = take(cpu.reshape_view(input, shape({6})));
    values_are(cpu, flat, std::array<float, 6>{1, 2, 3, 7, 8, 9});
    auto backwards = take(cpu.slice_view(flat, 0, 5, 6, -1));
    auto reshaped_backwards = take(cpu.reshape_view(backwards, shape({2, 3})));
    values_are(cpu, reshaped_backwards, std::array<float, 6>{9, 8, 7, 3, 2, 1});

    auto transposed = take(cpu.transpose_view(input));
    auto not_viewable = cpu.reshape_view(transposed, shape({6}));
    error_is(not_viewable, EngineErrorCode::layout_error);
    check(not_viewable.error().layout == LayoutError::reshape_not_viewable, "preserve layout error");
    const std::array<float, 6> zeros{};
    error_is(cpu.write<float>(transposed, zeros), EngineErrorCode::unsupported_layout);
    error_is(cpu.write<float>(reverse, zeros), EngineErrorCode::unsupported_layout);
    error_is(cpu.write<float>(input, updated), EngineErrorCode::element_count_mismatch);
    values_are(cpu, input, std::array<float, 6>{1, 2, 3, 7, 8, 9});

    std::array<float, 2> sentinel{-1, -1};
    error_is(cpu.read<float>(input, sentinel), EngineErrorCode::element_count_mismatch);
    check(sentinel == std::array<float, 2>{-1, -1}, "rejected read leaves destination unchanged");
    error_is(cpu.slice_view(input, 1, 0, 2, 0), EngineErrorCode::layout_error);
    error_is(cpu.from_host<float>(shape({3}), sentinel), EngineErrorCode::element_count_mismatch);
}

void test_broadcast_scalar_and_empty() {
    auto cpu = take(CpuEngine::create());
    const std::array<float, 2> values{10, 20};
    auto bias = take(cpu.from_host<float>(shape({2, 1}), values));
    auto broadcast = take(cpu.broadcast_view(bias, shape({2, 3})));
    values_are(cpu, broadcast, std::array<float, 6>{10, 10, 10, 20, 20, 20});
    auto packed = take(cpu.clone(broadcast));
    const std::array<float, 6> zeros{};
    error_is(cpu.write<float>(broadcast, zeros), EngineErrorCode::overlapping_write);
    values_are(cpu, bias, values);
    check(cpu.write<float>(packed, zeros).has_value(), "materialized broadcast is writable");
    values_are(cpu, broadcast, std::array<float, 6>{10, 10, 10, 20, 20, 20});

    auto scalar = take(cpu.zeros<float>(Shape{}));
    check(scalar.layout().shape().is_scalar(), "scalar is rank zero");
    values_are(cpu, scalar, std::array<float, 1>{0});
    auto singleton = take(cpu.broadcast_view(scalar, shape({1, 1})));
    const std::array<float, 1> seven{7};
    check(cpu.write<float>(singleton, seven).has_value(), "singleton zero strides do not overlap");
    values_are(cpu, scalar, seven);
    error_is(cpu.transpose_view(scalar), EngineErrorCode::layout_error);

    auto empty = take(cpu.zeros<float>(shape({1, 0})));
    auto empty_broadcast = take(cpu.broadcast_view(empty, shape({3, 0})));
    check(empty_broadcast.valid(), "zero elements are valid");
    check(cpu.write<float>(empty_broadcast, {}).has_value(), "empty broadcast has no conflicting writes");
    check(cpu.read<float>(empty_broadcast, {}).has_value(), "empty read succeeds");
    auto empty_clone = take(cpu.clone(empty_broadcast));
    check(empty_clone.layout().shape() == shape({3, 0}), "empty clone preserves shape");
    auto tail = take(cpu.slice_view(bias, 0, 2, 0));
    check(cpu.read<float>(tail, {}).has_value(), "empty slice at axis end");
}

void test_context_transfer_and_invalid_states() {
    auto cpu = take(CpuEngine::create());
    auto other = take(CpuEngine::create());
    auto shared_context = cpu;
    auto input = matrix(cpu);
    auto view = take(cpu.transpose_view(input));
    values_are(shared_context, input, std::array<float, 6>{1, 2, 3, 4, 5, 6});
    std::array<float, 6> sentinel{-1, -1, -1, -1, -1, -1};
    error_is(other.read<float>(input, sentinel), EngineErrorCode::device_mismatch);
    check(sentinel == std::array<float, 6>{-1, -1, -1, -1, -1, -1}, "ownership checked before read");
    error_is(other.write<float>(input, sentinel), EngineErrorCode::device_mismatch);
    error_is(other.transpose_view(input), EngineErrorCode::device_mismatch);
    error_is(cpu.copy_from(other, input), EngineErrorCode::device_mismatch);

    auto copied = take(other.copy_from(cpu, view));
    auto same_context_copy = take(cpu.copy_from(cpu, view));
    check(copied.device() == input.device(), "different contexts can have identical device metadata");
    auto round_trip = take(cpu.copy_from(other, copied));
    check(cpu.write<float>(input, sentinel).has_value(), "modify source after copies");
    values_are(other, copied, std::array<float, 6>{1, 4, 2, 5, 3, 6});
    values_are(cpu, same_context_copy, std::array<float, 6>{1, 4, 2, 5, 3, 6});
    values_are(cpu, round_trip, std::array<float, 6>{1, 4, 2, 5, 3, 6});

    auto moved = std::move(input);
    error_is(cpu.read<float>(input, sentinel), EngineErrorCode::invalid_tensor);
    error_is(cpu.write<float>(input, sentinel), EngineErrorCode::invalid_tensor);
    error_is(cpu.clone(input), EngineErrorCode::invalid_tensor);
    error_is(cpu.transpose_view(input), EngineErrorCode::invalid_tensor);
    error_is(cpu.reshape_view(input, Shape{}), EngineErrorCode::invalid_tensor);
    error_is(cpu.slice_view(input, 0, 0, 0), EngineErrorCode::invalid_tensor);
    error_is(cpu.broadcast_view(input, Shape{}), EngineErrorCode::invalid_tensor);
    error_is(other.copy_from(cpu, input), EngineErrorCode::invalid_tensor);

    auto moved_engine = std::move(cpu);
    check(!cpu.valid() && moved_engine.valid(), "engine move clears source context");
    error_is(cpu.zeros<float>(Shape{}), EngineErrorCode::invalid_engine);
    error_is(cpu.from_host<float>(shape({6}), sentinel), EngineErrorCode::invalid_engine);
    error_is(cpu.read<float>(moved, sentinel), EngineErrorCode::invalid_engine);
    error_is(cpu.copy_from(other, copied), EngineErrorCode::invalid_engine);
    auto* self = &moved_engine;
    moved_engine = std::move(*self);
    values_are(moved_engine, moved, sentinel);
}

void test_types_and_overflow() {
    auto cpu = take(CpuEngine::create());
    const std::array<double, 2> doubles{1.0 + 0x1p-40, -0.0};
    auto double_tensor = take(cpu.from_host<double>(shape({2}), doubles));
    std::array<double, 2> double_output{};
    check(cpu.read<double>(double_tensor, double_output).has_value() && double_output == doubles,
          "double storage preserves precision");
    const std::array<f16, 3> halves{f16::from_bits(0x8000), f16::from_bits(0x7E13), f16{1.5f}};
    auto half_tensor = take(cpu.from_host<f16>(shape({3}), halves));
    auto half_clone = take(cpu.clone(half_tensor));
    std::array<f16, 3> half_output{};
    check(cpu.read<f16>(half_clone, half_output).has_value(), "F16 read succeeds");
    for (std::size_t i = 0; i < halves.size(); ++i) {
        check(half_output[i].bits() == halves[i].bits(), "F16 copying preserves raw bits");
    }
    auto half_zero = take(cpu.zeros<f16>(Shape{}));
    std::array<f16, 1> half_zero_output{f16{1.0f}};
    check(cpu.read<f16>(half_zero, half_zero_output).has_value() && half_zero_output[0].bits() == 0,
          "F16 zeros initialize storage");
    const std::array<int, 2> integers{42, -7};
    auto integer_tensor = take(cpu.from_host<int>(shape({2}), integers));
    std::array<int, 2> integer_output{};
    check(cpu.read<int>(integer_tensor, integer_output).has_value() && integer_output == integers,
          "integer host storage works without claiming training support");

    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    error_is(cpu.zeros<float>(shape({maximum / sizeof(float) + 1})), EngineErrorCode::size_overflow);
    constexpr auto signed_maximum = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    auto address_overflow = cpu.zeros<unsigned char>(shape({signed_maximum + 2}));
    error_is(address_overflow, EngineErrorCode::layout_error);
    check(address_overflow.error().layout == LayoutError::address_overflow, "address bounds checked before allocation");
}

} // namespace

int main() {
    test_sharing_and_lifetime();
    test_layouts_and_write_boundaries();
    test_broadcast_scalar_and_empty();
    test_context_transfer_and_invalid_states();
    test_types_and_overflow();
    std::puts("Tensor CPU prototype checks passed");
}
