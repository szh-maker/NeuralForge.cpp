#include <neuralforge/core/shape.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

namespace shape_test {
neuralforge::Shape from_other_translation_unit();
}

namespace {

using neuralforge::Shape;
using neuralforge::ShapeError;

template<typename S>
concept CanBorrowDimensions = requires { std::declval<S>().dimensions(); };

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

Shape make_shape(std::initializer_list<std::size_t> dimensions) {
    auto result = Shape::create(dimensions);
    check(result.has_value(), "valid shape creation succeeds");
    return std::move(*result);
}

void check_shape(const Shape& shape, std::initializer_list<std::size_t> dimensions,
                 std::size_t count) {
    check(shape.rank() == dimensions.size(), "rank matches dimension count");
    check(std::equal(shape.dimensions().begin(), shape.dimensions().end(),
                     dimensions.begin(), dimensions.end()), "dimension values are preserved");
    check(shape.numel() == count, "element count matches shape");
    check(shape.is_scalar() == (dimensions.size() == 0), "scalar depends on rank");
    check(shape.empty() == (count == 0), "empty depends on element count");
}

void test_shapes_and_axes() {
    check_shape(Shape{}, {}, 1);
    check_shape(make_shape({}), {}, 1);
    auto scalar = Shape::create(std::span<const std::size_t>{});
    check(scalar.has_value(), "empty span creates a scalar");
    check_shape(*scalar, {}, 1);
    check_shape(make_shape({1}), {1}, 1);
    check(make_shape({1}) != Shape{}, "singleton vector differs from scalar");
    check_shape(make_shape({2, 3, 4}), {2, 3, 4}, 24);
    check_shape(make_shape({2, 0, 3}), {2, 0, 3}, 0);
    check(make_shape({0, 3}) != make_shape({3, 0}), "empty shapes remain distinct");
    check(make_shape({2, 3}) != make_shape({3, 2}), "equal element counts do not imply equal shapes");

    auto shape = make_shape({2, 3, 4});
    for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
        auto dimension = shape.dimensions(axis);
        check(dimension && *dimension == axis + 2, "valid axis lookup");
    }
    for (const auto axis : {shape.rank(), std::numeric_limits<std::size_t>::max()}) {
        auto invalid = shape.dimensions(axis);
        check(!invalid && invalid.error() == ShapeError::invalid_axis, "invalid axis is rejected");
    }
    auto invalid_scalar_axis = scalar->dimensions(0);
    check(!invalid_scalar_axis && invalid_scalar_axis.error() == ShapeError::invalid_axis,
          "scalar has no axis zero");
    check_shape(shape, {2, 3, 4}, 24);
}

void test_overflow() {
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    check_shape(make_shape({maximum}), {maximum}, maximum);
    check_shape(make_shape({maximum, 1}), {maximum, 1}, maximum);
    check_shape(make_shape({maximum / 2, 2}), {maximum / 2, 2}, (maximum / 2) * 2);
    for (const auto dimensions : {std::initializer_list<std::size_t>{maximum, 2},
                                  {maximum / 2 + 1, 2}}) {
        auto result = Shape::create(dimensions);
        check(!result && result.error() == ShapeError::element_count_overflow,
              "overflow is rejected before multiplication");
    }
    check_shape(make_shape({maximum, 2, 0}), {maximum, 2, 0}, 0);
    check_shape(make_shape({0, maximum, 2}), {0, maximum, 2}, 0);
}

void test_ownership_and_copy() {
    auto from_local = [] {
        std::size_t dimensions[] = {2, 3};
        auto result = Shape::create(std::span<const std::size_t>(dimensions));
        dimensions[0] = 99;
        return result;
    }();
    check(from_local.has_value(), "span creation succeeds");
    check_shape(*from_local, {2, 3}, 6);

    Shape copied(*from_local);
    check(copied == *from_local, "copy preserves shape");
    check(copied.dimensions().data() != from_local->dimensions().data(), "copy owns its dimensions");
    Shape assigned;
    check(&(assigned = copied) == &assigned, "copy assignment returns destination");
    copied = make_shape({4});
    check_shape(assigned, {2, 3}, 6);
    check_shape(*from_local, {2, 3}, 6);

    auto* self = &assigned;
    assigned = *self;
    check_shape(assigned, {2, 3}, 6);
    assigned = Shape{};
    check_shape(assigned, {}, 1);
}

void test_moves_and_swap() {
    Shape source = make_shape({2, 3});
    const auto view = source.dimensions();
    Shape moved(std::move(source));
    check_shape(source, {}, 1);
    check_shape(moved, {2, 3}, 6);
    check(moved.dimensions().data() == view.data(), "move preserves dimension storage");

    Shape target = make_shape({7});
    check(&(target = std::move(moved)) == &target, "move assignment returns destination");
    check_shape(moved, {}, 1);
    check_shape(target, {2, 3}, 6);
    auto* self = &target;
    target = std::move(*self);
    check_shape(target, {2, 3}, 6);

    source = make_shape({3, 0});
    target.swap(source);
    check_shape(target, {3, 0}, 0);
    check_shape(source, {2, 3}, 6);
    check(source.dimensions().data() == view.data() && view[1] == 3,
          "swap transfers ownership without invalidating the view");
    swap(target, source);
    check_shape(target, {2, 3}, 6);
    check_shape(source, {3, 0}, 0);
    target.swap(target);
    check_shape(target, {2, 3}, 6);

    Shape empty_moved(std::move(source));
    check_shape(source, {}, 1);
    check_shape(empty_moved, {3, 0}, 0);
}

} // namespace

int main() {
    static_assert(std::is_nothrow_move_constructible_v<Shape>);
    static_assert(std::is_nothrow_move_assignable_v<Shape>);
    static_assert(!std::is_nothrow_copy_assignable_v<Shape>);
    static_assert(std::is_same_v<decltype(std::declval<const Shape&>().dimensions()),
                                 std::span<const std::size_t>>);
    static_assert(!CanBorrowDimensions<Shape&&> && !CanBorrowDimensions<const Shape&&>);
    check(make_shape({2, 3}).dimensions(1) == 3, "a temporary can return a single dimension by value");
    test_shapes_and_axes();
    test_overflow();
    test_ownership_and_copy();
    test_moves_and_swap();
    check(shape_test::from_other_translation_unit() == make_shape({2, 3}),
          "public definitions work across translation units");
    std::puts("Shape checks passed");
}
