#include <neuralforge/core/tensor_layout.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>

namespace tensor_layout_test {
neuralforge::TensorLayout::Result from_other_translation_unit();
}

namespace {

using neuralforge::LayoutError;
using neuralforge::Shape;
using neuralforge::TensorLayout;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

Shape make_shape(std::initializer_list<std::size_t> dimensions) {
    auto result = Shape::create(dimensions);
    check(result.has_value(), "shape setup succeeds");
    return std::move(*result);
}

void check_scalar(const TensorLayout& layout) {
    check(layout.shape().is_scalar() && layout.shape().numel() == 1,
          "default or moved-from layout is a scalar");
    check(layout.strides().empty() && layout.offset() == 0 && layout.is_contiguous(),
          "scalar metadata is consistent");
    const auto bounds = layout.address_bounds();
    check(bounds && bounds->first == 0 && bounds->last == 0, "scalar accesses element zero");
}

void test_public_api_and_views() {
    TensorLayout scalar;
    check_scalar(scalar);
    auto no_storage = scalar.validate_storage(0);
    check(!no_storage && no_storage.error() == LayoutError::storage_too_small,
          "scalar requires one element");
    check(scalar.validate_storage(1).has_value(), "scalar storage fits");
    auto scalar_position = scalar.offset_of({});
    check(scalar_position && *scalar_position == 0, "scalar index has rank zero");

    auto base = TensorLayout::contiguous(make_shape({2, 3}), 2);
    check(base && base->is_contiguous() && base->offset() == 2, "contiguous public API");
    check(base->strides()[0] == 3 && base->strides()[1] == 1, "row-major strides");
    check(base->validate_storage(8).has_value() && !base->validate_storage(7),
          "storage capacity includes the offset");
    auto position = base->offset_of({1, 2});
    check(position && *position == 7, "contiguous position includes the offset");
    const std::size_t indices[] = {1, 2};
    check(base->offset_of(std::span<const std::size_t>(indices)) == position,
          "span and initializer-list indexing agree");

    auto transpose = TensorLayout::strided(make_shape({3, 2}), {1, 3});
    auto reverse = TensorLayout::strided(make_shape({2, 3}), {3, -1}, 2);
    auto broadcast = TensorLayout::strided(make_shape({2, 4}), {1, 0});
    check(transpose && reverse && broadcast, "strided views are valid");
    check(!transpose->is_contiguous() && !reverse->is_contiguous() && !broadcast->is_contiguous(),
          "transposed, reversed and broadcast layouts are not row-major contiguous");
    check(*transpose->offset_of({2, 1}) == 5 && *reverse->offset_of({1, 2}) == 3,
          "transposed and reversed addressing");
    check(*broadcast->offset_of({1, 3}) == 1 && broadcast->validate_storage(2).has_value(),
          "broadcast shares positions and requires only two storage elements");
    const auto row = TensorLayout::strided(make_shape({3, 4}), {0, 1}, 7);
    const auto single = TensorLayout::strided(make_shape({2, 1}), {0, -2});
    const auto gap = TensorLayout::strided(make_shape({2, 3}), {0, 2});
    check(row && single && gap && row->is_broadcast_row() && single->is_broadcast_row()
          && !gap->is_broadcast_row() && !broadcast->is_broadcast_row(), "only dense repeated rows can be read in one span");
}

void test_errors_and_extremes() {
    auto bad_rank = TensorLayout::strided(make_shape({2, 3}), {1});
    check(!bad_rank && bad_rank.error() == LayoutError::rank_mismatch, "stride rank is validated");
    auto negative = TensorLayout::strided(make_shape({2}), {1}, -1);
    auto negative_contiguous = TensorLayout::contiguous(make_shape({2}), -1);
    check(!negative && negative.error() == LayoutError::negative_offset
          && !negative_contiguous && negative_contiguous.error() == LayoutError::negative_offset,
          "both factories reject negative offsets");

    auto base = TensorLayout::contiguous(make_shape({2, 3}));
    check(base.has_value(), "index error setup");
    auto wrong_rank = base->offset_of({0});
    auto out_of_bounds = base->offset_of({2, 0});
    check(!wrong_rank && wrong_rank.error() == LayoutError::rank_mismatch, "index rank is validated");
    check(!out_of_bounds && out_of_bounds.error() == LayoutError::index_out_of_bounds,
          "index bounds are validated");
    check(base->shape() == make_shape({2, 3}) && *base->offset_of({1, 2}) == 5,
          "failed queries preserve the layout");

    constexpr auto maximum = std::numeric_limits<std::ptrdiff_t>::max();
    constexpr auto minimum = std::numeric_limits<std::ptrdiff_t>::min();
    constexpr auto size_maximum = std::numeric_limits<std::size_t>::max();
    auto huge = TensorLayout::contiguous(make_shape({size_maximum}));
    auto overflow = TensorLayout::strided(make_shape({2}), {1}, maximum);
    check(!huge && huge.error() == LayoutError::address_overflow
          && !overflow && overflow.error() == LayoutError::address_overflow,
          "shape and offset address overflows are rejected");
    auto underflow = TensorLayout::strided(make_shape({2}), {minimum}, maximum);
    check(!underflow && underflow.error() == LayoutError::address_before_storage,
          "minimum negative stride cannot underflow silently");
    auto singleton = TensorLayout::strided(make_shape({1}), {minimum});
    check(singleton && singleton->is_contiguous() && *singleton->offset_of({0}) == 0,
          "singleton axes ignore even the minimum negative stride");

    const auto boundary_count = static_cast<std::size_t>(maximum) + 1;
    auto boundary = TensorLayout::contiguous(make_shape({1, boundary_count}));
    check(boundary && boundary->is_contiguous() && boundary->validate_storage(boundary_count).has_value(),
          "singleton stride can be normalized at the signed address limit");
    check(*boundary->offset_of({0, boundary_count - 1}) == static_cast<std::size_t>(maximum),
          "maximum representable element position remains valid");
    auto repeated = TensorLayout::strided(make_shape({size_maximum}), {0});
    check(repeated && *repeated->offset_of({size_maximum - 1}) == 0,
          "zero strides handle indices larger than the signed address limit");
}

void test_empty_layouts() {
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    auto empty = TensorLayout::contiguous(make_shape({maximum, 2, 0}), 3);
    check(empty && empty->is_contiguous() && !empty->address_bounds(),
          "huge empty dimensions have no accessed addresses");
    check(empty->shape() == make_shape({maximum, 2, 0}), "empty shape is preserved");
    check(empty->validate_storage(3).has_value() && !empty->validate_storage(2),
          "empty offset may reach but not exceed the storage end");
    auto invalid = empty->offset_of({0, 0, 0});
    check(!invalid && invalid.error() == LayoutError::index_out_of_bounds,
          "empty layouts have no valid element index");
    TensorLayout moved(std::move(*empty));
    check(moved.shape().empty() && !moved.address_bounds(), "moving an empty layout preserves its bounds");
    check_scalar(*empty);
}

void test_ownership_and_moves() {
    auto created = [] {
        auto shape = make_shape({2, 3});
        std::ptrdiff_t strides[] = {3, -1};
        auto result = TensorLayout::strided(shape, std::span<const std::ptrdiff_t>(strides), 2);
        strides[0] = 99;
        shape = Shape{};
        return result;
    }();
    check(created && created->shape() == make_shape({2, 3}) && *created->offset_of({1, 2}) == 3,
          "layout owns shape and strides after input mutation and destruction");
    TensorLayout copy(*created);
    check(copy.strides().data() != created->strides().data(), "copy owns independent stride storage");
    const auto view = copy.strides();
    TensorLayout moved(std::move(copy));
    check_scalar(copy);
    check(moved.strides().data() == view.data(), "move preserves borrowed stride storage");
    auto* self = &moved;
    moved = *self;
    moved = std::move(*self);
    check(*moved.offset_of({1, 2}) == 3, "self copy and self move preserve layout");

    TensorLayout target;
    check(&(target = std::move(moved)) == &target, "move assignment returns destination");
    check_scalar(moved);
    check(*target.offset_of({1, 2}) == 3 && target.offset() == 2, "move assignment transfers metadata");
    swap(target, moved);
    check_scalar(target);
    check(*moved.offset_of({1, 2}) == 3, "ADL swap transfers complete layout");
    target = moved;
    target.swap(target);
    check(*target.offset_of({1, 2}) == 3, "copy assignment and self swap preserve metadata");
}

void check_same_layout(const TensorLayout& actual, const TensorLayout& expected) {
    check(actual.shape() == expected.shape(), "layout shapes match");
    check(std::equal(actual.strides().begin(), actual.strides().end(),
                     expected.strides().begin(), expected.strides().end()), "layout strides match");
    check(actual.offset() == expected.offset(), "layout offsets match");
    const auto actual_bounds = actual.address_bounds();
    const auto expected_bounds = expected.address_bounds();
    check(actual_bounds.has_value() == expected_bounds.has_value(), "layout bounds presence matches");
    if (actual_bounds) {
        check(actual_bounds->first == expected_bounds->first && actual_bounds->last == expected_bounds->last,
              "layout address bounds match");
    }
}

void test_transpose_and_permutation_errors() {
    auto base = TensorLayout::contiguous(make_shape({2, 3}), 5);
    check(base.has_value(), "transpose setup");
    const auto original = *base;
    auto transposed = base->transpose();
    check(transposed && transposed->shape() == make_shape({3, 2}), "transpose swaps the shape");
    check(!transposed->is_contiguous() && transposed->offset() == 5, "transpose preserves offset");
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            const auto before = base->offset_of({row, col});
            const auto after = transposed->offset_of({col, row});
            check(before && after && *before == *after, "transpose preserves element positions");
        }
    }
    auto restored = transposed->transpose();
    check(restored.has_value(), "double transpose succeeds");
    check_same_layout(*restored, original);

    // Regression: a short span previously reached axes[1] and read out of bounds.
    const std::array<std::size_t, 1> short_axes{0};
    auto too_short = base->permute(std::span<const std::size_t>(short_axes));
    auto too_long = base->permute({0, 1, 0});
    auto missing = base->permute({});
    check(!too_short && too_short.error() == LayoutError::rank_mismatch,
          "short permutation is rejected before indexing");
    check(!too_long && too_long.error() == LayoutError::rank_mismatch,
          "long permutation is rejected by its rank");
    check(!missing && missing.error() == LayoutError::rank_mismatch,
          "empty permutation is invalid for a matrix");
    auto duplicate = base->permute({0, 0});
    auto invalid = base->permute({0, std::numeric_limits<std::size_t>::max()});
    check(!duplicate && duplicate.error() == LayoutError::invalid_permutation, "duplicate axes are rejected");
    check(!invalid && invalid.error() == LayoutError::invalid_axis, "out-of-range axes are rejected");
    check_same_layout(*base, original);
}

void test_permutation_mapping() {
    const auto shape = make_shape({2, 3, 4});
    // Contiguous, reversed, broadcast and gapped layouts exercise the same axis contract.
    for (const auto strides : {std::array<std::ptrdiff_t, 3>{12, 4, 1},
                               std::array<std::ptrdiff_t, 3>{-12, 4, -1},
                               std::array<std::ptrdiff_t, 3>{0, 4, 1},
                               std::array<std::ptrdiff_t, 3>{40, 8, 2}}) {
        auto base = TensorLayout::strided(shape, strides, 15);
        check(base.has_value(), "permutation setup");
        const auto original = *base;
        std::array<std::size_t, 3> axes{0, 1, 2};
        do {
            auto permuted = base->permute(axes);
            check(permuted.has_value(), "all complete axis permutations succeed");
            std::array<std::size_t, 3> inverse{};
            for (std::size_t axis = 0; axis < axes.size(); ++axis) {
                inverse[axes[axis]] = axis;
                check(permuted->shape().dimensions()[axis] == shape.dimensions()[axes[axis]],
                      "axes maps new axis to old axis");
                check(permuted->strides()[axis] == strides[axes[axis]], "permutation preserves stride signs");
            }
            const auto bounds = permuted->address_bounds();
            check(bounds && bounds->first == base->address_bounds()->first
                  && bounds->last == base->address_bounds()->last && permuted->offset() == base->offset(),
                  "permutation preserves the address range and offset");
            for (std::size_t i = 0; i < 2; ++i) {
                for (std::size_t j = 0; j < 3; ++j) {
                    for (std::size_t k = 0; k < 4; ++k) {
                        const std::array<std::size_t, 3> old_index{i, j, k};
                        const std::array<std::size_t, 3> new_index{
                            old_index[axes[0]], old_index[axes[1]], old_index[axes[2]]};
                        const auto before = base->offset_of(old_index);
                        const auto after = permuted->offset_of(new_index);
                        check(before && after && *before == *after, "permutation preserves each element position");
                    }
                }
            }
            auto restored = permuted->permute(inverse);
            check(restored.has_value(), "inverse permutation succeeds");
            check_same_layout(*restored, original);
        } while (std::next_permutation(axes.begin(), axes.end()));
        auto invalid_transpose = base->transpose();
        check(!invalid_transpose && invalid_transpose.error() == LayoutError::rank_mismatch,
              "transpose rejects non-matrix rank");
        check_same_layout(*base, original);
    }
}

void test_permutation_edge_cases() {
    TensorLayout scalar;
    auto identity = scalar.permute({});
    check(identity.has_value(), "scalar accepts the empty permutation");
    check_scalar(*identity);
    auto scalar_transpose = scalar.transpose();
    check(!scalar_transpose && scalar_transpose.error() == LayoutError::rank_mismatch,
          "transpose rejects a scalar");

    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    auto empty = TensorLayout::contiguous(make_shape({maximum, 2, 0}), 7);
    check(empty.has_value(), "empty permutation setup");
    auto reordered_empty = empty->permute({2, 0, 1});
    check(reordered_empty && reordered_empty->shape() == make_shape({0, maximum, 2})
          && !reordered_empty->address_bounds() && reordered_empty->offset() == 7,
          "permutation preserves empty layout semantics");

    constexpr auto minimum_stride = std::numeric_limits<std::ptrdiff_t>::min();
    auto singleton = TensorLayout::strided(make_shape({1, 2, 1}), {minimum_stride, 1, 0});
    check(singleton.has_value(), "singleton permutation setup");
    auto reordered_singleton = singleton->permute({2, 1, 0});
    check(reordered_singleton && reordered_singleton->is_contiguous()
          && reordered_singleton->strides()[2] == minimum_stride,
          "singleton stride does not affect contiguity after permutation");

    auto owned = [] {
        auto local = TensorLayout::contiguous(make_shape({2, 3}));
        check(local.has_value(), "temporary layout setup");
        return local->transpose();
    }();
    check(owned.has_value(), "transposed metadata survives its source");
    const auto position = owned->offset_of({2, 1});
    check(position && *position == 5, "transposed metadata remains usable after source destruction");
}

void test_slice_regressions() {
    auto base = TensorLayout::contiguous(make_shape({2, 6}));
    check(base.has_value(), "slice setup");
    const auto original = *base;
    auto identity = base->slice(0, 0, 2);
    check(identity.has_value(), "full slice succeeds");
    check_same_layout(*identity, original);

    auto selected = base->slice(1, 1, 3, 2);
    check(selected && selected->shape() == make_shape({2, 3})
          && selected->strides()[0] == 6 && selected->strides()[1] == 2
          && selected->offset() == 1 && selected->validate_storage(12).has_value(),
          "positive slice multiplies the original stride by step");
    auto composed = selected->slice(1, 2, 3, -1);
    auto reverse = base->slice(1, 5, 6, -1);
    check(composed && reverse, "negative and composed slices succeed");
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            check(selected->offset_of({row, col}) == base->offset_of({row, 1 + 2 * col}),
                  "positive slice selects the requested elements");
            check(composed->offset_of({row, col}) == base->offset_of({row, 5 - 2 * col}),
                  "composed slice selects the requested elements");
        }
        for (std::size_t col = 0; col < 6; ++col) {
            check(reverse->offset_of({row, col}) == base->offset_of({row, 5 - col}),
                  "reverse slice selects the requested elements");
        }
    }
    auto restored = reverse->slice(1, 5, 6, -1);
    check(restored.has_value(), "reversing a negative stride succeeds");
    check_same_layout(*restored, original);
    auto invalid_axis = base->slice(2, 0, 0);
    auto scalar_slice = TensorLayout{}.slice(0, 0, 1);
    check(!invalid_axis && invalid_axis.error() == LayoutError::invalid_axis
          && !scalar_slice && scalar_slice.error() == LayoutError::invalid_axis,
          "slice requires an existing axis");
    check_same_layout(*base, original);
}

void test_slice_extremes() {
    constexpr auto minimum = std::numeric_limits<std::ptrdiff_t>::min();
    constexpr auto maximum = std::numeric_limits<std::ptrdiff_t>::max();
    constexpr auto size_maximum = std::numeric_limits<std::size_t>::max();
    auto line = TensorLayout::contiguous(make_shape({static_cast<std::size_t>(maximum) + 1}));
    check(line.has_value(), "layout spans the entire nonnegative address range");
    auto endpoints = line->slice(0, 0, 2, maximum);
    check(endpoints && endpoints->strides()[0] == maximum, "maximum positive slice stride");
    auto backwards = endpoints->slice(0, 1, 2, -1);
    check(backwards && backwards->strides()[0] == -maximum && backwards->offset() == maximum
          && backwards->offset_of({1}) == 0, "reversed endpoints reach zero without overflowing");

    auto broadcast = TensorLayout::strided(make_shape({size_maximum}), {0}, 7);
    check(broadcast.has_value(), "huge broadcast slice setup");
    auto reverse = broadcast->slice(0, static_cast<std::size_t>(maximum) + 1, 2, minimum);
    auto full = broadcast->slice(0, 0, size_maximum);
    check(reverse && reverse->strides()[0] == 0 && reverse->offset_of({1}) == 7,
          "minimum step magnitude is handled without signed overflow");
    check(full.has_value(), "huge count remains valid for a broadcast");
    check_same_layout(*full, *broadcast);
    auto overflow = broadcast->slice(0, size_maximum - 1, 2, maximum);
    auto huge_count = broadcast->slice(0, 0, size_maximum, 2);
    check(!overflow && overflow.error() == LayoutError::slice_out_of_bounds
          && !huge_count && huge_count.error() == LayoutError::slice_out_of_bounds,
          "endpoint checks do not wrap at integer limits");

    auto singleton = TensorLayout::strided(make_shape({1}), {minimum}, 3);
    check(singleton.has_value(), "singleton slice setup");
    auto one = singleton->slice(0, 0, 1, minimum);
    check(one && one->strides()[0] == 0 && one->offset() == 3,
          "singleton slice normalizes an unused stride without multiplication");
    auto empty = singleton->slice(0, 1, 0, minimum);
    check(empty && !empty->address_bounds() && empty->offset() == 3 && empty->strides()[0] == 0,
          "empty slice at the end preserves offset without computing an address");

    auto empty_source = TensorLayout::strided(make_shape({0, size_maximum}), {minimum, maximum}, 3);
    check(empty_source.has_value(), "huge empty slice setup");
    auto empty_result = empty_source->slice(1, size_maximum - 1, 1, minimum);
    check(empty_result && !empty_result->address_bounds() && empty_result->offset() == 3
          && empty_result->strides()[1] == 0,
          "another empty axis prevents meaningless offset arithmetic");
}

void check_small_slices(const TensorLayout& base, std::size_t axis) {
    const auto original = base;
    const auto length = base.shape().dimensions()[axis];
    for (std::size_t start = 0; start <= length + 1; ++start) {
        for (std::size_t count = 0; count <= length + 1; ++count) {
            for (std::ptrdiff_t step = -3; step <= 3; ++step) {
                bool valid = step != 0 && (count != 0 || start <= length);
                // Independent reference: walk selected indices, using only small signed values.
                for (std::size_t i = 0; i < count; ++i) {
                    const auto index = static_cast<std::ptrdiff_t>(start)
                                     + static_cast<std::ptrdiff_t>(i) * step;
                    valid = valid && index >= 0 && index < static_cast<std::ptrdiff_t>(length);
                }
                auto sliced = base.slice(axis, start, count, step);
                check(sliced.has_value() == valid, "enumerated slice validity");
                if (!sliced) {
                    check(sliced.error() == (step == 0 ? LayoutError::invalid_step
                                                       : LayoutError::slice_out_of_bounds),
                          "enumerated slice error, including zero step on empty slices");
                    continue;
                }
                auto dimensions = std::array{base.shape().dimensions()[0], base.shape().dimensions()[1]};
                dimensions[axis] = count;
                check(sliced->shape() == make_shape({dimensions[0], dimensions[1]}),
                      "slice replaces only the selected axis length");
                if (sliced->shape().empty()) {
                    check(!sliced->address_bounds() && sliced->offset() == base.offset()
                          && sliced->strides()[axis] == 0, "enumerated empty slice metadata");
                    continue;
                }
                std::size_t low = std::numeric_limits<std::size_t>::max();
                std::size_t high = 0;
                for (std::size_t row = 0; row < dimensions[0]; ++row) {
                    for (std::size_t col = 0; col < dimensions[1]; ++col) {
                        std::array<std::size_t, 2> old_index{row, col};
                        old_index[axis] = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(start)
                                       + static_cast<std::ptrdiff_t>(old_index[axis]) * step);
                        const auto expected = base.offset_of(old_index);
                        const auto actual = sliced->offset_of({row, col});
                        check(expected && actual && *expected == *actual, "enumerated slice address mapping");
                        low = std::min(low, *expected);
                        high = std::max(high, *expected);
                    }
                }
                const auto bounds = sliced->address_bounds();
                check(bounds && bounds->first == static_cast<std::ptrdiff_t>(low)
                      && bounds->last == static_cast<std::ptrdiff_t>(high), "enumerated slice bounds");
                check(sliced->validate_storage(high + 1).has_value()
                      && !sliced->validate_storage(high), "enumerated slice storage requirement");
            }
        }
    }
    check_same_layout(base, original);
}

void test_small_slices() {
    for (std::size_t rows = 0; rows <= 3; ++rows) {
        for (std::size_t cols = 0; cols <= 3; ++cols) {
            for (std::ptrdiff_t row_stride = -2; row_stride <= 2; ++row_stride) {
                for (std::ptrdiff_t col_stride = -2; col_stride <= 2; ++col_stride) {
                    for (std::ptrdiff_t offset = 0; offset <= 4; ++offset) {
                        auto base = TensorLayout::strided(make_shape({rows, cols}), {row_stride, col_stride}, offset);
                        if (base) {
                            check_small_slices(*base, 0);
                            check_small_slices(*base, 1);
                        }
                    }
                }
            }
        }
    }
}

void test_broadcast_mapping() {
    auto bias = TensorLayout::contiguous(make_shape({3, 1}));
    check(bias.has_value(), "bias broadcast setup");
    auto expanded = bias->broadcast_to(make_shape({3, 4}));
    check(expanded && expanded->strides()[0] == 1 && expanded->strides()[1] == 0,
          "broadcast copies source strides only on unchanged axes");
    check(expanded->shape().numel() == 12 && expanded->validate_storage(3).has_value()
          && !expanded->validate_storage(2), "broadcast logical size differs from storage size");
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 4; ++col) {
            const auto position = expanded->offset_of({row, col});
            check(position && *position == row, "bias broadcast preserves feature addresses");
        }
    }

    constexpr auto minimum = std::numeric_limits<std::ptrdiff_t>::min();
    const auto target = make_shape({4, 3, 5, 2});
    for (const auto strides : {std::array<std::ptrdiff_t, 3>{2, 77, 1},
                               std::array<std::ptrdiff_t, 3>{-2, minimum, -1},
                               std::array<std::ptrdiff_t, 3>{0, 0, 1},
                               std::array<std::ptrdiff_t, 3>{5, 0, 2}}) {
        auto base = TensorLayout::strided(make_shape({3, 1, 2}), strides, 20);
        check(base.has_value(), "strided broadcast setup");
        const auto original = *base;
        auto identity = base->broadcast_to(base->shape());
        check(identity.has_value(), "same-shape broadcast succeeds");
        check_same_layout(*identity, original);
        auto result = base->broadcast_to(target);
        check(result && result->shape() == target && result->offset() == 20,
              "broadcast preserves offset and owns target shape");
        check(result->strides()[0] == 0 && result->strides()[1] == strides[0]
              && result->strides()[2] == 0 && result->strides()[3] == strides[2],
              "broadcast right-aligns axes and preserves signed source strides");
        auto low = std::numeric_limits<std::size_t>::max();
        std::size_t high = 0;
        for (std::size_t batch = 0; batch < 4; ++batch) {
            for (std::size_t row = 0; row < 3; ++row) {
                for (std::size_t repeat = 0; repeat < 5; ++repeat) {
                    for (std::size_t col = 0; col < 2; ++col) {
                        const auto expected = base->offset_of({row, 0, col});
                        const auto actual = result->offset_of({batch, row, repeat, col});
                        check(expected && actual && *expected == *actual, "broadcast coordinate mapping");
                        low = std::min(low, *expected);
                        high = std::max(high, *expected);
                    }
                }
            }
        }
        const auto bounds = result->address_bounds();
        check(bounds && bounds->first == static_cast<std::ptrdiff_t>(low)
              && bounds->last == static_cast<std::ptrdiff_t>(high), "broadcast bounds match accessed positions");
        check(result->validate_storage(high + 1).has_value() && !result->validate_storage(high),
              "broadcast storage capacity includes offset");
        check_same_layout(*base, original);
    }

    auto owned = [] {
        auto local = TensorLayout::contiguous(make_shape({3, 1}));
        check(local.has_value(), "owned broadcast setup");
        return local->broadcast_to(make_shape({3, 4}));
    }();
    check(owned && owned->offset_of({2, 3}) == 2, "broadcast metadata survives source and target destruction");
}

void test_broadcast_errors_and_extremes() {
    // Include 1 -> 0, 0 -> 0 and rejection of 0 -> positive lengths.
    for (std::size_t source_length = 0; source_length <= 3; ++source_length) {
        auto source = TensorLayout::contiguous(make_shape({source_length}), 3);
        check(source.has_value(), "broadcast length setup");
        for (std::size_t target_length = 0; target_length <= 3; ++target_length) {
            auto result = source->broadcast_to(make_shape({target_length}));
            const bool compatible = source_length == target_length || source_length == 1;
            check(result.has_value() == compatible, "broadcast length compatibility");
            if (!result) {
                check(result.error() == LayoutError::broadcast_incompatible, "incompatible broadcast error");
            } else if (target_length == 0) {
                check(result->shape().empty() && !result->address_bounds() && result->offset() == 3,
                      "empty broadcast preserves offset and has no bounds");
                check(result->validate_storage(3).has_value() && !result->validate_storage(2),
                      "empty broadcast still validates offset against storage");
            }
        }
        auto lower_rank = source->broadcast_to(Shape{});
        check(!lower_rank && lower_rank.error() == LayoutError::rank_mismatch,
              "broadcast cannot remove axes, even singleton axes");
    }
    auto empty = TensorLayout::contiguous(make_shape({2, 0}));
    check(empty.has_value(), "empty incompatible broadcast setup");
    auto invalid_empty = empty->broadcast_to(make_shape({3, 0}));
    check(!invalid_empty && invalid_empty.error() == LayoutError::broadcast_incompatible,
          "empty broadcast still checks every axis");
    auto vector = TensorLayout::contiguous(make_shape({3}));
    check(vector.has_value(), "right-alignment error setup");
    auto wrong_alignment = vector->broadcast_to(make_shape({3, 4}));
    check(!wrong_alignment && wrong_alignment.error() == LayoutError::broadcast_incompatible,
          "broadcast aligns trailing dimensions, not leading dimensions");

    TensorLayout scalar;
    auto scalar_identity = scalar.broadcast_to(Shape{});
    check(scalar_identity.has_value(), "scalar identity broadcast");
    check_scalar(*scalar_identity);
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    auto huge = scalar.broadcast_to(make_shape({maximum}));
    check(huge && huge->shape().numel() == maximum && huge->strides()[0] == 0
          && huge->offset_of({maximum - 1}) == 0 && huge->validate_storage(1).has_value(),
          "huge scalar broadcast needs only one storage element");
    auto huge_empty = scalar.broadcast_to(make_shape({maximum, maximum, 0}));
    check(huge_empty && huge_empty->shape().empty() && !huge_empty->address_bounds()
          && huge_empty->validate_storage(0).has_value(), "huge empty broadcast does not multiply dimensions");
}

std::vector<std::size_t> reshape_coordinates(std::size_t flat, const Shape& shape) {
    std::vector<std::size_t> indices(shape.rank());
    for (auto axis = shape.rank(); axis > 0;) {
        --axis;
        indices[axis] = flat % shape.dimensions()[axis];
        flat /= shape.dimensions()[axis];
    }
    return indices;
}

// Only called with small layouts: derive an independent affine mapping from
// the flattened address sequence instead of repeating the chunk algorithm.
void check_small_reshape(const TensorLayout& source, const Shape& target) {
    auto result = source.reshape_view(target);
    if (source.shape().numel() != target.numel()) {
        check(!result && result.error() == LayoutError::element_count_mismatch,
              "reshape reports element count mismatch");
        return;
    }
    std::vector<std::ptrdiff_t> positions;
    for (std::size_t flat = 0; flat < source.shape().numel(); ++flat) {
        const auto position = source.offset_of(reshape_coordinates(flat, source.shape()));
        check(position.has_value(), "reshape oracle source coordinate");
        positions.push_back(static_cast<std::ptrdiff_t>(*position));
    }
    bool viewable = true;
    if (!positions.empty()) {
        std::vector<std::ptrdiff_t> candidate(target.rank(), 0);
        std::size_t suffix = 1;
        for (auto axis = target.rank(); axis > 0;) {
            --axis;
            const auto length = target.dimensions()[axis];
            if (length > 1) {
                candidate[axis] = positions[suffix] - positions[0];
            }
            suffix *= length;
        }
        for (std::size_t flat = 0; flat < target.numel(); ++flat) {
            const auto indices = reshape_coordinates(flat, target);
            auto position = positions[0];
            for (std::size_t axis = 0; axis < target.rank(); ++axis) {
                position += static_cast<std::ptrdiff_t>(indices[axis]) * candidate[axis];
            }
            viewable = viewable && position == positions[flat];
        }
    }
    check(result.has_value() == viewable, "reshape agrees with independent address sequence oracle");
    if (!result) {
        check(result.error() == LayoutError::reshape_not_viewable, "non-affine reshape is rejected");
        return;
    }
    check(result->shape() == target && result->offset() == source.offset(), "reshape shape and offset");
    if (target == source.shape()) {
        check_same_layout(*result, source);
    }
    if (positions.empty()) {
        check(!result->address_bounds(), "empty reshape has no bounds");
    } else {
        for (std::size_t flat = 0; flat < target.numel(); ++flat) {
            const auto position = result->offset_of(reshape_coordinates(flat, target));
            check(position && *position == static_cast<std::size_t>(positions[flat]),
                  "reshape preserves each address in logical row-major order");
        }
        const auto bounds = result->address_bounds();
        const auto [low, high] = std::minmax_element(positions.begin(), positions.end());
        check(bounds && bounds->first == *low && bounds->last == *high, "reshape preserves address bounds");
        check(result->validate_storage(static_cast<std::size_t>(*high) + 1).has_value()
              && !result->validate_storage(static_cast<std::size_t>(*high)), "reshape storage requirement");
    }
}

void test_reshape_mapping() {
    const std::vector<Shape> targets{
        Shape{}, make_shape({0}), make_shape({0, 2}), make_shape({1}), make_shape({1, 1}),
        make_shape({2}), make_shape({3}), make_shape({4}), make_shape({6}), make_shape({8}),
        make_shape({9}), make_shape({12}), make_shape({27}), make_shape({2, 3}),
        make_shape({3, 2}), make_shape({2, 2, 2}), make_shape({1, 3, 1}),
        make_shape({2, 1, 3}), make_shape({3, 2, 2}), make_shape({3, 1, 2, 1})
    };
    // Explicit regressions: rank reduction previously read outside the target
    // stride array; splitting used the chunk size rather than the consumed size.
    auto cube = TensorLayout::contiguous(make_shape({2, 2, 2}), 4);
    auto flat = TensorLayout::contiguous(make_shape({6}));
    auto reversed = TensorLayout::strided(make_shape({6}), {-1}, 5);
    auto broadcast = TensorLayout::strided(make_shape({3, 4}), {1, 0});
    check(cube && flat && reversed && broadcast, "reshape regressions setup");
    check_small_reshape(*cube, make_shape({8}));
    check_small_reshape(*flat, make_shape({2, 3}));
    check_small_reshape(*reversed, make_shape({2, 3}));
    check_small_reshape(*broadcast, make_shape({3, 2, 2}));
    check_small_reshape(*broadcast, make_shape({12}));

    constexpr std::array<std::ptrdiff_t, 5> stride_values{-3, -1, 0, 1, 3};
    std::size_t shape_count = 1;
    std::size_t stride_count = 1;
    for (std::size_t rank = 0; rank <= 3; ++rank) {
        for (std::size_t shape_code = 0; shape_code < shape_count; ++shape_code) {
            std::vector<std::size_t> dimensions(rank);
            auto code = shape_code;
            for (auto& length : dimensions) {
                length = code % 4;
                code /= 4;
            }
            auto shape = Shape::create(dimensions);
            check(shape.has_value(), "enumerated reshape shape setup");
            for (std::size_t stride_code = 0; stride_code < stride_count; ++stride_code) {
                std::vector<std::ptrdiff_t> strides(rank);
                code = stride_code;
                for (auto& stride : strides) {
                    stride = stride_values[code % stride_values.size()];
                    code /= stride_values.size();
                }
                auto source = TensorLayout::strided(*shape, strides, 20);
                check(source.has_value(), "enumerated reshape layout setup");
                const auto original = *source;
                for (const auto& target : targets) {
                    check_small_reshape(*source, target);
                }
                check_small_reshape(*source, source->shape());
                check_same_layout(*source, original);
            }
        }
        shape_count *= 4;
        stride_count *= stride_values.size();
    }
}

void test_reshape_extremes() {
    constexpr auto maximum = std::numeric_limits<std::ptrdiff_t>::max();
    constexpr auto minimum = std::numeric_limits<std::ptrdiff_t>::min();
    constexpr auto size_maximum = std::numeric_limits<std::size_t>::max();
    const auto half = static_cast<std::size_t>(maximum) / 2 + 1;
    auto huge = TensorLayout::strided(make_shape({half * 2}), {1});
    auto zero = TensorLayout::strided(make_shape({size_maximum}), {0}, 7);
    check(huge && zero, "huge reshape setup");
    auto split = huge->reshape_view(make_shape({2, half}));
    check(split && split->offset_of({1, half - 1}) == static_cast<std::size_t>(maximum),
          "reshape handles element counts exceeding signed index maximum");
    auto zero_split = zero->reshape_view(make_shape({3, size_maximum / 3}));
    check(zero_split && zero_split->offset_of({2, size_maximum / 3 - 1}) == 7,
          "huge broadcast reshape preserves zero strides");

    for (const auto stride : {maximum, -maximum}) {
        auto source = TensorLayout::strided(make_shape({2, 2}), {0, stride}, stride < 0 ? maximum : 0);
        check(source.has_value(), "overflowing merge setup");
        auto result = source->reshape_view(make_shape({2, 1, 2}));
        check(result && result->strides()[0] == 0 && result->strides()[2] == stride,
              "overflow in hypothetical merged stride only creates a block boundary");
        auto invalid = source->reshape_view(make_shape({4}));
        check(!invalid && invalid.error() == LayoutError::reshape_not_viewable,
              "reshape cannot cross an overflowing block boundary");
    }
    auto singleton = TensorLayout::strided(make_shape({1, 2, 1}), {minimum, 1, minimum});
    check(singleton.has_value(), "extreme singleton reshape setup");
    auto compact = singleton->reshape_view(make_shape({2}));
    check(compact && compact->strides()[0] == 1, "reshape ignores unused singleton strides");
    auto empty = TensorLayout::strided(make_shape({0, size_maximum, size_maximum}), {minimum, maximum, minimum}, 3);
    check(empty.has_value(), "huge empty reshape setup");
    auto empty_result = empty->reshape_view(make_shape({size_maximum, 0}));
    check(empty_result && !empty_result->address_bounds() && empty_result->offset() == 3
          && empty_result->validate_storage(3).has_value() && !empty_result->validate_storage(2),
          "empty reshape preserves offset without overflowing dimension products");

    auto owned = [] {
        auto source = TensorLayout::contiguous(make_shape({6}), 2);
        check(source.has_value(), "owned reshape setup");
        return source->reshape_view(make_shape({2, 3}));
    }();
    check(owned && owned->offset_of({1, 2}) == 7, "reshape metadata survives source and target destruction");
}

void check_small_layout(std::size_t rows, std::size_t cols,
                        std::ptrdiff_t row_stride, std::ptrdiff_t col_stride,
                        std::ptrdiff_t offset) {
    auto layout = TensorLayout::strided(make_shape({rows, cols}), {row_stride, col_stride}, offset);
    const bool empty = rows == 0 || cols == 0;
    std::ptrdiff_t low = offset;
    std::ptrdiff_t high = offset;
    std::ptrdiff_t next = offset;
    bool contiguous = true;

    // Independent reference: enumerate coordinates instead of reproducing the bounds formula.
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const auto position = offset + static_cast<std::ptrdiff_t>(row) * row_stride
                                         + static_cast<std::ptrdiff_t>(col) * col_stride;
            low = std::min(low, position);
            high = std::max(high, position);
            contiguous = contiguous && position == next;
            ++next;
        }
    }
    check(layout.has_value() == (empty || low >= 0), "enumerated layout validity");
    if (!layout) {
        check(layout.error() == LayoutError::address_before_storage, "enumerated negative address error");
        return;
    }
    check(layout->is_contiguous() == contiguous, "enumerated contiguity");
    if (empty) {
        check(!layout->address_bounds(), "empty layout has no bounds");
        return;
    }
    const auto bounds = layout->address_bounds();
    check(bounds && bounds->first == low && bounds->last == high, "enumerated address bounds");
    check(layout->validate_storage(static_cast<std::size_t>(high) + 1).has_value()
          && !layout->validate_storage(static_cast<std::size_t>(high)), "enumerated storage capacity");
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const auto expected = offset + static_cast<std::ptrdiff_t>(row) * row_stride
                                         + static_cast<std::ptrdiff_t>(col) * col_stride;
            const auto actual = layout->offset_of({row, col});
            check(actual && *actual == static_cast<std::size_t>(expected), "enumerated element position");
        }
    }
}

void test_small_layouts() {
    for (std::size_t rows = 0; rows <= 3; ++rows) {
        for (std::size_t cols = 0; cols <= 3; ++cols) {
            for (std::ptrdiff_t row_stride = -4; row_stride <= 4; ++row_stride) {
                for (std::ptrdiff_t col_stride = -4; col_stride <= 4; ++col_stride) {
                    for (std::ptrdiff_t offset = 0; offset <= 8; ++offset) {
                        check_small_layout(rows, cols, row_stride, col_stride, offset);
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    static_assert(std::is_nothrow_move_constructible_v<TensorLayout>);
    static_assert(std::is_nothrow_move_assignable_v<TensorLayout>);
    static_assert(std::is_same_v<decltype(std::declval<const TensorLayout&>().strides()),
                                 std::span<const std::ptrdiff_t>>);
    test_public_api_and_views();
    test_errors_and_extremes();
    test_empty_layouts();
    test_ownership_and_moves();
    test_transpose_and_permutation_errors();
    test_permutation_mapping();
    test_permutation_edge_cases();
    test_slice_regressions();
    test_slice_extremes();
    test_small_slices();
    test_broadcast_mapping();
    test_broadcast_errors_and_extremes();
    test_reshape_mapping();
    test_reshape_extremes();
    test_small_layouts();
    auto linked = tensor_layout_test::from_other_translation_unit();
    check(linked && linked->offset() == 2 && linked->validate_storage(3).has_value(),
          "public definitions work across translation units");
    std::puts("TensorLayout checks passed (including 11664 enumerated layouts)");
}
