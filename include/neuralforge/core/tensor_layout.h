#pragma once

#include <cstddef>
#include <expected>
#include <initializer_list>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>

namespace neuralforge {

enum class LayoutError {
    rank_too_large,
    rank_mismatch,
    negative_offset,
    address_overflow,
    address_before_storage,
    storage_too_small,
    index_out_of_bounds,
    allocation_failure,
    invalid_axis,
    invalid_permutation,
    element_count_overflow,
    invalid_step,
    slice_out_of_bounds,
    broadcast_incompatible,
    element_count_mismatch,
    reshape_not_viewable
};

// 闭区间 [first, last] 以元素为单位。
struct AddressBounds {
    std::ptrdiff_t first;
    std::ptrdiff_t last;
};

class TensorLayout {
public:
    using size_type = std::size_t;
    using index_type = std::ptrdiff_t;
    using Result = std::expected<TensorLayout, LayoutError>;

    TensorLayout() noexcept = default;
    TensorLayout(const TensorLayout&) = default;
    TensorLayout(TensorLayout&& other) noexcept;
    TensorLayout& operator=(TensorLayout other) noexcept;

    // 创建连续行主序布局
    [[nodiscard]] static Result contiguous(const Shape& shape, index_type offset = 0);
    [[nodiscard]] static Result strided(const Shape& shape, std::span<const index_type> strides, index_type offset = 0);
    [[nodiscard]] static Result strided(const Shape& shape, std::initializer_list<index_type> strides, index_type offset = 0);

    // 返回借用引用，不延长布局对象的生命周期
    [[nodiscard]] const Shape& shape() const & noexcept;
    const Shape& shape() const && = delete;

    [[nodiscard]] std::span<const index_type> strides() const & noexcept;
    std::span<const index_type> strides() const && noexcept = delete;

    [[nodiscard]] index_type offset() const noexcept;

    [[nodiscard]] std::optional<AddressBounds> address_bounds() const noexcept;
    [[nodiscard]] bool is_contiguous() const noexcept;
    // 非空二维布局，至少两行共用同一段连续元素。
    [[nodiscard]] bool is_broadcast_row() const noexcept;

    // storage_elements 是存储可容纳的元素数量。
    [[nodiscard]] std::expected<void, LayoutError> validate_storage(size_type storage_elements) const noexcept;

    // 返回相对于存储起点的元素位置
    // 实际访问存储前，还必须通过 validate_storage
    [[nodiscard]] std::expected<size_type, LayoutError> offset_of(std::span<const size_type> indices) const noexcept;
    [[nodiscard]] std::expected<size_type, LayoutError> offset_of(std::initializer_list<const size_type> indices) const noexcept;

    // 创建独立的布局元数据，保留 offset 和原有步长语义
    [[nodiscard]] Result permute(std::span<const size_type> axes) const;
    [[nodiscard]] Result permute(std::initializer_list<size_type> axes) const;

    // 二维转置，等价于 permute({1, 0})
    [[nodiscard]] Result transpose() const;

    [[nodiscard]] Result slice(size_type axis, size_type start, size_type count, index_type step = 1) const;

    // 按右对齐规则广播，保留 offset。仅创建布局元数据，不复制元素。
    // 扩展轴使用零步长，因此不同逻辑坐标可能访问同一存储位置。
    [[nodiscard]] Result broadcast_to(const Shape& target) const;

    // 保持逻辑行主序遍历的存储位置序列，只改变布局元数据
    [[nodiscard]] Result reshape_view(const Shape& target) const;

    void swap(TensorLayout& other) noexcept;
    friend void swap(TensorLayout& lhs, TensorLayout& rhs) noexcept;

private:
    static size_type negative_magnitude(index_type stride) noexcept;
    static Result build(const Shape& shape, std::vector<index_type> strides, index_type offset);
    TensorLayout(Shape shape, std::vector<index_type> strides, index_type offset, std::optional<AddressBounds> bounds) noexcept;
    static LayoutError from_shape_error(ShapeError error) noexcept;
    static std::expected<index_type, LayoutError> checked_stride_scale(index_type stride, size_type factor) noexcept;

    Shape shape_;
    std::vector<index_type> strides_;
    index_type offset_{0};
    std::optional<AddressBounds> bounds_{AddressBounds{0, 0}};
};

inline TensorLayout::TensorLayout(TensorLayout&& other) noexcept {
    swap(other);
}

inline TensorLayout& TensorLayout::operator=(TensorLayout other) noexcept {
    swap(other);
    return *this;
}

[[nodiscard]] inline TensorLayout::Result TensorLayout::contiguous(const Shape& shape, index_type offset) {
    if (offset < 0) {
        return std::unexpected(LayoutError::negative_offset);
    }
    if (shape.rank() > std::vector<index_type>{}.max_size()) {
        return std::unexpected(LayoutError::rank_too_large);
    }

    try {
        std::vector<index_type> strides(shape.rank(), 0);

        if (!shape.empty()) {
            size_type step = 1;
            const auto dimensions = shape.dimensions();
            constexpr auto maximum = std::numeric_limits<index_type>::max();

            for (size_type axis = shape.rank(); axis > 0;) {
                --axis;
                if (step > static_cast<size_type>(maximum)) {
                    if (dimensions[axis] != 1) {
                        return std::unexpected(LayoutError::address_overflow);
                    }
                    // 长度为1的轴不会发生位置移动，不可表示的规范步长可以用0代替
                    strides[axis] = 0;
                } else {
                    strides[axis] = static_cast<index_type>(step);
                }

                // 非空 Shape 已验证总元素数不溢出，因此这里的维度后缀乘积也不会溢出
                if (axis != 0) {
                    step *= dimensions[axis];
                }
            }
        }
        return build(shape, std::move(strides), offset);
    } catch (const std::bad_alloc&) {
        return std::unexpected(LayoutError::allocation_failure);
    }
}

[[nodiscard]] inline TensorLayout::Result TensorLayout::strided(const Shape& shape, std::span<const index_type> strides, index_type offset) {
    if (shape.rank() != strides.size()) {
        return std::unexpected(LayoutError::rank_mismatch);
    }
    if (offset < 0) {
        return std::unexpected(LayoutError::negative_offset);
    }
    if (strides.size() > std::vector<index_type>{}.max_size()) {
        return std::unexpected(LayoutError::rank_too_large);
    }

    try {
        std::vector<index_type> owned_strides;
        if (!strides.empty()) {
            owned_strides.assign(strides.begin(), strides.end());
        }
        return build(shape, std::move(owned_strides), offset);
    } catch (const std::bad_alloc&) {
        return std::unexpected(LayoutError::allocation_failure);
    }
}

[[nodiscard]] inline TensorLayout::Result TensorLayout::strided(const Shape& shape, std::initializer_list<index_type> strides, index_type offset) {
    return strided(shape, std::span<const index_type>(strides.begin(), strides.size()), offset);
}

[[nodiscard]] inline const Shape& TensorLayout::shape() const & noexcept {
    return shape_;
}

[[nodiscard]] inline std::span<const TensorLayout::index_type> TensorLayout::strides() const & noexcept {
    return strides_;
}

[[nodiscard]] inline TensorLayout::index_type TensorLayout::offset() const noexcept {
    return offset_;
}

[[nodiscard]] inline std::optional<AddressBounds> TensorLayout::address_bounds() const noexcept {
    return bounds_;
}

[[nodiscard]] inline bool TensorLayout::is_contiguous() const noexcept {
    if (shape_.empty()) {
        return true;
    }

    size_type expected_stride = 1;
    const auto dimensions = shape_.dimensions();

    for (size_type axis = shape_.rank(); axis > 0;) {
        --axis;

        // 单例轴不影响实际遍历顺序
        if (dimensions[axis] == 1) {
            continue;
        }

        if (strides_[axis] < 0 || static_cast<size_type>(strides_[axis]) != expected_stride) {
            return false;
        }

        expected_stride *= dimensions[axis];
    }
    return true;
}

[[nodiscard]] inline bool TensorLayout::is_broadcast_row() const noexcept {
    const auto dims = shape_.dimensions();
    return dims.size() == 2 && dims[0] > 1 && dims[1] > 0 && strides_[0] == 0 && (dims[1] == 1 || strides_[1] == 1);
}

[[nodiscard]] inline std::expected<void, LayoutError> TensorLayout::validate_storage(size_type storage_elements) const noexcept {
    if (bounds_) {
        if (static_cast<size_type>(bounds_->last) >= storage_elements) {
            return std::unexpected(LayoutError::storage_too_small);
        }
    } else if (static_cast<size_type>(offset_) > storage_elements) {
        // 空布局允许 offset 指向存储末尾，但不能超过末尾
        return std::unexpected(LayoutError::storage_too_small);
    }
    return {};
}

[[nodiscard]] inline std::expected<TensorLayout::size_type, LayoutError> TensorLayout::offset_of(std::span<const size_type> indices) const noexcept {
    if (indices.size() != shape_.rank()) {
        return std::unexpected(LayoutError::rank_mismatch);
    }
    const auto dimensions = shape_.dimensions();

    for (size_type axis = 0; axis < indices.size(); ++axis) {
        if (indices[axis] >= dimensions[axis]) {
            return std::unexpected(LayoutError::index_out_of_bounds);
        }
    }

    size_type position = static_cast<size_type>(offset_);

    for (size_type axis = 0; axis < indices.size(); ++axis) {
        const auto stride = strides_[axis];
        if (stride >= 0) {
            position += indices[axis] * static_cast<size_type>(stride);
        } else {
            position -= indices[axis] * negative_magnitude(stride);
        }
    }
    return position;
}

[[nodiscard]] inline std::expected<TensorLayout::size_type, LayoutError> TensorLayout::offset_of(std::initializer_list<const size_type> indices) const noexcept {
    return offset_of(std::span<const size_type>(indices.begin(), indices.size()));
}

inline void TensorLayout::swap(TensorLayout& other) noexcept {
    shape_.swap(other.shape_);
    strides_.swap(other.strides_);
    std::swap(offset_, other.offset_);
    bounds_.swap(other.bounds_);
}

inline void swap(TensorLayout& lhs, TensorLayout& rhs) noexcept {
    lhs.swap(rhs);
}

inline TensorLayout::size_type TensorLayout::negative_magnitude(index_type stride) noexcept {
    return static_cast<size_type>(-(stride + 1)) + 1;
}

inline TensorLayout::Result TensorLayout::build(const Shape& shape, std::vector<index_type> strides, index_type offset) {
    if (shape.empty()) {
        return TensorLayout(shape, std::move(strides), offset, std::nullopt);
    }
    index_type first = offset;
    index_type last = offset;

    constexpr auto maximum = std::numeric_limits<index_type>::max();
    const auto dimensions = shape.dimensions();

    for (size_type axis = 0; axis < shape.rank(); ++axis) {
        const auto steps = dimensions[axis] - 1;
        const auto stride = strides[axis];

        if (steps == 0 || stride == 0) {
            continue;
        }

        if (stride > 0) {
            const auto available = static_cast<size_type>(maximum - last);
            const auto magnitude = static_cast<size_type>(stride);
            // 先检查，避免乘法或加法发生溢出
            if (steps > available / magnitude) {
                return std::unexpected(LayoutError::address_overflow);
            }
            last += static_cast<index_type>(steps * magnitude);
        } else {
            const auto magnitude = negative_magnitude(stride);
            // 所有负方向位移之和不能超过 offset
            if (steps > static_cast<size_type>(first) / magnitude) {
                return std::unexpected(LayoutError::address_before_storage);
            }
            first -= static_cast<index_type>(steps * magnitude);
        }
    }
    return TensorLayout(shape, std::move(strides), offset, AddressBounds(first, last));
}

inline TensorLayout::TensorLayout(Shape shape, std::vector<index_type> strides, index_type offset, std::optional<AddressBounds> bounds) noexcept
    : shape_(std::move(shape)), strides_(std::move(strides)), offset_(offset), bounds_(bounds) {}

inline LayoutError TensorLayout::from_shape_error(ShapeError error) noexcept {
    switch (error) {
    case ShapeError::rank_too_large:
        return LayoutError::rank_too_large;
    case ShapeError::element_count_overflow:
        return LayoutError::element_count_overflow;
    case ShapeError::allocation_failure:
        return LayoutError::allocation_failure;
    case ShapeError::invalid_axis:
        return LayoutError::invalid_axis;
    }
    std::unreachable();
}

[[nodiscard]] inline TensorLayout::Result TensorLayout::permute(std::span<const size_type> axes) const {
    const auto rank = shape_.rank();
    if (axes.size() != rank) {
        return std::unexpected(LayoutError::rank_mismatch);
    }
    // 先检查范围，避免后续用非法轴号索引辅助数组
    for (const auto axis : axes) {
        if (axis >= rank) {
            return std::unexpected(LayoutError::invalid_axis);
        }
    }

    try {
        std::vector<unsigned char> seen(rank, 0);

        for (const auto axis : axes) {
            if (seen[axis] != 0) {
                return std::unexpected(LayoutError::invalid_permutation);
            }
            seen[axis] = 1;
        }

        // 轴数量正确、范围合法且没有重复，即可保证每个原轴恰好出现一次
        std::vector<size_type> dimensions(rank);
        std::vector<index_type> strides(rank);

        const auto old_dimensions = shape_.dimensions();

        for (size_type axis = 0; axis < rank; ++axis) {
            const auto source_axis = axes[axis];
            dimensions[axis] = old_dimensions[source_axis];
            strides[axis] = strides_[source_axis];
        }

        auto new_shape = Shape::create(std::span<const size_type>(dimensions));
        if (!new_shape) {
            return std::unexpected(from_shape_error(new_shape.error()));
        }
        return build(*new_shape, std::move(strides), offset_);
    } catch (const std::bad_alloc&) {
        return std::unexpected(LayoutError::allocation_failure);
    }
}

[[nodiscard]] inline TensorLayout::Result TensorLayout::permute(std::initializer_list<size_type> axes) const {
    return permute(std::span<const size_type>(axes.begin(), axes.size()));
}

[[nodiscard]] inline TensorLayout::Result TensorLayout::transpose() const {
    return permute({1, 0});
}

[[nodiscard]] inline TensorLayout::Result TensorLayout::slice(size_type axis, size_type start, size_type count, index_type step) const {
    if (axis >= shape_.rank()) {
        return std::unexpected(LayoutError::invalid_axis);
    }
    if (step == 0) {
        return std::unexpected(LayoutError::invalid_step);
    }

    const auto old_dimensions = shape_.dimensions();
    const auto length = old_dimensions[axis];

    if (count == 0) {
        // 空切片允许从轴末尾开始，不计算起点地址
        if (start > length) {
            return std::unexpected(LayoutError::slice_out_of_bounds);
        }
    } else {
        if (start >= length) {
            return std::unexpected(LayoutError::slice_out_of_bounds);
        }
        const auto hops = count - 1;

        if (step > 0) {
            const auto available = length - 1 - start;
            if (hops > available / static_cast<size_type>(step)) {
                return std::unexpected(LayoutError::slice_out_of_bounds);
            }
        } else {
            if (hops > start / negative_magnitude(step)) {
                return std::unexpected(LayoutError::slice_out_of_bounds);
            }
        }
    }

    try {
        std::vector<size_type> dimensions(old_dimensions.begin(), old_dimensions.end());
        dimensions[axis] = count;
        auto new_shape = Shape::create(std::span<const size_type>(dimensions));
        if (!new_shape) {
            return std::unexpected(from_shape_error(new_shape.error()));
        }
        auto strides = strides_;
        if (new_shape->empty()) {
            strides[axis] = 0;
            return build(*new_shape, std::move(strides), offset_);
        }
        const auto old_stride = strides_[axis];
        size_type new_offset = static_cast<size_type>(offset_);

        if (old_stride >= 0) {
            new_offset += start * static_cast<size_type>(old_stride);
        } else {
            new_offset -= start * negative_magnitude(old_stride);
        }

        if (count == 1) {
            strides[axis] = 0;
        } else {
            // 切片至少有两个元素，步长是原布局中两个合法非负地址之差。
            strides[axis] = old_stride * step;
        }
        return build(*new_shape, std::move(strides), static_cast<index_type>(new_offset));
    } catch (const std::bad_alloc&) {
        return std::unexpected(LayoutError::allocation_failure);
    }
}

[[nodiscard]] inline TensorLayout::Result TensorLayout::broadcast_to(const Shape& target) const {
    const auto source_rank = shape_.rank();
    const auto target_rank = target.rank();
    if (target_rank < source_rank) {
        return std::unexpected(LayoutError::rank_mismatch);
    }
    if (target_rank > std::vector<index_type>{}.max_size()) {
        return std::unexpected(LayoutError::rank_too_large);
    }

    const auto source_dimensions = shape_.dimensions();
    const auto target_dimensions = target.dimensions();
    const auto leading = target_rank - source_rank;

    for (size_type axis = 0; axis < source_rank; ++axis) {
        const auto source_length = source_dimensions[axis];
        const auto target_length = target_dimensions[leading + axis];
        if (source_length != target_length && source_length != 1) {
            return std::unexpected(LayoutError::broadcast_incompatible);
        }
    }

    try {
        std::vector<index_type> strides(target_rank, 0);
        for (size_type axis = 0; axis < source_rank; ++axis) {
            const auto target_axis = leading + axis;
            if (source_dimensions[axis] == target_dimensions[target_axis]) {
                strides[target_axis] = strides_[axis];
            }
        }
        return build(target, std::move(strides), offset_);
    } catch (const std::bad_alloc&) {
        return std::unexpected(LayoutError::allocation_failure);
    }
}

inline std::expected<TensorLayout::index_type, LayoutError> TensorLayout::checked_stride_scale(index_type stride, size_type factor) noexcept {
    if (stride == 0 || factor == 0) {
        return index_type{0};
    }

    constexpr auto minimum = std::numeric_limits<index_type>::min();
    constexpr auto maximum = std::numeric_limits<index_type>::max();

    const bool negative = stride < 0;
    const auto magnitude = negative ? negative_magnitude(stride) : static_cast<size_type>(stride);
    const auto limit = negative ? negative_magnitude(minimum) : static_cast<size_type>(maximum);

    if (factor > limit / magnitude) {
        return std::unexpected(LayoutError::address_overflow);
    }

    const auto product = magnitude * factor;

    if (!negative) {
        return static_cast<index_type>(product);
    }

    if (product == negative_magnitude(minimum)) {
        return minimum;
    }

    return -static_cast<index_type>(product);
}

[[nodiscard]] inline TensorLayout::Result TensorLayout::reshape_view(const Shape& target) const {
    if (shape_.numel() != target.numel()) {
        return std::unexpected(LayoutError::element_count_mismatch);
    }
    if (target.rank() > std::vector<index_type>{}.max_size()) {
        return std::unexpected(LayoutError::rank_too_large);
    }

    try {
        if (shape_ == target) {
            return *this;
        }

        std::vector<index_type> strides(target.rank(), 0);

        // 空布局没有访问序列，单元素布局只访问 offset。
        if (shape_.numel() <= 1) {
            return build(target, std::move(strides), offset_);
        }

        const auto source_dimensions = shape_.dimensions();
        const auto target_dimensions = target.dimensions();
        auto source_axis = shape_.rank();
        auto target_axis = target.rank();

        while (source_axis > 0) {
            --source_axis;
            if (source_dimensions[source_axis] == 1) {
                continue;
            }
            auto chunk_elements = source_dimensions[source_axis];
            const auto chunk_stride = strides_[source_axis];

            // 从右向左合并地址步进连续的轴，忽略单例轴
            while (source_axis > 0) {
                const auto previous = source_axis - 1;
                if (source_dimensions[previous] == 1) {
                    --source_axis;
                    continue;
                }

                const auto expected = checked_stride_scale(chunk_stride, chunk_elements);
                if (!expected || *expected != strides_[previous]) {
                    // 期望步长不可表示，只说明这里不能合并
                    break;
                }
                // 非空 Shape 已经保证维度乘积不溢出
                chunk_elements *= source_dimensions[previous];
                --source_axis;
            }

            // 从右侧目标轴开始，完整匹配当前源块
            auto remaining = chunk_elements;
            size_type consumed = 1;

            while (remaining > 1) {
                if (target_axis == 0) {
                    return std::unexpected(LayoutError::reshape_not_viewable);
                }
                --target_axis;
                const auto length = target_dimensions[target_axis];

                if (length == 1) {
                    continue;
                }

                // 此时 numel > 1，目标维度一定非零，目标轴不能跨越两个无法合并的源块
                if (remaining % length != 0) {
                    return std::unexpected(LayoutError::reshape_not_viewable);
                }
                auto stride = checked_stride_scale(chunk_stride, consumed);
                if (!stride) {
                    return std::unexpected(stride.error());
                }
                strides[target_axis] = *stride;

                remaining /= length;
                consumed *= length;
            }
        }

        // 元素总数相等，匹配完所有源块后，剩余目标轴只能是步长已置零的单例轴。
        return build(target, std::move(strides), offset_);
    } catch (const std::bad_alloc&) {
        return std::unexpected(LayoutError::allocation_failure);
    }
}

} // namespace neuralforge
