#pragma once

#include <cstddef>
#include <expected>
#include <initializer_list>
#include <limits>
#include <new>
#include <span>
#include <utility>
#include <vector>

namespace neuralforge {

enum class ShapeError {
    rank_too_large,
    element_count_overflow,
    allocation_failure,
    invalid_axis
};

class Shape {
public:
    using size_type = std::size_t;

    // 零维标量：没有纬度，但有一个元素
    Shape() noexcept = default;
    Shape(const Shape&) = default;

    // 移动后，源对象恢复为合法的标量形状
    // 不能直接默认移动：唯独数组移动后，缓存的元素也必须同步
    Shape(Shape&& other) noexcept;
    Shape& operator=(Shape other) noexcept;

    [[nodiscard]] static std::expected<Shape, ShapeError> create(std::span<const size_type> dimensions);
    [[nodiscard]] static std::expected<Shape, ShapeError> create(std::initializer_list<size_type> dimensions);

    [[nodiscard]] size_type rank() const noexcept;
    [[nodiscard]] size_type numel() const noexcept;
    [[nodiscard]] bool is_scalar() const noexcept;
    [[nodiscard]] bool empty() const noexcept;

    // 非拥有只读视图，不延长存储的生命周期。
    // 所有者销毁或赋值替换存储后，原视图失效。
    // 移动和 swap 不改变元素地址，但会转移存储的所有权。
    [[nodiscard]] std::span<const size_type> dimensions() const & noexcept;
    std::span<const size_type> dimensions() const && = delete;
    [[nodiscard]] std::expected<size_type, ShapeError> dimensions(size_type axis) const noexcept;
    
    void swap(Shape& other) noexcept;
    friend void swap(Shape& lhs, Shape& rhs) noexcept;
    friend bool operator==(const Shape& lhs, const Shape& rhs) noexcept;
private:
    Shape(std::vector<size_type> dimensions, size_type count) noexcept;
private:
    std::vector<size_type> dimensions_;
    size_type numel_{1};
};

inline Shape::Shape(Shape&& other) noexcept {
    swap(other);
}

inline Shape& Shape::operator=(Shape other) noexcept {
    swap(other);
    return *this;
 }

 [[nodiscard]] inline std::expected<Shape, ShapeError> Shape::create(std::span<const size_type> dimensions) {
    if(dimensions.size() > std::vector<size_type>{}.max_size()) {
        return std::unexpected(ShapeError::rank_too_large);
    }

    // 检查零维度
    bool has_zero_dimension = false;

    for(const auto dimension : dimensions) {
        if(dimension == 0) {
            has_zero_dimension = true;
            break;
        }
    }

    size_type count = has_zero_dimension ? 0 : 1;

    if(!has_zero_dimension) {
        constexpr auto maximum = std::numeric_limits<size_type>::max();

        for(const auto dimension : dimensions) {
            if(count > maximum / dimension) {
                return std::unexpected(ShapeError::element_count_overflow);
            }
            count *= dimension;
        }
    }

    // Shape 拥有维度数组，不借调用方的 span
    try {
        std::vector<size_type> owned_dimensions;
        if(!dimensions.empty()) {
            owned_dimensions.assign(dimensions.begin(), dimensions.end());
        }
        return Shape(std::move(owned_dimensions), count);
    } catch(const std::bad_alloc&) {
        return std::unexpected(ShapeError::allocation_failure);
    }
 }

 [[nodiscard]] inline std::expected<Shape, ShapeError> Shape::create(std::initializer_list<size_type> dimensions) {
    return create(std::span<const size_type>(dimensions.begin(), dimensions.size()));
 }

[[nodiscard]] inline Shape::size_type Shape::rank() const noexcept {
    return dimensions_.size();
}

[[nodiscard]] inline Shape::size_type Shape::numel() const noexcept {
    return numel_;
}

[[nodiscard]] inline bool Shape::is_scalar() const noexcept {
    return dimensions_.empty();
}

[[nodiscard]] inline bool Shape::empty() const noexcept {
    return numel_ == 0;
}

[[nodiscard]] inline std::span<const Shape::size_type> Shape::dimensions() const & noexcept {
    return dimensions_;
}

[[nodiscard]] inline std::expected<Shape::size_type, ShapeError> Shape::dimensions(size_type axis) const noexcept {
    if(axis >= rank()) {
        return std::unexpected(ShapeError::invalid_axis);
    }
    return dimensions_[axis];
}

inline void Shape::swap(Shape &other) noexcept {
    dimensions_.swap(other.dimensions_);
    std::swap(numel_, other.numel_);
}

inline void swap(Shape& lhs, Shape& rhs) noexcept {
    lhs.swap(rhs);
}

inline bool operator==(const Shape& lhs, const Shape& rhs) noexcept {
    return lhs.dimensions_ == rhs.dimensions_;
}

inline Shape::Shape(std::vector<size_type> dimensions, size_type count) noexcept
        : dimensions_(std::move(dimensions)), numel_(count) {}

}
