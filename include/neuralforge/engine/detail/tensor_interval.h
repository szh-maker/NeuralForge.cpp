#pragma once

#include <algorithm>
#include <cassert>
#include <functional>
#include <iterator>
#include <span>

#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge::detail {

// 仅借用非空连续张量的分配标识。调用方须保证索引存活期间仍持有相应张量。
class TensorInterval {
public:
    template<typename T>
    explicit TensorInterval(const Tensor<T>& tensor) noexcept;

    [[nodiscard]] bool operator<(const TensorInterval& other) const noexcept;
    [[nodiscard]] bool overlaps(const TensorInterval& other) const noexcept;
    // 索引已按分配和起点排序，且其中的区间两两不相交。
    [[nodiscard]] bool overlaps_any(std::span<const TensorInterval> index) const noexcept;

private:
    const void* allocation_;
    AddressBounds bounds_;
};

template<typename T>
TensorInterval::TensorInterval(const Tensor<T>& tensor) noexcept
    : allocation_(tensor.storage_.allocation_id()) {
    const auto bounds = tensor.layout().address_bounds();
    assert(bounds && tensor.layout().is_contiguous());
    bounds_ = *bounds;
}

inline bool TensorInterval::operator<(const TensorInterval& other) const noexcept {
    if (allocation_ != other.allocation_) {
        return std::less<const void*>{}(allocation_, other.allocation_);
    }
    return bounds_.first < other.bounds_.first;
}

inline bool TensorInterval::overlaps(const TensorInterval& other) const noexcept {
    return allocation_ == other.allocation_ && bounds_.first <= other.bounds_.last && other.bounds_.first <= bounds_.last;
}

inline bool TensorInterval::overlaps_any(std::span<const TensorInterval> index) const noexcept {
    // 右邻可能落在查询区间中，左邻可能覆盖查询起点。
    const auto right = std::lower_bound(index.begin(), index.end(), *this);
    return (right != index.end() && overlaps(*right)) || (right != index.begin() && overlaps(*std::prev(right)));
}

} // namespace neuralforge::detail
