#pragma once

#include <cassert>
#include <cstddef>
#include <cstring>
#include <span>
#include <type_traits>

#include <neuralforge/core/tensor_layout.h>

namespace neuralforge::detail {

// 源布局绑定时已校验地址范围。目标必须独立、连续，并能容纳全部逻辑元素。
// 使用字节复制，既保留浮点位模式，也不要求映射的设备内存中已构造 T 对象。
template<typename T>
requires std::is_trivially_copyable_v<T>
void pack_layout(const TensorLayout& layout, std::span<const std::byte> source, std::span<std::byte> destination) noexcept {
    const auto count = layout.shape().numel();
    assert(destination.size() / sizeof(T) == count);
    assert(layout.validate_storage(source.size() / sizeof(T)));
    if (count == 0) {
        return;
    }
    if (layout.is_contiguous()) {
        const auto offset = static_cast<std::size_t>(layout.offset()) * sizeof(T);
        std::memcpy(destination.data(), source.data() + offset, count * sizeof(T));
        return;
    }

    const auto dimensions = layout.shape().dimensions();
    const auto strides = layout.strides();
    for (std::size_t flat = 0; flat < count; ++flat) {
        auto remaining = flat;
        auto position = layout.offset();
        for (auto axis = dimensions.size(); axis > 0;) {
            --axis;
            const auto coordinate = remaining % dimensions[axis];
            remaining /= dimensions[axis];
            if (strides[axis] != 0) {
                position += static_cast<std::ptrdiff_t>(coordinate) * strides[axis];
            }
        }
        const auto offset = static_cast<std::size_t>(position) * sizeof(T);
        std::memcpy(destination.data() + flat * sizeof(T), source.data() + offset, sizeof(T));
    }
}

} // namespace neuralforge::detail
