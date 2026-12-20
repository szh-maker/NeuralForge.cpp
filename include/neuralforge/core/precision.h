#pragma once

#include <concepts>
#include <type_traits>

#include <neuralforge/core/f16.h>

namespace neuralforge {

// 训练参数和梯度支持的元素类型。
template<typename T>
concept TrainingValue = std::same_as<T, std::remove_cv_t<T>> &&
                        (std::floating_point<T> || std::same_as<T, f16>);

// 标签可以与训练数据同类型，也可用整数保存类别索引。
template<typename Target, typename T>
concept TrainingTarget = TrainingValue<T> && (std::same_as<Target, T> ||
    (std::integral<Target> && std::same_as<Target, std::remove_cv_t<Target>> && !std::same_as<Target, bool>));

// 默认保持元素类型，避免降低 double 精度；其他数值类型可以增加特化。
template<typename T>
struct numeric_traits {
    using accumulator_type = T;
};

// F16 存储，F32 乘法与累加。
template<>
struct numeric_traits<f16> {
    using accumulator_type = float;
};

// 算子统一通过此别名查询累加类型，不受 const 和引用修饰影响。
// 内核需要先将操作数转换为该类型，再相乘、累加，最后转换回存储类型。
template<typename T>
using accumulator_t = typename numeric_traits<std::remove_cvref_t<T>>::accumulator_type;

} // namespace neuralforge
