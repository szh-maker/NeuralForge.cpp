#pragma once

#include <bit>
#include <compare>
#include <concepts>
#include <cstdint>
#include <limits>

namespace neuralforge {

namespace detail::binary16 {

// 位转换实现要求宿主 float 使用 IEEE binary32。
static_assert(sizeof(float) == sizeof(std::uint32_t));
static_assert(std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<float>::radix == 2 &&
              std::numeric_limits<float>::digits == 24 &&
              std::numeric_limits<float>::max_exponent == 128 &&
              std::numeric_limits<float>::min_exponent == -125);

// 右移并执行“最近舍入、中点取偶数”
// 要求 1 <= shift <= 24，当前调用只使用 13～24。
[[nodiscard]] constexpr std::uint32_t round_shift_right(std::uint32_t value, unsigned shift) noexcept {
    const auto retained = value >> shift;
    const auto remainder = value & ((std::uint32_t{1} << shift) - 1);
    const auto halfway = std::uint32_t{1} << (shift - 1);
    const bool round_up = remainder > halfway || (remainder == halfway && (retained & 1u) != 0);
    return retained + static_cast<std::uint32_t>(round_up);
}

[[nodiscard]] constexpr std::uint16_t float_to_half_bits(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto exponent = (bits >> 23) & 0xFFu;
    const auto fraction = bits & 0x007FFFFFu;

    if (exponent == 0xFFu) {
        return static_cast<std::uint16_t>(sign | (fraction == 0 ? 0x7C00u : 0x7E00u));
    }

    // F32 指数偏置为 127，F16 指数偏置为 15
    const int half_exponent = static_cast<int>(exponent) - 127 + 15;

    // 超出 F16 的有限指数范围
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }

    // F16 次正规数或零
    if (half_exponent <= 0) {
        // 小于最小次正规数的一半，舍入为带符号的零
        // F32 自身的零和次正规数也在这里处理
        if (half_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }

        // 恢复 F32 正规数隐含的最高位 1
        const auto significand = fraction | 0x00800000u;
        const auto shift = static_cast<unsigned>(14 - half_exponent);
        const auto rounded = round_shift_right(significand, shift);
        // rounded 可能进位为 0x0400，即最小正规数
        return static_cast<std::uint16_t>(sign | rounded);
    }

    // 正规数的 23 位尾数缩减为 10 位。
    const auto rounded = round_shift_right(fraction, 13);

    // 使用加法，使尾数舍入产生的进位同步增加指数。
    // 最大有限数附近也可能因此进为无穷
    const auto magnitude = (static_cast<std::uint32_t>(half_exponent) << 10) + rounded;

    return static_cast<std::uint16_t>(sign | magnitude);
}

[[nodiscard]] constexpr float half_bits_to_float(std::uint16_t bits) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const auto exponent = (static_cast<std::uint32_t>(bits) >> 10) & 0x1Fu;
    auto fraction = static_cast<std::uint32_t>(bits) & 0x3FFu;

    // 零或次正规数
    if (exponent == 0) {
        if (fraction == 0) {
            return std::bit_cast<float>(sign);
        }

        // 将次正规数的有效位数左移，转为正规表示
        int unbiased_exponent = -14;

        while ((fraction & 0x0400u) == 0) {
            fraction <<= 1;
            --unbiased_exponent;
        }

        // 去掉正规化后隐含的最高位 1
        fraction &= 0x03FFu;

        const auto float_exponent = static_cast<std::uint32_t>(unbiased_exponent + 127);

        return std::bit_cast<float>(sign | (float_exponent << 23) | (fraction << 13));
    }

    // 无穷或 NaN
    if (exponent == 0x1Fu) {
        return std::bit_cast<float>(sign | (fraction == 0 ? 0x7F800000u : 0x7FC00000u));
    }

    // 正规数需要调整指数偏置 (127 - 15)，并扩展尾数。
    return std::bit_cast<float>(sign | ((exponent + 112u) << 23) | (fraction << 13));
}

} // namespace detail::binary16

class f16 {
public:
    using storage_type = std::uint16_t;

    constexpr f16() noexcept = default;

    // 数值转换，采用最近舍入，中点取偶数
    constexpr f16(float value) noexcept;
    [[nodiscard]] constexpr explicit operator float() const noexcept;

    // 原始位模式访问，不做数值转换
    [[nodiscard]] static constexpr f16 from_bits(storage_type bits) noexcept;
    [[nodiscard]] constexpr storage_type bits() const noexcept { return bits_; }

    // 数值分类
    [[nodiscard]] constexpr bool is_zero() const noexcept;
    [[nodiscard]] constexpr bool is_finite() const noexcept;
    [[nodiscard]] constexpr bool is_inf() const noexcept;
    [[nodiscard]] constexpr bool is_nan() const noexcept;
    [[nodiscard]] constexpr bool sign_bit() const noexcept;

    // 常用数值
    [[nodiscard]] static constexpr f16 zero() noexcept;
    [[nodiscard]] static constexpr f16 one() noexcept;
    [[nodiscard]] static constexpr f16 inf() noexcept;
    [[nodiscard]] static constexpr f16 nan() noexcept;
    [[nodiscard]] static constexpr f16 max_finite() noexcept;
    [[nodiscard]] static constexpr f16 min_normal() noexcept;
    [[nodiscard]] static constexpr f16 min_subnormal() noexcept;

    // 一元运算
    [[nodiscard]] constexpr f16 operator+() const noexcept;
    [[nodiscard]] constexpr f16 operator-() const noexcept;

    // 两个 f16 的运算结果为 f16。
    [[nodiscard]] constexpr f16 operator+(f16 rhs) const noexcept;
    [[nodiscard]] constexpr f16 operator-(f16 rhs) const noexcept;
    [[nodiscard]] constexpr f16 operator*(f16 rhs) const noexcept;
    [[nodiscard]] constexpr f16 operator/(f16 rhs) const noexcept;

    // f16 与宿主 float 标量的运算结果仍为 f16。
    [[nodiscard]] constexpr f16 operator+(float rhs) const noexcept;
    [[nodiscard]] constexpr f16 operator-(float rhs) const noexcept;
    [[nodiscard]] constexpr f16 operator*(float rhs) const noexcept;
    [[nodiscard]] constexpr f16 operator/(float rhs) const noexcept;

    constexpr f16& operator+=(f16 rhs) noexcept;
    constexpr f16& operator-=(f16 rhs) noexcept;
    constexpr f16& operator*=(f16 rhs) noexcept;
    constexpr f16& operator/=(f16 rhs) noexcept;

    constexpr f16& operator+=(float rhs) noexcept;
    constexpr f16& operator-=(float rhs) noexcept;
    constexpr f16& operator*=(float rhs) noexcept;
    constexpr f16& operator/=(float rhs) noexcept;

    // 按浮点数值比较，不能按 bits_ 比较
    [[nodiscard]] constexpr bool operator==(f16 rhs) const noexcept;
    [[nodiscard]] constexpr bool operator!=(f16 rhs) const noexcept;
    [[nodiscard]] constexpr bool operator<(f16 rhs) const noexcept;
    [[nodiscard]] constexpr bool operator<=(f16 rhs) const noexcept;
    [[nodiscard]] constexpr bool operator>(f16 rhs) const noexcept;
    [[nodiscard]] constexpr bool operator>=(f16 rhs) const noexcept;

    // 混合比较只提升 f16，避免将另一侧的浮点数提前舍入。
    template<std::floating_point F>
    [[nodiscard]] constexpr bool operator==(F rhs) const noexcept;

    template<std::floating_point F>
    [[nodiscard]] constexpr std::partial_ordering operator<=>(F rhs) const noexcept;

private:
    storage_type bits_{0};
};

// float 在左侧的算术运算
[[nodiscard]] constexpr f16 operator+(float lhs, f16 rhs) noexcept;
[[nodiscard]] constexpr f16 operator-(float lhs, f16 rhs) noexcept;
[[nodiscard]] constexpr f16 operator*(float lhs, f16 rhs) noexcept;
[[nodiscard]] constexpr f16 operator/(float lhs, f16 rhs) noexcept;

constexpr f16::f16(float value) noexcept : bits_(detail::binary16::float_to_half_bits(value)) {}

constexpr f16::operator float() const noexcept {
    return detail::binary16::half_bits_to_float(bits_);
}

constexpr f16 f16::from_bits(storage_type bits) noexcept {
    f16 result;
    result.bits_ = bits;
    return result;
}

constexpr bool f16::is_zero() const noexcept {
    // 忽略符号，同时识别正零和负零
    return (bits_ & 0x7FFFu) == 0;
}

constexpr bool f16::is_finite() const noexcept {
    // 指数不是全1，即为有限值
    return (bits_ & 0x7C00u) != 0x7C00u;
}

constexpr bool f16::is_inf() const noexcept {
    // 指数全1，尾数为0
    return (bits_ & 0x7FFFu) == 0x7C00u;
}

constexpr bool f16::is_nan() const noexcept {
    // 指数全是1，尾数非0
    return (bits_ & 0x7C00u) == 0x7C00u && (bits_ & 0x03FFu) != 0;
}

constexpr bool f16::sign_bit() const noexcept {
    return (bits_ & 0x8000u) != 0;
}

constexpr f16 f16::zero() noexcept {
    return from_bits(0x0000);
}

constexpr f16 f16::one() noexcept {
    return from_bits(0x3C00);
}

constexpr f16 f16::inf() noexcept {
    return from_bits(0x7C00);
}

constexpr f16 f16::nan() noexcept {
    return from_bits(0x7E00);
}

constexpr f16 f16::max_finite() noexcept {
    return from_bits(0x7BFF);
}

constexpr f16 f16::min_normal() noexcept {
    return from_bits(0x0400);
}

constexpr f16 f16::min_subnormal() noexcept {
    return from_bits(0x0001);
}

constexpr f16 f16::operator+() const noexcept {
    return *this;
}

constexpr f16 f16::operator-() const noexcept {
    return from_bits(static_cast<storage_type>(bits_ ^ 0x8000u));
}

constexpr f16 f16::operator+(f16 rhs) const noexcept {
    return f16{static_cast<float>(*this) + static_cast<float>(rhs)};
}

constexpr f16 f16::operator-(f16 rhs) const noexcept {
    return f16{static_cast<float>(*this) - static_cast<float>(rhs)};
}

constexpr f16 f16::operator*(f16 rhs) const noexcept {
    return f16{static_cast<float>(*this) * static_cast<float>(rhs)};
}

constexpr f16 f16::operator/(f16 rhs) const noexcept {
    return f16{static_cast<float>(*this) / static_cast<float>(rhs)};
}

constexpr f16 f16::operator+(float rhs) const noexcept {
    return f16{static_cast<float>(*this) + rhs};
}

constexpr f16 f16::operator-(float rhs) const noexcept {
    return f16{static_cast<float>(*this) - rhs};
}

constexpr f16 f16::operator*(float rhs) const noexcept {
    return f16{static_cast<float>(*this) * rhs};
}

constexpr f16 f16::operator/(float rhs) const noexcept {
    return f16{static_cast<float>(*this) / rhs};
}

constexpr f16 operator+(float lhs, f16 rhs) noexcept {
    return f16{lhs + static_cast<float>(rhs)};
}

constexpr f16 operator-(float lhs, f16 rhs) noexcept {
    return f16{lhs - static_cast<float>(rhs)};
}

constexpr f16 operator*(float lhs, f16 rhs) noexcept {
    return f16{lhs * static_cast<float>(rhs)};
}

constexpr f16 operator/(float lhs, f16 rhs) noexcept {
    return f16{lhs / static_cast<float>(rhs)};
}

constexpr f16& f16::operator+=(f16 rhs) noexcept {
    return *this = *this + rhs;
}

constexpr f16& f16::operator-=(f16 rhs) noexcept {
    return *this = *this - rhs;
}

constexpr f16& f16::operator*=(f16 rhs) noexcept {
    return *this = *this * rhs;
}

constexpr f16& f16::operator/=(f16 rhs) noexcept {
    return *this = *this / rhs;
}

constexpr f16& f16::operator+=(float rhs) noexcept {
    return *this = *this + rhs;
}

constexpr f16& f16::operator-=(float rhs) noexcept {
    return *this = *this - rhs;
}

constexpr f16& f16::operator*=(float rhs) noexcept {
    return *this = *this * rhs;
}

constexpr f16& f16::operator/=(float rhs) noexcept {
    return *this = *this / rhs;
}

constexpr bool f16::operator==(f16 rhs) const noexcept {
    return static_cast<float>(*this) == static_cast<float>(rhs);
}

constexpr bool f16::operator!=(f16 rhs) const noexcept {
    return static_cast<float>(*this) != static_cast<float>(rhs);
}

constexpr bool f16::operator<(f16 rhs) const noexcept {
    return static_cast<float>(*this) < static_cast<float>(rhs);
}

constexpr bool f16::operator<=(f16 rhs) const noexcept {
    return static_cast<float>(*this) <= static_cast<float>(rhs);
}

constexpr bool f16::operator>(f16 rhs) const noexcept {
    return static_cast<float>(*this) > static_cast<float>(rhs);
}

constexpr bool f16::operator>=(f16 rhs) const noexcept {
    return static_cast<float>(*this) >= static_cast<float>(rhs);
}

template<std::floating_point F>
constexpr bool f16::operator==(F rhs) const noexcept {
    return static_cast<float>(*this) == rhs;
}

template<std::floating_point F>
constexpr std::partial_ordering f16::operator<=>(F rhs) const noexcept {
    return static_cast<float>(*this) <=> rhs;
}

} // namespace neuralforge
