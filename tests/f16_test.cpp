#include <neuralforge/core/f16.h>
#include <neuralforge/core/matrix.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

using neuralforge::f16;

static_assert(f16{1.0f}.bits() == 0x3C00);
static_assert(f16{-0.0f}.bits() == 0x8000);
static_assert(static_cast<float>(f16::from_bits(0xBC00)) == -1.0f);
static_assert(static_cast<float>(f16::max_finite()) == 65504.0f);
static_assert(static_cast<float>(f16::min_normal()) == 0x1p-14f);
static_assert(static_cast<float>(f16::min_subnormal()) == 0x1p-24f);

void check(bool condition, const char* message)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void check_encoding(float input, std::uint16_t expected)
{
    const auto actual = f16{input}.bits();
    if (actual != expected) {
        std::fprintf(stderr, "FAIL: f16(%a): expected 0x%04X, got 0x%04X\n",
                     static_cast<double>(input), static_cast<unsigned>(expected),
                     static_cast<unsigned>(actual));
        std::exit(EXIT_FAILURE);
    }
}

// Independent numerical reference: decode the binary16 value using ldexp,
// rather than assembling binary32 bits or calling the production converters.
float reference_decode(std::uint16_t bits)
{
    const unsigned exponent = (bits >> 10) & 0x1Fu;
    const unsigned fraction = bits & 0x03FFu;
    float value;
    if (exponent == 31) {
        value = fraction == 0 ? std::numeric_limits<float>::infinity()
                              : std::numeric_limits<float>::quiet_NaN();
    } else if (exponent == 0) {
        value = std::ldexp(static_cast<float>(fraction), -24);
    } else {
        value = std::ldexp(static_cast<float>(1024 + fraction),
                           static_cast<int>(exponent) - 25);
    }
    return (bits & 0x8000u) != 0 ? -value : value;
}

void test_all_bit_patterns()
{
    for (std::uint32_t raw = 0; raw < 65536; ++raw) {
        const auto bits = static_cast<std::uint16_t>(raw);
        const auto half = f16::from_bits(bits);
        const float expected = reference_decode(bits);
        const float actual = static_cast<float>(half);

        check(half.bits() == bits, "from_bits preserves all raw bit patterns");
        check(half.is_nan() == std::isnan(expected), "NaN classification");
        check(half.is_inf() == std::isinf(expected), "infinity classification");
        check(half.is_finite() == std::isfinite(expected), "finite classification");
        check(half.is_zero() == (expected == 0.0f), "zero classification");
        check(half.sign_bit() == ((bits & 0x8000u) != 0), "sign classification");

        if (std::isnan(expected)) {
            check(std::isnan(actual), "NaN remains NaN on conversion to float");
            const auto canonical = static_cast<std::uint16_t>((bits & 0x8000u) | 0x7E00u);
            check_encoding(actual, canonical);
            const auto float_bits = std::bit_cast<std::uint32_t>(actual);
            check(float_bits == ((static_cast<std::uint32_t>(bits & 0x8000u) << 16) | 0x7FC00000u),
                  "conversion produces signed canonical quiet NaN");
        } else {
            // Compare bits as well as values so that negative zero is checked.
            if (std::bit_cast<std::uint32_t>(actual) != std::bit_cast<std::uint32_t>(expected)) {
                std::fprintf(stderr, "FAIL: decode 0x%04X: expected %a, got %a\n",
                             static_cast<unsigned>(bits), static_cast<double>(expected),
                             static_cast<double>(actual));
                std::exit(EXIT_FAILURE);
            }
            check_encoding(actual, bits);
        }
    }
}

void test_rounding_midpoints()
{
    const float infinity = std::numeric_limits<float>::infinity();
    // Every adjacent pair of positive finite binary16 values, including the
    // zero/subnormal and subnormal/normal transitions. Midpoints are exact f32.
    for (std::uint32_t raw = 0; raw < 0x7BFFu; ++raw) {
        const auto lower_bits = static_cast<std::uint16_t>(raw);
        const auto upper_bits = static_cast<std::uint16_t>(raw + 1);
        const float midpoint = (reference_decode(lower_bits) + reference_decode(upper_bits)) * 0.5f;
        const float below = std::nextafter(midpoint, -infinity);
        const float above = std::nextafter(midpoint, infinity);
        const auto even_bits = (raw & 1u) == 0 ? lower_bits : upper_bits;

        check_encoding(below, lower_bits);
        check_encoding(midpoint, even_bits);
        check_encoding(above, upper_bits);
        check_encoding(-below, static_cast<std::uint16_t>(lower_bits | 0x8000u));
        check_encoding(-midpoint, static_cast<std::uint16_t>(even_bits | 0x8000u));
        check_encoding(-above, static_cast<std::uint16_t>(upper_bits | 0x8000u));
    }
}

void test_boundaries_and_constants()
{
    const float infinity = std::numeric_limits<float>::infinity();
    check_encoding(0.0f, 0x0000);
    check_encoding(-0.0f, 0x8000);
    check_encoding(65504.0f, 0x7BFF);
    check_encoding(65519.0f, 0x7BFF);
    check_encoding(std::nextafter(65520.0f, 0.0f), 0x7BFF);
    check_encoding(65520.0f, 0x7C00);
    check_encoding(std::nextafter(65520.0f, infinity), 0x7C00);
    check_encoding(-65520.0f, 0xFC00);
    check_encoding(65536.0f, 0x7C00);
    check_encoding(-65536.0f, 0xFC00);
    check_encoding(std::numeric_limits<float>::max(), 0x7C00);
    check_encoding(-std::numeric_limits<float>::max(), 0xFC00);
    check_encoding(infinity, 0x7C00);
    check_encoding(-infinity, 0xFC00);
    check_encoding(std::numeric_limits<float>::denorm_min(), 0x0000);
    check_encoding(-std::numeric_limits<float>::denorm_min(), 0x8000);
    check_encoding(std::numeric_limits<float>::min(), 0x0000);
    check_encoding(-std::numeric_limits<float>::min(), 0x8000);
    check_encoding(0x1p-24f, 0x0001);
    check_encoding(0x1p-25f, 0x0000);
    check_encoding(-0x1p-25f, 0x8000);
    check_encoding(std::numeric_limits<float>::quiet_NaN(), 0x7E00);
    check_encoding(-std::numeric_limits<float>::quiet_NaN(), 0xFE00);
    check_encoding(std::bit_cast<float>(std::uint32_t{0x7F800001}), 0x7E00);

    check(f16::zero().bits() == 0x0000, "zero constant");
    check(f16::one().bits() == 0x3C00, "one constant");
    check(f16::inf().bits() == 0x7C00, "infinity constant");
    check(f16::nan().bits() == 0x7E00, "quiet NaN constant");
    check(f16::max_finite().bits() == 0x7BFF, "maximum finite constant");
    check(f16::min_normal().bits() == 0x0400, "minimum normal constant");
    check(f16::min_subnormal().bits() == 0x0001, "minimum subnormal constant");
}

void test_mixed_comparisons()
{
    constexpr auto one = f16::one();
    constexpr float above = 1.0001f;
    static_assert(one != above && above != one);
    static_assert(one < above && above > one && !(one >= above) && !(above <= one));
    static_assert(one == 1.0f && 1.0f == one);
    static_assert(one < 1.0 + 0x1p-40);

    check(f16::inf() != 65520.0f && 65520.0f < f16::inf(), "finite float stays below infinity");
    check(f16::zero() != 1e-9f && 1e-9f > f16::zero(), "tiny float remains positive");
    check(f16::zero() == -0.0f && 0.0f == f16{-0.0f}, "signed zeros compare equal");
    const auto nan = f16::nan();
    check(nan != 0.0f && !(nan < 0.0f) && !(nan >= 0.0f) && !(0.0f <= nan) && !(0.0f > nan),
          "mixed comparisons with NaN are unordered");
}

void test_matrix_storage()
{
    neuralforge::Matrix<f16> matrix(2, 3, f16{1.5f});
    for (const auto element : matrix.span()) {
        check(static_cast<float>(element) == 1.5f, "Matrix stores initialized f16 values");
    }
    matrix(1, 2) = -2.0f;
    check(matrix(1, 2).bits() == 0xC000, "Matrix element assignment converts float to f16");
    check(static_cast<float>(matrix(1, 2)) == -2.0f, "Matrix reads negative f16 values");
}

} // namespace

int main()
{
    test_all_bit_patterns();
    test_rounding_midpoints();
    test_boundaries_and_constants();
    test_mixed_comparisons();
    test_matrix_storage();
    std::puts("F16 conversion checks passed");
}
