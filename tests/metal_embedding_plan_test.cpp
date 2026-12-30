#include <backend/metal/embedding_plan.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using neuralforge::detail::metal::EmbeddingKernel;
using neuralforge::detail::metal::EmbeddingPlan;
using neuralforge::detail::metal::embedding_packed_size;
using neuralforge::detail::metal::make_embedding_plan;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

EmbeddingPlan prepare(std::span<const std::size_t> ids, EmbeddingKernel kernel) {
    return make_embedding_plan(std::as_bytes(ids), kernel);
}

void test_selection() {
    using enum EmbeddingKernel;
    for (const auto kernel : {automatic, atomic, grouped}) {
        check(prepare({}, kernel).packed.empty(), "empty snapshot");
    }
    std::vector<std::size_t> ids(127, 7);
    check(prepare(ids, automatic).packed.empty(), "below minimum frequency");
    ids.push_back(7);
    check(prepare(ids, atomic).packed.empty(), "forced atomic bypasses grouping");
    const auto one = prepare(ids, automatic);
    check(one.max_frequency == 128 && one.packed.size() == 132 && one.packed[0] == 1 &&
          one.packed[1] == 7 && one.packed[2] == 0 && one.packed[3] == 128, "minimum repeated group");
    for (std::size_t i = 0; i < ids.size(); ++i) {
        check(one.packed[4 + i] == i, "ordered positions for one ID");
    }

    ids.insert(ids.begin(), 128, 3);
    const auto groups_at_minimum = [&ids] {
        const auto plan = prepare(ids, automatic);
        return !plan.packed.empty() && plan.max_frequency == 128;
    };
    check(groups_at_minimum(), "two equally frequent IDs meet both thresholds");
    // 每一对都恰好抵消。只有 7 达到 50%，它可能是最后一对的任一成员。
    for (std::size_t i = 0; i < 128; ++i) {
        ids[2 * i] = i % 7;
        ids[2 * i + 1] = 7;
    }
    check(groups_at_minimum(), "half of tokens with the hot ID last");
    std::reverse(ids.begin(), ids.end());
    check(groups_at_minimum(), "half of tokens with a cold ID last");
    ids.push_back(0);
    check(prepare(ids, automatic).packed.empty(), "128 of 257 is below half");
    ids.resize(255);
    check(groups_at_minimum(), "128 of 255 is above half");
    ids.resize(253);
    check(prepare(ids, automatic).packed.empty(), "127 of 253 is below the minimum count");
    ids.assign(255, 7);
    std::iota(ids.begin(), ids.begin() + 127, std::size_t{8});
    check(groups_at_minimum(), "strict majority can be absent from the first cancelled pair");
    ids.assign(300, 0);
    std::fill_n(ids.begin(), 80, 1);
    std::fill_n(ids.begin() + 80, 80, 2);
    check(prepare(ids, automatic).packed.empty(), "verify a surviving minority candidate");
    std::iota(ids.begin(), ids.end(), std::size_t{});
    check(prepare(ids, automatic).packed.empty() && prepare(ids, grouped).max_frequency == 1, "all unique");
}

void check_reduction(std::span<const std::size_t> ids, EmbeddingKernel kernel) {
    constexpr std::size_t rows = 11, width = 65;
    using Gradient = std::array<std::array<float, width>, rows>;
    Gradient expected{}, actual{};
    const auto delta = [](std::size_t i, std::size_t c) {
        return static_cast<float>(static_cast<int>((i * 17 + c) % 29) - 14);
    };
    for (std::size_t i = 0; i < ids.size(); ++i) {
        for (std::size_t c = 0; c < width; ++c) {
            expected[ids[i]][c] += delta(i, c);
        }
    }
    const auto plan = prepare(ids, kernel);
    const auto& data = plan.packed;
    check(!data.empty() && data.size() == embedding_packed_size(data[0], ids.size()), "valid packed size");
    std::array<bool, rows> seen{};
    std::size_t next = 0, largest = 0;
    const auto positions = data.size() - ids.size();
    for (std::size_t g = 0; g < data[0]; ++g) {
        const auto id = data[1 + 3 * g];
        const auto begin = data[2 + 3 * g];
        const auto end = data[3 + 3 * g];
        check(id < rows && !seen[id] && begin == next && begin < end && end <= ids.size(), "disjoint row intervals");
        seen[id] = true;
        next = end;
        largest = std::max<std::size_t>(largest, end - begin);
        for (auto j = begin; j < end; ++j) {
            const auto i = data[positions + j];
            check(i < ids.size() && ids[i] == id && (j == begin || data[positions + j - 1] < i), "stable group membership");
            for (std::size_t c = 0; c < width; ++c) {
                actual[id][c] += delta(i, c);
            }
        }
    }
    check(next == ids.size() && largest == plan.max_frequency, "cover all positions and report the largest group");
    check(actual == expected, "all gradient entries agree, including unused rows");
}

void test_limits() {
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    static_assert(embedding_packed_size(1, limit - 4) == limit);
    for (const auto groups : {std::size_t{2}, std::numeric_limits<std::size_t>::max()}) {
        try {
            (void)embedding_packed_size(groups, limit - 4);
            check(false, "reject packed index overflow");
        } catch (const std::length_error&) {
        }
    }
    const std::array<std::size_t, 3> sparse{limit - 1, 0, limit - 1};
    std::array<std::byte, sizeof(sparse) + 1> bytes{};
    std::memcpy(bytes.data() + 1, sparse.data(), sizeof(sparse));
    const auto plan = make_embedding_plan(std::span{bytes}.subspan(1), EmbeddingKernel::grouped);
    check(plan.packed.size() == 10 && plan.packed[0] == 2 && plan.max_frequency == 2 &&
          (plan.packed[1] == limit - 1 || plan.packed[4] == limit - 1), "unaligned sparse IDs near the index limit");
}

} // namespace

int main() {
    test_selection();
    test_limits();
    // 强制分组时，票选候选和最后一项都可能不是频次最高的 ID。
    check_reduction(std::array<std::size_t, 7>{3, 1, 3, 2, 3, 1, 0}, EmbeddingKernel::grouped);
    std::vector<std::size_t> ids(1025, 9);
    check_reduction(ids, EmbeddingKernel::automatic);
    for (std::size_t i = 0; i < ids.size(); i += 3) {
        ids[i] = i % 7;
    }
    check_reduction(ids, EmbeddingKernel::automatic);
    check_reduction(ids, EmbeddingKernel::grouped);
}
