#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace neuralforge::detail::metal {

enum class EmbeddingKernel { automatic, atomic, grouped };

// 空计划沿用原子累加。分组计划按 [G, (ID, begin, end) × G, positions...] 存储，
// 每个半开区间相对于 positions 的起点，组内位置按原始 token 顺序递增。
struct EmbeddingPlan {
    std::vector<std::uint32_t> packed;
    std::size_t max_frequency = 0;
};

[[nodiscard]] constexpr std::size_t embedding_packed_size(std::size_t groups, std::size_t tokens) {
    constexpr std::size_t limit = std::numeric_limits<std::int32_t>::max();
    if (tokens >= limit || groups > (limit - 1 - tokens) / 3) {
        throw std::length_error("Embedding group index overflow");
    }
    return 1 + 3 * groups + tokens;
}

// 输入是已经按词表大小校验的连续 size_t 快照。仅按实际出现的 ID 建表。
[[nodiscard]] inline EmbeddingPlan make_embedding_plan(std::span<const std::byte> ids, EmbeddingKernel requested) {
    constexpr std::size_t min_frequency = 128;
    const auto tokens = ids.size() / sizeof(std::size_t);
    if (requested == EmbeddingKernel::atomic || tokens == 0 ||
        (requested == EmbeddingKernel::automatic && tokens < min_frequency)) {
        return {};
    }
    const auto id_at = [&](std::size_t index) {
        std::size_t id;
        std::memcpy(&id, ids.data() + index * sizeof(id), sizeof(id));
        return static_cast<std::uint32_t>(id);
    };

    const auto first = id_at(0);
    std::size_t prefix = 1;
    while (prefix < tokens && id_at(prefix) == first) {
        ++prefix;
    }
    EmbeddingPlan plan;
    if (prefix == tokens) {
        plan.packed.resize(embedding_packed_size(1, tokens));
        plan.packed[0] = 1;
        plan.packed[1] = first;
        plan.packed[2] = 0;
        plan.packed[3] = static_cast<std::uint32_t>(tokens);
        std::iota(plan.packed.begin() + 4, plan.packed.end(), 0u);
        plan.max_frequency = tokens;
        return plan;
    }
    // Boyer–Moore 每次抵消两个不同 ID。若最终票数为零，恰占一半的 ID
    // 必然出现在每一对中，因此只需核实最后一对的两个成员。
    auto candidate = first;
    auto votes = prefix;
    for (auto i = prefix; i < tokens; ++i) {
        const auto id = id_at(i);
        if (votes == 0) {
            candidate = id;
        }
        if (candidate == id) {
            ++votes;
        } else {
            --votes;
        }
    }
    const auto last = id_at(tokens - 1);
    if (requested == EmbeddingKernel::automatic && votes == 0) {
        // 首尾两对没有共同 ID 时直接跳过第二遍扫描，均匀输入通常在这里返回。
        const auto other = id_at(prefix);
        if (candidate != first && last != first && candidate != other && last != other) {
            return {};
        }
    }
    std::size_t candidate_count = 0, last_count = 0;
    for (std::size_t i = 0; i < tokens; ++i) {
        const auto id = id_at(i);
        candidate_count += id == candidate;
        last_count += id == last;
    }
    const auto frequency = std::max(candidate_count, last_count);
    if (requested == EmbeddingKernel::automatic && (frequency < min_frequency || frequency < (tokens + 1) / 2)) {
        return {};
    }

    // 高频行按输入顺序直接放到首段。其余位置用高 32 位 ID、低 32 位原位置
    // 排序，一次分配即可保持组内顺序，临时空间与词表大小无关。
    const auto hot = candidate_count >= last_count ? candidate : last;
    std::vector<std::uint64_t> keys(tokens);
    std::size_t front = 0, rest = frequency;
    for (std::size_t i = 0; i < tokens; ++i) {
        const auto id = id_at(i);
        const auto slot = id == hot ? front++ : rest++;
        keys[slot] = (std::uint64_t{id} << 32) | i;
    }
    std::ranges::sort(std::span{keys}.subspan(frequency));
    std::size_t groups = 1;
    for (std::size_t i = frequency; i < tokens; ++i) {
        groups += (keys[i] >> 32) != (keys[i - 1] >> 32);
    }

    plan.packed.resize(embedding_packed_size(groups, tokens));
    plan.packed[0] = static_cast<std::uint32_t>(groups);
    const auto positions = 1 + 3 * groups;
    std::size_t header = 1;
    for (std::size_t begin = 0; begin < tokens;) {
        const auto id = keys[begin] >> 32;
        auto end = begin;
        do {
            plan.packed[positions + end] = static_cast<std::uint32_t>(keys[end]);
            ++end;
        } while (end < tokens && (keys[end] >> 32) == id);
        plan.packed[header++] = static_cast<std::uint32_t>(id);
        plan.packed[header++] = static_cast<std::uint32_t>(begin);
        plan.packed[header++] = static_cast<std::uint32_t>(end);
        plan.max_frequency = std::max(plan.max_frequency, end - begin);
        begin = end;
    }
    return plan;
}

} // namespace neuralforge::detail::metal
