#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <unordered_map>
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
    if (requested == EmbeddingKernel::automatic) {
        // 保守起点。用 Boyer–Moore 投票筛出严格多数候选，再核实次数，低重复率路径无需分配。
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
        if (votes == 0) {
            return {};
        }
        std::size_t frequency = 0;
        for (std::size_t i = 0; i < tokens; ++i) {
            frequency += id_at(i) == candidate;
        }
        if (frequency < min_frequency || frequency <= tokens / 2) {
            return {};
        }
    }

    // 频次转成各组的写入游标，再从左到右一次填入所有 token 位置。
    std::unordered_map<std::uint32_t, std::uint32_t> cursors;
    for (std::size_t i = 0; i < tokens; ++i) {
        ++cursors[id_at(i)];
    }
    plan.packed.resize(embedding_packed_size(cursors.size(), tokens));
    plan.packed[0] = static_cast<std::uint32_t>(cursors.size());
    std::size_t header = 1;
    std::uint32_t begin = 0;
    for (auto& [id, count] : cursors) {
        plan.max_frequency = std::max<std::size_t>(plan.max_frequency, count);
        const auto end = begin + count;
        plan.packed[header++] = id;
        plan.packed[header++] = begin;
        plan.packed[header++] = end;
        count = begin;
        begin = end;
    }
    for (std::size_t i = 0; i < tokens; ++i) {
        auto& cursor = cursors.at(id_at(i));
        plan.packed[header + cursor++] = static_cast<std::uint32_t>(i);
    }
    return plan;
}

} // namespace neuralforge::detail::metal
