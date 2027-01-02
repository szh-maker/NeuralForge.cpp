#pragma once

#include <climits>
#include <cstddef>
#include <expected>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <neuralforge/engine/engine_result.h>

namespace neuralforge {

// 每个字节直接对应一个 ID。保留内嵌零字节，允许在 UTF-8 字符中间切分。
class ByteTokenizer {
public:
    static_assert(CHAR_BIT == 8);
    static constexpr std::size_t vocab_size = 256;

    [[nodiscard]] static EngineResult<std::vector<std::size_t>> encode(std::string_view text);

    // 逐字节还原，不检查 UTF-8 有效性。超出词表的 ID 返回 invalid_argument。
    [[nodiscard]] static EngineResult<std::string> decode(std::span<const std::size_t> ids);
};

inline EngineResult<std::vector<std::size_t>> ByteTokenizer::encode(std::string_view text) {
    std::vector<std::size_t> ids;
    if (text.size() > ids.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        ids.reserve(text.size());
        for (const char byte : text) {
            ids.push_back(static_cast<unsigned char>(byte));
        }
        return ids;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

inline EngineResult<std::string> ByteTokenizer::decode(std::span<const std::size_t> ids) {
    std::string text;
    if (ids.size() > text.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        text.reserve(ids.size());
        for (const auto id : ids) {
            if (id >= vocab_size) {
                return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
            }
            text.push_back(static_cast<char>(id));
        }
        return text;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

} // namespace neuralforge
