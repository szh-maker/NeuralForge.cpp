#pragma once

#include <algorithm>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <span>
#include <system_error>
#include <type_traits>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/io_result.h>

namespace neuralforge {

// 文件交换只使用编码明确的三种定宽浮点类型。
template<typename T>
concept WeightFileValue = std::same_as<T, f16> || std::same_as<T, float> || std::same_as<T, double>;

namespace detail::weights {

static_assert(sizeof(f16) == 2 && std::is_trivially_copyable_v<f16>);
static_assert(sizeof(float) == 4 && sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);
static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t));

// 只转换宿主临时缓冲，不经浮点运算，保留负零和 NaN 的原始位模式。
template<typename T>
void convert_endian(std::span<T> block) noexcept {
    if constexpr (std::endian::native == std::endian::big) {
        for (auto& value : block) {
            std::ranges::reverse(std::as_writable_bytes(std::span{&value, 1}));
        }
    }
}

// 仅清理由本次保存成功创建、尚未改名的临时文件。
struct PendingFile {
    const std::filesystem::path& path;
    bool owned = false;

    ~PendingFile() {
        if (owned) {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    }
};

// 临时文件与目标在同一目录，独占创建并在完整写入后替换目标。
template<typename Encode>
[[nodiscard]] IOResult<void> write_file(const std::filesystem::path& path, Encode&& encode) {
    if (!valid_path(path)) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    }
    std::error_code error;
    const auto dest = std::filesystem::symlink_status(path, error);
    if (dest.type() != std::filesystem::file_type::not_found && !std::filesystem::is_regular_file(dest)) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    }
    auto temporary = path;
    temporary += ".tmp";
    PendingFile pending{temporary};
    std::ofstream out(temporary, std::ios::binary | std::ios::noreplace);
    if (!out) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    }
    pending.owned = true;
    if (auto status = encode(out); !status) {
        return status;
    }
    out.close();
    if (!out) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    }
    std::filesystem::rename(temporary, path, error);
    if (error) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    }
    pending.owned = false;
    return {};
}

} // namespace detail::weights
} // namespace neuralforge
