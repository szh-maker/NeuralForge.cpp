#pragma once

#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <system_error>

#include <neuralforge/engine/engine_result.h>
#include <neuralforge/io/io_result.h>

namespace neuralforge::detail {

// 避免传给操作系统的路径在内嵌空字符处截断。
[[nodiscard]] inline bool valid_path(const std::filesystem::path& path) noexcept {
    using Path = std::filesystem::path;
    return path.has_filename() && path.native().find(Path::value_type{}) == Path::string_type::npos;
}

[[nodiscard]] inline IOResult<std::ifstream> open_input(const std::filesystem::path& path) {
    std::error_code error;
    if (!valid_path(path) || !std::filesystem::is_regular_file(path, error)) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    }
    return in;
}

} // namespace neuralforge::detail
