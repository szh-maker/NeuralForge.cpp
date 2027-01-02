#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <istream>
#include <string>
#include <utility>

#include <neuralforge/engine/engine_result.h>
#include <neuralforge/io/detail/file_io.h>
#include <neuralforge/io/io_result.h>

namespace neuralforge {

// 按字节读取普通文件，保留换行和内嵌零字节，不检查编码。空文件返回空串。
// 文件不可读或读取期间长度变化返回 io_error，长度无法表示返回 size_overflow。
[[nodiscard]] inline IOResult<std::string> read_text(const std::filesystem::path& path) {
    return detail::try_io([&]() -> IOResult<std::string> {
        auto in = detail::open_input(path);
        if (!in) {
            return std::unexpected(in.error());
        }
        in->seekg(0, std::ios::end);
        const std::streamoff length = in->tellg();
        if (length < 0 || !in->seekg(0, std::ios::beg)) {
            return std::unexpected(EngineError{EngineErrorCode::io_error});
        }

        std::string text;
        if (!std::in_range<std::streamsize>(length) || std::cmp_greater(length, text.max_size())) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        text.resize(static_cast<std::size_t>(length));
        if ((!text.empty() && !in->read(text.data(), static_cast<std::streamsize>(length))) ||
            in->peek() != std::istream::traits_type::eof() || in->bad()) {
            return std::unexpected(EngineError{EngineErrorCode::io_error});
        }
        return text;
    });
}

} // namespace neuralforge
