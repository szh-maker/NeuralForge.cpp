#pragma once

#include <expected>
#include <filesystem>
#include <ios>
#include <new>
#include <stdexcept>

#include <neuralforge/engine/engine_result.h>

namespace neuralforge {

// 保留引擎的形状、布局、上下文错误，调用方可以直接在训练与读写接口之间传播错误。
template<typename T>
using IOResult = EngineResult<T>;

namespace detail {

template<typename Fn>
[[nodiscard]] auto try_io(Fn&& fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (const std::length_error&) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    } catch (const std::filesystem::filesystem_error&) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    } catch (const std::ios_base::failure&) {
        return std::unexpected(EngineError{EngineErrorCode::io_error});
    }
}

} // namespace detail
} // namespace neuralforge
