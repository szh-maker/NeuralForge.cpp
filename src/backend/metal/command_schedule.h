#pragma once

#include <algorithm>
#include <cstddef>

namespace neuralforge::detail::metal {

enum class SubmissionMode { immediate, merged, synchronous, asynchronous };
enum class CommandAction { none, submit, flush };

// 调用方定义工作单元。普通批处理按算子派发计数，延迟训练按已编码的统计记录计数。
struct CommandSchedule {
    SubmissionMode mode = SubmissionMode::merged;
    std::size_t submit_every = 1;
    std::size_t max_in_flight = 1;

    [[nodiscard]] constexpr bool valid() const noexcept;
    [[nodiscard]] constexpr CommandAction action(std::size_t units) const noexcept;
    [[nodiscard]] constexpr std::size_t command_size(std::size_t units) const noexcept;
    [[nodiscard]] constexpr std::size_t command_count(std::size_t units) const noexcept;
    [[nodiscard]] constexpr std::size_t wait_count(std::size_t units) const noexcept;
};

constexpr bool CommandSchedule::valid() const noexcept {
    return submit_every != 0 && max_in_flight != 0;
}

constexpr CommandAction CommandSchedule::action(std::size_t units) const noexcept {
    if (units == 0 || mode == SubmissionMode::merged) {
        return CommandAction::none;
    }
    if (mode == SubmissionMode::immediate) {
        return CommandAction::flush;
    }
    if (units < submit_every) {
        return CommandAction::none;
    }
    return mode == SubmissionMode::asynchronous ? CommandAction::submit : CommandAction::flush;
}

constexpr std::size_t CommandSchedule::command_size(std::size_t units) const noexcept {
    if (mode == SubmissionMode::merged) {
        return units;
    }
    return std::min(units, mode == SubmissionMode::immediate ? std::size_t{1} : submit_every);
}

// 统计没有中途宿主访问的完整作用域，尾部不足一组的工作也需要提交。
constexpr std::size_t CommandSchedule::command_count(std::size_t units) const noexcept {
    const auto size = command_size(units);
    return !valid() || size == 0 ? 0 : 1 + (units - 1) / size;
}

constexpr std::size_t CommandSchedule::wait_count(std::size_t units) const noexcept {
    const auto count = command_count(units);
    if (mode != SubmissionMode::asynchronous || count == 0) {
        return count;
    }
    // 每次窗口满时等待最早一条，退出时等待最后一条。
    return count > max_in_flight ? count - max_in_flight + 1 : 1;
}

} // namespace neuralforge::detail::metal
