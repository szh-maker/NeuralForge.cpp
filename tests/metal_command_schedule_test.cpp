#include <backend/metal/command_schedule.h>

#include <cstddef>
#include <limits>

namespace {

using neuralforge::detail::metal::CommandAction;
using neuralforge::detail::metal::CommandSchedule;
using neuralforge::detail::metal::SubmissionMode;

constexpr CommandSchedule immediate{SubmissionMode::immediate};
constexpr CommandSchedule merged{};
constexpr CommandSchedule sync{SubmissionMode::synchronous, 8, 1};
constexpr CommandSchedule async{SubmissionMode::asynchronous, 8, 4};
constexpr CommandSchedule bounded{SubmissionMode::asynchronous, 2, 2};
constexpr auto maximum = std::numeric_limits<std::size_t>::max();

static_assert(immediate.action(0) == CommandAction::none && immediate.action(1) == CommandAction::flush);
static_assert(merged.action(maximum) == CommandAction::none);
static_assert(sync.action(7) == CommandAction::none && sync.action(8) == CommandAction::flush);
static_assert(async.action(7) == CommandAction::none && async.action(8) == CommandAction::submit);
static_assert(!CommandSchedule{SubmissionMode::asynchronous, 0, 1}.valid());
static_assert(!CommandSchedule{SubmissionMode::asynchronous, 1, 0}.valid());
static_assert(merged.command_count(0) == 0 && async.wait_count(0) == 0);
static_assert(immediate.command_count(32) == 32 && immediate.wait_count(32) == 32);
static_assert(merged.command_count(32) == 1 && merged.wait_count(32) == 1);
static_assert(sync.command_count(32) == 4 && sync.wait_count(32) == 4);
static_assert(async.command_count(32) == 4 && async.wait_count(32) == 1);
static_assert(async.command_count(33) == 5 && async.wait_count(33) == 2);
static_assert(bounded.command_count(7) == 4 && bounded.wait_count(7) == 3);
static_assert(bounded.command_count(maximum) == maximum / 2 + 1);
static_assert(CommandSchedule{SubmissionMode::asynchronous, 1, 1}.wait_count(maximum) == maximum);

} // namespace

int main() {}
