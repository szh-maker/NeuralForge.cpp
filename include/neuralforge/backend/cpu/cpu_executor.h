#pragma once

#include <algorithm>
#include <atomic>
#include <coroutine>
#include <cstddef>
#include <exception>
#include <memory>
#include <new>
#include <semaphore>
#include <thread>
#include <type_traits>
#include <utility>

namespace neuralforge::detail {

// 每个工作线程同一时间只接收一个协程。调用线程也参与计算，返回前等待全部协程退出。
class CpuExecutor final {
public:
    explicit CpuExecutor(std::size_t threads);

    // 同一引擎的并发调用或嵌套调用遇到忙碌的执行器时返回 false，由调用方走串行路径。
    template<typename Fn>
        requires std::is_nothrow_invocable_v<const Fn&, std::size_t>
    [[nodiscard]] bool parallel_for(std::size_t count, const Fn& fn) noexcept;

private:
    class Worker {
    public:
        Worker();
        ~Worker();

        [[nodiscard]] bool await_ready() const noexcept;
        void await_suspend(std::coroutine_handle<> task) noexcept;
        void await_resume() const noexcept;
        void wait() noexcept;

    private:
        void run() noexcept;

        std::binary_semaphore ready_{0};
        std::binary_semaphore done_{0};
        std::coroutine_handle<> task_{};
        std::jthread thread_;
    };

    // 协程先在调用方启动，挂起后由 Worker 唯一持有，执行结束时自动释放帧。
    struct Task {
        struct promise_type {
            Task get_return_object() const noexcept;
            std::suspend_never initial_suspend() const noexcept;
            std::suspend_never final_suspend() const noexcept;
            void return_void() const noexcept;
            [[noreturn]] void unhandled_exception() const noexcept;
        };
    };

    template<typename Work>
    static Task dispatch(Worker& worker, const Work& work);

    std::size_t worker_count_;
    std::unique_ptr<Worker[]> workers_;
    std::atomic_flag busy_{};
};

inline CpuExecutor::CpuExecutor(std::size_t threads)
    : worker_count_(threads - 1), workers_(std::make_unique<Worker[]>(worker_count_)) {}

inline CpuExecutor::Worker::Worker() : thread_([this] { run(); }) {}

inline CpuExecutor::Worker::~Worker() {
    // 同步调用已结束，此时没有待执行任务。先唤醒，jthread 再于信号量析构前 join。
    ready_.release();
}

inline bool CpuExecutor::Worker::await_ready() const noexcept { return false; }

inline void CpuExecutor::Worker::await_suspend(std::coroutine_handle<> task) noexcept {
    task_ = task;
    ready_.release();
}

inline void CpuExecutor::Worker::await_resume() const noexcept {}

inline void CpuExecutor::Worker::wait() noexcept {
    done_.acquire();
}

inline void CpuExecutor::Worker::run() noexcept {
    for (;;) {
        ready_.acquire();
        const auto task = std::exchange(task_, {});
        if (!task) {
            return;
        }
        task.resume();
        done_.release();
    }
}

inline CpuExecutor::Task CpuExecutor::Task::promise_type::get_return_object() const noexcept { return {}; }
inline std::suspend_never CpuExecutor::Task::promise_type::initial_suspend() const noexcept { return {}; }
inline std::suspend_never CpuExecutor::Task::promise_type::final_suspend() const noexcept { return {}; }
inline void CpuExecutor::Task::promise_type::return_void() const noexcept {}
inline void CpuExecutor::Task::promise_type::unhandled_exception() const noexcept { std::terminate(); }

template<typename Work>
CpuExecutor::Task CpuExecutor::dispatch(Worker& worker, const Work& work) {
    co_await worker;
    work();
}

template<typename Fn>
    requires std::is_nothrow_invocable_v<const Fn&, std::size_t>
bool CpuExecutor::parallel_for(std::size_t count, const Fn& fn) noexcept {
    if (count < 2 || busy_.test_and_set(std::memory_order_acquire)) {
        return false;
    }
    // 只为每个参与的工作线程启动一次协程。快线程可以继续领取余下的块。
    std::atomic<std::size_t> next{0};
    const auto work = [&]() noexcept {
        for (;;) {
            const auto index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= count) {
                return;
            }
            fn(index);
        }
    };
    const auto active = std::min(count - 1, worker_count_);
    std::size_t started = 0;
    try {
        for (; started < active; ++started) {
            dispatch(workers_[started], work);
        }
    } catch (const std::bad_alloc&) {
        // 协程帧分配失败时，已启动的线程和调用方仍能处理所有剩余块。
    }
    work();
    for (std::size_t i = 0; i < started; ++i) {
        workers_[i].wait();
    }
    busy_.clear(std::memory_order_release);
    return true;
}

} // namespace neuralforge::detail
