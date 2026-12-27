#include <neuralforge/engine/cpu_engine.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <latch>
#include <limits>
#include <optional>
#include <semaphore>
#include <source_location>
#include <thread>
#include <utility>
#include <vector>

#include <neuralforge/backend/cpu/cpu_executor.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::EngineErrorCode;
using neuralforge::Shape;
using neuralforge::Tensor;

void check(bool ok, const char* message, std::source_location where = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s:%u %s\n", where.file_name(), where.line(), message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, std::source_location where = std::source_location::current()) {
    check(result.has_value(), "unexpected operation failure", where);
    return std::move(*result);
}

template<typename T>
std::vector<T> read(const CpuEngine& cpu, const Tensor<T>& tensor) {
    std::vector<T> values(tensor.layout().shape().numel());
    check(cpu.read(tensor, values).has_value(), "read CPU tensor");
    return values;
}

void test_executor() {
    neuralforge::detail::CpuExecutor executor(2);
    std::array<std::atomic<unsigned>, 2> visits{};
    std::array<std::binary_semaphore, 2> ready{std::binary_semaphore{0}, std::binary_semaphore{0}};
    // 两个任务相互等待，单线程顺序执行无法通过。限时等待防止调度错误使测试永久挂起。
    const auto parallel = executor.parallel_for(2, [&](std::size_t i) noexcept {
        ++visits[i];
        ready[i].release();
        check(ready[1 - i].try_acquire_for(std::chrono::seconds{5}), "two blocks execute concurrently");
        const auto nested = executor.parallel_for(2, [](std::size_t) noexcept {});
        check(!nested, "nested work falls back without waiting for the same executor");
    });
    check(parallel && visits[0] == 1 && visits[1] == 1, "one visit per block");
}

template<typename T>
void test_parallel_product(const CpuEngine& serial) {
    constexpr std::size_t m = 130, k = 257, n = 273;
    const auto cpu = take(CpuEngine::create(4));
    const auto shape = take(Shape::create({k, 2 * n}));
    std::vector<T> values(shape.numel());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<T>(static_cast<int>(i % 31) - 15) / T{8};
    }
    // 首个点积按 K 顺序计算 2^p + 1 - 2^p，跨深度块合并部分和可能改变结果。
    const T large = std::ldexp(T{1}, std::numeric_limits<T>::digits);
    for (std::size_t i = 0; i < k; ++i) {
        values[i * 2 * n + 1] = T{};
        values[i * 2 * n + 2 * n - 1] = T{1};
    }
    values[1] = large;
    values[64 * 2 * n + 1] = T{1};
    values[(k - 1) * 2 * n + 1] = -large;

    // 左右操作数共享一部分列。非整块尺寸同时覆盖行、列与 K 维的尾块。
    const auto input = take(cpu.from_host<T>(shape, values));
    const auto left = take(cpu.transpose_view(take(cpu.slice_view(input, 1, 1, m, 2))));
    const auto right = take(cpu.slice_view(input, 1, 2 * n - 1, n, -2));
    const auto a = take(serial.copy_from(cpu, left));
    const auto b = take(serial.copy_from(cpu, right));
    const auto expected = read(serial, take(serial.matmul(a, b)));
    check(expected.size() == m * n && expected.front() == T{}, "serial inner-dimension order");

    // 两个调用者使用同一上下文及不同的逻辑行序，同时触发首次计算。
    const auto reversed = take(cpu.slice_view(left, 0, m - 1, m, -1));
    std::latch start{2};
    std::optional<Tensor<T>> second;
    std::jthread worker([&, copy = cpu] {
        start.arrive_and_wait();
        second.emplace(take(copy.matmul(reversed, right)));
    });
    start.arrive_and_wait();
    const auto first = take(cpu.matmul(left, right));
    worker.join();
    check(cpu.check_disjoint(first, *second).has_value(), "concurrent outputs use independent storage");
    check(first.layout().shape() == take(Shape::create({m, n})) && first.layout().is_contiguous() &&
          read(cpu, first) == expected, "parallel product matches serial result");
    const auto other = read(cpu, *second);
    check(other.size() == expected.size(), "reversed product size");
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            check(other[i * n + j] == expected[(m - i - 1) * n + j], "reversed product matches its own input");
        }
    }
    check(read(cpu, take(cpu.matmul(left, right))) == expected, "reuse workers after concurrent calls");
    check(read(cpu, input) == values, "both shared input views remain unchanged");
}

} // namespace

int main() {
    test_executor();
    const auto invalid = CpuEngine::create(0);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_argument, "reject a zero thread count");
    const auto serial = take(CpuEngine::create(1));
    test_parallel_product<float>(serial);
    test_parallel_product<double>(serial);
    test_parallel_product<float>(take(CpuEngine::create()));
}
