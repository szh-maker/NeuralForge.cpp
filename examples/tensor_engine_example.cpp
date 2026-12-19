#include "tensor_engine_design.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <span>
#include <utility>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<class T, class Error>
T require(std::expected<T, Error> result, const char* operation) {
    check(result.has_value(), operation);
    return std::move(*result);
}

void show(const char* label, std::span<const float> values) {
    std::printf("%s:", label);
    for (const auto value : values) {
        std::printf(" %g", static_cast<double>(value));
    }
    std::puts("");
}

} // namespace

int main() {
    using neuralforge::Shape;
    using neuralforge::design::CpuEngine;
    using neuralforge::design::EngineErrorCode;

    auto cpu = require(CpuEngine::create(), "create CPU engine");
    auto other_cpu = require(CpuEngine::create(), "create a second CPU context");
    const auto shape = require(Shape::create({2, 3}), "shape {2,3}");

    const std::array<float, 6> initial{10, 20, 30, 40, 50, 60};
    auto original = require(cpu.from_host<float>(shape, initial), "from_host");
    auto view = require(cpu.transpose_view(original), "transpose_view");
    auto snapshot = require(cpu.clone(view), "clone");

    const std::array<float, 6> updated{1, 2, 3, 4, 5, 6};
    check(cpu.write<float>(original, updated).has_value(), "write original");
    auto copied = require(other_cpu.copy_from(cpu, view), "copy across CPU contexts");

    std::array<float, 6> shared_values{}, snapshot_values{}, copied_values{};
    check(cpu.read<float>(view, shared_values).has_value(), "read shared view");
    check(cpu.read<float>(snapshot, snapshot_values).has_value(), "read snapshot");
    check(other_cpu.read<float>(copied, copied_values).has_value(), "read copied tensor");
    check(shared_values == std::array<float, 6>{1, 4, 2, 5, 3, 6}, "shared write visibility");
    check(snapshot_values == std::array<float, 6>{10, 40, 20, 50, 30, 60}, "snapshot independence");
    check(copied_values == shared_values, "logical order of copied view");
    show("shared transpose", shared_values);
    show("independent clone", snapshot_values);
    show("second CPU context", copied_values);

    auto reverse = require(cpu.slice_view(original, 1, 2, 3, -1), "reverse each row");
    std::array<float, 6> reverse_values{};
    check(cpu.read<float>(reverse, reverse_values).has_value(), "read negative strides");
    check(reverse_values == std::array<float, 6>{3, 2, 1, 6, 5, 4}, "reversed row values");
    show("reversed columns", reverse_values);

    const auto bias_shape = require(Shape::create({2, 1}), "bias shape");
    const std::array<float, 2> bias_values{10, 20};
    auto bias = require(cpu.from_host<float>(bias_shape, bias_values), "create bias");
    auto broadcast = require(cpu.broadcast_view(bias, shape), "broadcast bias");
    std::array<float, 6> broadcast_values{};
    check(cpu.read<float>(broadcast, broadcast_values).has_value(), "read zero strides");
    check(broadcast_values == std::array<float, 6>{10, 10, 10, 20, 20, 20}, "broadcast values");
    show("broadcast bias", broadcast_values);

    auto rejected_write = cpu.write<float>(broadcast, updated);
    check(!rejected_write && rejected_write.error().code == EngineErrorCode::overlapping_write,
          "broadcast write is rejected");
    auto rejected_read = cpu.read<float>(copied, copied_values);
    check(!rejected_read && rejected_read.error().code == EngineErrorCode::device_mismatch,
          "same device still requires the correct context");

    std::puts("Tensor CPU example passed: views, clone, explicit transfer and validation.");
}
