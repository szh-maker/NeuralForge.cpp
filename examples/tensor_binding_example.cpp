#include <neuralforge/engine/cpu_engine.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <utility>

#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/engine_result.h>

namespace {

void check(bool ok, const char* operation) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", operation);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename Error>
T require(std::expected<T, Error> result, const char* operation) {
    check(result.has_value(), operation);
    return std::move(*result);
}

} // namespace

int main() {
    using namespace neuralforge;
    const auto cpu = require(CpuEngine::create(), "create engine");
    const auto column = require(Shape::create({2, 1}), "column shape");
    const auto target = require(Shape::create({2, 3}), "broadcast shape");
    constexpr std::array initial{10.f, 20.f};
    auto tensor = require(cpu.from_host<float>(column, initial), "create column");
    const auto view = require(cpu.broadcast_view(tensor, target), "broadcast column");
    check(view.device() == tensor.device(), "view preserves the storage device");

    auto copy = view;
    auto moved = std::move(copy);
    check(!copy.valid() && moved.valid(), "move transfers the tensor");
    check(tensor.layout().shape() == column && moved.layout().shape() == target, "independent layouts");

    // 写入原列向量后，广播视图的三个逻辑列都能观察到同一次更新。
    check(cpu.write(tensor, std::array{10.f, 42.f}).has_value(), "write column");
    std::array<float, 6> values{};
    check(cpu.read(moved, values).has_value(), "read broadcast view");
    check(values == std::array{10.f, 10.f, 10.f, 42.f, 42.f, 42.f}, "broadcast observes shared data");

    const auto dims = moved.layout().shape().dimensions();
    std::printf("capacity=%zu, logical elements=%zu\n", initial.size(), values.size());
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (std::size_t col = 0; col < dims[1]; ++col) {
            std::printf("%s%g", col == 0 ? "" : " ", static_cast<double>(values[row * dims[1] + col]));
        }
        std::puts("");
    }

    // 带偏移的布局需要访问位置 1 和 2，超出两个元素的存储范围。
    const auto shifted = require(TensorLayout::contiguous(column, 1), "column with offset");
    const auto status = shifted.validate_storage(initial.size());
    check(!status && status.error() == LayoutError::storage_too_small, "reject offset past end");
    std::puts("shifted column: storage_too_small");

    const auto other = require(CpuEngine::create(), "create another engine");
    const auto foreign = other.read(view, values);
    check(!foreign && foreign.error().code == EngineErrorCode::device_mismatch, "reject a different CPU context");
    const auto invalid = cpu.broadcast_view(copy, target);
    check(!invalid && invalid.error().code == EngineErrorCode::invalid_tensor, "reject a moved-from tensor");
    copy = tensor;
    check(copy.valid() && copy.layout().shape() == column, "reassign a moved-from tensor");

    const auto empty_shape = require(Shape::create({0}), "empty shape");
    auto empty = require(cpu.zeros<float>(empty_shape), "empty tensor");
    const auto owner = std::move(empty);
    check(owner.valid() && owner.layout().shape().empty(), "valid empty tensor");
    const auto no_storage = cpu.read(empty, {});
    check(!no_storage && no_storage.error().code == EngineErrorCode::invalid_tensor,
          "empty layout still requires valid storage");
}
