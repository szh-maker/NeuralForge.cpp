// Design sketch only: declarations and usage, without backend implementations.
// Compile with -fsyntax-only; this is not a runnable CPU/GPU example.
// The executable CPU storage/view subset is in tensor_engine_design.h.
#include "storage_crtp_design.h"

#include <array>
#include <cstddef>
#include <expected>
#include <optional>
#include <span>

#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>

namespace storage_design {

using DeviceInfo = neuralforge::DeviceInfo;

enum class ErrorCode {
    shape_error,
    layout_error,
    size_overflow,
    allocation_failure,
    invalid_tensor,
    device_mismatch,
    element_count_mismatch,
    unsupported_type,
    unsupported_layout,
    overlapping_write,
    backend_unavailable,
    backend_failure
};

// Keep the original shape/layout error when translating into engine errors.
struct Error {
    ErrorCode code;
    std::optional<neuralforge::ShapeError> shape;
    std::optional<neuralforge::LayoutError> layout;
};

template<class T>
using Result = std::expected<T, Error>;

namespace detail {

struct CpuBackend;
struct GpuBackend;

} // namespace detail

template<class Backend>
class Engine;

template<class T>
using Storage = neuralforge::design::Storage<T>;

template<class T>
class Tensor {
public:
    Tensor(const Tensor&) = default;
    // Implement copy assignment by copy-and-swap to preserve the storage/layout pair.
    Tensor& operator=(const Tensor&);
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&&) noexcept = default;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] DeviceInfo device() const noexcept; // requires valid()
    [[nodiscard]] const neuralforge::TensorLayout& layout() const & noexcept;
    const neuralforge::TensorLayout& layout() const && = delete;

private:
    // The engine validates layout against storage before construction.
    Tensor(Storage<T> storage, neuralforge::TensorLayout layout);
    Storage<T> storage_;
    neuralforge::TensorLayout layout_;

    template<class> friend class Engine;
};

// Contract sketch. Backend creation and kernel implementations are separate work.
// CpuBackend and GpuBackend satisfy the same contract at the same layer.
template<class Backend>
class Engine {
public:
    template<class T>
    [[nodiscard]] Result<Tensor<T>> from_host(const neuralforge::Shape& shape, std::span<const T> values);

    template<class T>
    [[nodiscard]] Result<Tensor<T>> zeros(const neuralforge::Shape& shape);

    template<class T>
    [[nodiscard]] Result<Tensor<T>> transpose_view(const Tensor<T>& input);

    template<class T>
    [[nodiscard]] Result<Tensor<T>> reshape_view(const Tensor<T>& input, const neuralforge::Shape& shape);

    template<class T>
    [[nodiscard]] Result<Tensor<T>> slice_view(
        const Tensor<T>& input, std::size_t axis, std::size_t start,
        std::size_t count, std::ptrdiff_t step = 1);

    template<class T>
    [[nodiscard]] Result<Tensor<T>> broadcast_view(const Tensor<T>& input, const neuralforge::Shape& shape);

    template<class T>
    [[nodiscard]] Result<Tensor<T>> clone(const Tensor<T>& input);

    template<class SourceBackend, class T>
    [[nodiscard]] Result<Tensor<T>> copy_from(Engine<SourceBackend>& source_engine, const Tensor<T>& input);

    template<class T>
    [[nodiscard]] Result<void> read(const Tensor<T>& input, std::span<T> destination);

    template<class T>
    [[nodiscard]] Result<void> write(Tensor<T>& output, std::span<const T> values);

    template<class T>
    [[nodiscard]] Result<Tensor<T>> matmul(const Tensor<T>& left, const Tensor<T>& right);

    template<class T>
    [[nodiscard]] Result<Tensor<T>> add_column_bias(const Tensor<T>& input, const Tensor<T>& bias);
};

using CpuEngine = Engine<detail::CpuBackend>;
using GpuEngine = Engine<detail::GpuBackend>;

struct ExampleReadback {
    std::array<float, 6> shared_view;
    std::array<float, 6> independent_clone;
    std::array<float, 6> gpu_copy;
};

// No simulated GPU: these calls need real engines before this can be linked/run.
[[nodiscard]] Result<ExampleReadback> storage_example(CpuEngine& cpu, GpuEngine& gpu) {
    auto shape = neuralforge::Shape::create({2, 3});
    if (!shape) {
        return std::unexpected(Error{ErrorCode::shape_error, shape.error(), std::nullopt});
    }

    const std::array<float, 6> initial{10, 20, 30, 40, 50, 60};
    auto original = cpu.from_host<float>(*shape, initial);
    if (!original) {
        return std::unexpected(original.error());
    }

    auto view = cpu.transpose_view(*original);
    if (!view) {
        return std::unexpected(view.error());
    }

    auto snapshot = cpu.clone(*view);
    if (!snapshot) {
        return std::unexpected(snapshot.error());
    }

    const std::array<float, 6> updated{1, 2, 3, 4, 5, 6};
    auto written = cpu.write<float>(*original, updated);
    if (!written) {
        return std::unexpected(written.error());
    }

    // Explicit source engine handles source ownership and synchronization.
    auto device_copy = gpu.copy_from(cpu, *view);
    if (!device_copy) {
        return std::unexpected(device_copy.error());
    }

    ExampleReadback result{};
    auto shared_read = cpu.read<float>(*view, result.shared_view);
    if (!shared_read) {
        return std::unexpected(shared_read.error());
    }

    auto clone_read = cpu.read<float>(*snapshot, result.independent_clone);
    if (!clone_read) {
        return std::unexpected(clone_read.error());
    }

    auto gpu_read = gpu.read<float>(*device_copy, result.gpu_copy);
    if (!gpu_read) {
        return std::unexpected(gpu_read.error());
    }

    // Required results once the backends are implemented:
    // shared_view       = {1, 4, 2, 5, 3, 6}
    // independent_clone = {10, 40, 20, 50, 30, 60}
    // gpu_copy          = {1, 4, 2, 5, 3, 6}
    return result;
}

// The same formula is instantiated for either engine, with no device branch.
template<class Backend>
[[nodiscard]] Result<Tensor<float>> affine_example(Engine<Backend>& engine, const Tensor<float>& weight, const Tensor<float>& input, const Tensor<float>& bias) {
    auto product = engine.matmul(weight, input);
    if (!product) {
        return std::unexpected(product.error());
    }
    return engine.add_column_bias(*product, bias);
}

template Result<Tensor<float>> affine_example(CpuEngine&, const Tensor<float>&, const Tensor<float>&, const Tensor<float>&);
template Result<Tensor<float>> affine_example(GpuEngine&, const Tensor<float>&, const Tensor<float>&, const Tensor<float>&);

} // namespace storage_design
