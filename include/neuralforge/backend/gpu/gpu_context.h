#pragma once

#include <atomic>
#include <cstddef>
#include <expected>
#include <memory>
#include <new>
#include <span>
#include <utility>

#include <neuralforge/core/allocation.h>
#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>

namespace neuralforge {
class GpuEngine;
class TensorLayout;
}

namespace neuralforge::detail {

template<typename T>
class GpuAllocation;

// 每次创建独立的执行上下文。原生设备、队列和缓冲区由后端管理。
class GpuContext final {
public:
    using Result = std::expected<std::shared_ptr<GpuContext>, ContextError>;

    GpuContext(const GpuContext&) = delete;
    GpuContext& operator=(const GpuContext&) = delete;
    GpuContext(GpuContext&&) = delete;
    GpuContext& operator=(GpuContext&&) = delete;
    ~GpuContext() = default;

    [[nodiscard]] static Result create(DeviceInfo device);
    // 仅查询程序是否链接了适配器，不探测硬件。
    [[nodiscard]] static bool metal_linked() noexcept;
    [[nodiscard]] DeviceInfo device() const noexcept;
    // 计算内核能够索引的连续输出元素上限，不限制传输和视图的逻辑尺寸。
    [[nodiscard]] std::size_t max_kernel_elements() const noexcept;

private:
    friend class neuralforge::GpuEngine;

    template<typename T>
    friend class GpuAllocation;

    friend struct MetalAdapter;
    using Factory = Result (*)(DeviceInfo);
    static inline constinit std::atomic<Factory> metal_factory_{nullptr};

    struct State;
    using StateHandle = std::unique_ptr<State, void (*)(State*)>;
    struct Buffer;
    using BufferHandle = std::unique_ptr<Buffer, void (*)(Buffer*)>;
    using BufferResult = std::expected<BufferHandle, AllocationError>;

    struct BufferView {
        const Buffer& buffer;
        const TensorLayout& layout;
    };
    enum class ComputeError { size_overflow, initialization_failure, execution_failure };
    using ComputeResult = std::expected<void, ComputeError>;

    // 每个上下文借用一张静态操作表。仅在设备提交或映射时分派，内核中没有间接调用。
    struct Operations {
        std::size_t max_kernel_elements;
        BufferResult (*allocate)(State&, std::size_t);
        std::span<std::byte> (*map)(Buffer*, std::size_t) noexcept;
        ComputeResult (*matmul_f32)(State&, BufferView, BufferView, Buffer&);
        ComputeResult (*add_column_bias_f32)(State&, BufferView, BufferView, Buffer&);
        ComputeResult (*sum_columns_f32)(State&, BufferView, Buffer&);
        ComputeResult (*where_positive_f32)(State&, BufferView, BufferView, Buffer&);
        ComputeResult (*scaled_difference_f32)(State&, BufferView, BufferView, float, Buffer&);
        ComputeResult (*squared_distance_f32)(State&, BufferView, BufferView, std::size_t, Buffer&);
        ComputeResult (*softmax_f32)(State&, BufferView, Buffer&);
        ComputeResult (*softmax_backward_f32)(State&, BufferView, BufferView, Buffer&);
        ComputeResult (*add_scaled_inplace_f32)(State&, Buffer&, const TensorLayout&, BufferView, float);
    };

    GpuContext(DeviceInfo device, StateHandle state, const Operations& operations) noexcept;
    [[nodiscard]] static Result create_metal(DeviceInfo device);
    [[nodiscard]] BufferResult allocate(std::size_t bytes) const;
    [[nodiscard]] std::span<std::byte> map(Buffer* buffer, std::size_t bytes) const noexcept;

    // 输入视图和输出缓冲区须属于当前上下文。命令执行期间借用，返回前完成设备访问。
    template<auto Operation, typename... Args>
    [[nodiscard]] ComputeResult run(Args&&... args) const;

    DeviceInfo device_;
    StateHandle state_;
    const Operations& operations_;
};

inline GpuContext::GpuContext(DeviceInfo device, StateHandle state, const Operations& operations) noexcept
    : device_(device), state_(std::move(state)), operations_(operations) {}

inline bool GpuContext::metal_linked() noexcept {
    return metal_factory_.load() != nullptr;
}

inline GpuContext::Result GpuContext::create(DeviceInfo device) {
    switch (device.backend) {
    case BackendKind::metal:
        // 当前只支持系统默认设备。关闭后端时仍先校验设备编号。
        if (device.ordinal != 0) {
            return std::unexpected(ContextError::invalid_device);
        }
        try {
            if (const auto factory = metal_factory_.load()) {
                return factory(device);
            }
            return std::unexpected(ContextError::backend_unavailable);
        } catch (const std::bad_alloc&) {
            return std::unexpected(ContextError::allocation_failure);
        }
    case BackendKind::cuda:
        return std::unexpected(ContextError::backend_unavailable);
    case BackendKind::cpu:
        return std::unexpected(ContextError::invalid_device);
    }
    return std::unexpected(ContextError::invalid_device);
}

inline DeviceInfo GpuContext::device() const noexcept {
    return device_;
}

inline std::size_t GpuContext::max_kernel_elements() const noexcept {
    return operations_.max_kernel_elements;
}

inline GpuContext::BufferResult GpuContext::allocate(std::size_t bytes) const {
    return operations_.allocate(*state_, bytes);
}

inline std::span<std::byte> GpuContext::map(Buffer* buffer, std::size_t bytes) const noexcept {
    return operations_.map(buffer, bytes);
}

template<auto Operation, typename... Args>
GpuContext::ComputeResult GpuContext::run(Args&&... args) const {
    return (operations_.*Operation)(*state_, std::forward<Args>(args)...);
}

#if defined(NEURALFORGE_WITH_METAL)
// 只有开启 Metal 的目标引用适配器的构造函数。所有翻译单元使用相同的上下文和工厂定义。
struct MetalAdapter {
    MetalAdapter() noexcept;
};
inline const MetalAdapter metal_adapter;
#endif

} // namespace neuralforge::detail
