#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <new>
#include <optional>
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

struct EmbeddingGroups;
struct AdamWDevicePlan;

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
    friend struct EmbeddingGroups;
    friend struct AdamWDevicePlan;
    using Factory = Result (*)(DeviceInfo);
    static inline constinit std::atomic<Factory> metal_factory_{nullptr};

    struct State;
    using StateHandle = std::unique_ptr<State, void (*)(State*)>;
    struct Buffer;
    // 批内缓存和当前分配可同时持有缓冲区，借用者只通过 GpuAllocation 访问。
    using BufferHandle = std::shared_ptr<Buffer>;
    using BufferResult = std::expected<BufferHandle, AllocationError>;

    struct BufferView {
        const Buffer& buffer;
        const TensorLayout& layout;
    };
    struct MutableBufferView {
        Buffer& buffer;
        const TensorLayout& layout;
    };
    struct AdamWCoefficients {
        float beta1;
        float beta2;
        float correction1;
        float sqrt_correction2;
        float learning_rate;
        float epsilon;
        float decay_factor;
    };
    struct AdamWBindingView {
        MutableBufferView value;
        std::optional<BufferView> gradient;
        MutableBufferView first;
        MutableBufferView second;
        bool decay;
    };
    // index_bytes 为零时标签是与得分同形的 float 权重，其他情况按整数类型读取。
    struct TargetView {
        BufferView values;
        std::uint32_t index_bytes;
        bool signed_index;
    };
    struct BatchTotals {
        double weighted_loss = 0;
        std::size_t correct = 0;
        std::size_t total = 0;
    };
    enum class ComputeError { size_overflow, invalid_argument, allocation_failure, initialization_failure, execution_failure };
    using ComputeResult = std::expected<void, ComputeError>;

    // 每个上下文借用一张静态操作表。仅在设备提交或映射时分派，内核中没有间接调用。
    struct Operations {
        std::size_t max_kernel_elements;
        BufferResult (*allocate)(State&, std::size_t);
        std::span<std::byte> (*map)(State&, Buffer*, std::size_t) noexcept;
        ComputeResult (*with_command_batch)(State&, void*, void (*)(void*), BatchTotals*);
        ComputeResult (*gather_columns)(State&, BufferView, std::span<const std::size_t>, std::size_t, Buffer&);
        ComputeResult (*prepare_embedding_groups)(State&, std::span<const std::byte>, std::shared_ptr<const EmbeddingGroups>&);
        ComputeResult (*embedding_f32)(State&, BufferView, BufferView, bool, Buffer&);
        ComputeResult (*embedding_backward_f32)(State&, BufferView, BufferView, std::size_t, bool, const EmbeddingGroups*, Buffer&);
        ComputeResult (*matmul_f32)(State&, BufferView, BufferView, Buffer&);
        ComputeResult (*batched_matmul_f32)(State&, BufferView, BufferView, bool, Buffer&);
        ComputeResult (*pack_heads_f32)(State&, std::span<const BufferView>, Buffer&);
        ComputeResult (*matmul_bias_f32)(State&, BufferView, BufferView, BufferView, bool, Buffer&);
        ComputeResult (*add_column_bias_f32)(State&, BufferView, BufferView, Buffer&);
        ComputeResult (*sum_columns_f32)(State&, BufferView, Buffer&);
        ComputeResult (*where_positive_f32)(State&, BufferView, BufferView, Buffer&);
        ComputeResult (*gelu_f32)(State&, BufferView, Buffer&);
        ComputeResult (*gelu_backward_f32)(State&, BufferView, BufferView, Buffer&);
        ComputeResult (*scaled_difference_f32)(State&, BufferView, BufferView, float, Buffer&);
        ComputeResult (*squared_distance_f32)(State&, BufferView, BufferView, std::size_t, Buffer&);
        ComputeResult (*softmax_f32)(State&, BufferView, Buffer&);
        ComputeResult (*softmax_backward_f32)(State&, BufferView, BufferView, Buffer&);
        ComputeResult (*causal_softmax_f32)(State&, BufferView, float, Buffer&);
        ComputeResult (*causal_softmax_backward_f32)(State&, BufferView, BufferView, float, Buffer&);
        ComputeResult (*layer_norm_f32)(State&, BufferView, BufferView, BufferView, float, Buffer&, Buffer*);
        ComputeResult (*layer_norm_dx_f32)(State&, BufferView, BufferView, BufferView, Buffer&);
        ComputeResult (*layer_norm_params_f32)(State&, BufferView, BufferView, Buffer&, Buffer&);
        ComputeResult (*argmax_columns_f32)(State&, BufferView, Buffer&);
        ComputeResult (*count_correct_f32)(State&, BufferView, TargetView, Buffer&);
        ComputeResult (*confusion_matrix_f32)(State&, BufferView, TargetView, Buffer&);
        ComputeResult (*negative_log_softmax_sum_f32)(State&, BufferView, TargetView, std::size_t, Buffer&);
        ComputeResult (*normalized_exp_difference_f32)(State&, BufferView, TargetView, std::size_t, Buffer&);
        ComputeResult (*log_softmax_batch_f32)(State&, BufferView, TargetView, std::size_t, Buffer&, float&, std::size_t&);
        ComputeResult (*enqueue_log_softmax_batch_f32)(State&, BufferView, TargetView, Buffer&);
        ComputeResult (*add_scaled_inplace_f32)(State&, Buffer&, const TensorLayout&, BufferView, float);
        ComputeResult (*adamw_inplace_f32)(State&, MutableBufferView, BufferView, MutableBufferView, MutableBufferView, AdamWCoefficients);
        ComputeResult (*prepare_adamw_f32)(State&, std::span<const AdamWBindingView>, std::shared_ptr<const AdamWDevicePlan>&);
        ComputeResult (*adamw_multi_inplace_f32)(State&, const AdamWDevicePlan&, std::span<const BufferView>, AdamWCoefficients);
    };

    GpuContext(DeviceInfo device, StateHandle state, const Operations& operations) noexcept;
    [[nodiscard]] static Result create_metal(DeviceInfo device);
    [[nodiscard]] BufferResult allocate(std::size_t bytes) const;
    [[nodiscard]] std::span<std::byte> map(Buffer* buffer, std::size_t bytes) const noexcept;

    // 输入和输出须属于当前上下文。批量提交时，后端持有命令依赖的资源直至执行完成。
    template<auto Operation, typename... Args>
    [[nodiscard]] ComputeResult run(Args&&... args) const;

    DeviceInfo device_;
    StateHandle state_;
    const Operations& operations_;
};

// 仅为采用分组归约的快照持有设备索引，不把分组信息附加到可循环复用的普通缓冲区。
struct EmbeddingGroups {
    GpuContext::BufferHandle packed;
    std::size_t count;
    std::size_t max_frequency;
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
    return operations_.map(*state_, buffer, bytes);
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
