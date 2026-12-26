#include <neuralforge/backend/gpu/gpu_context.h>

#import <Availability.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <expected>
#include <memory>
#include <mutex>
#include <span>
#include <utility>

#include <neuralforge/core/allocation.h>
#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/tensor_layout.h>

#include "matrix_params.h"
#include "matrix_source.h"

namespace neuralforge::detail {

// ARC 管理原生对象的强引用，C++ 头文件只需要不透明的资源类型。
struct GpuContext::State {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    std::mutex pipeline_mutex;
    id<MTLLibrary> library;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipelines;

    [[nodiscard]] static BufferResult allocate(State& state, std::size_t bytes);
    [[nodiscard]] static std::span<std::byte> map(Buffer* buffer, std::size_t bytes) noexcept;
    [[nodiscard]] static ComputeResult matmul_f32(State& state, BufferView left, BufferView right, Buffer& output);
    [[nodiscard]] static ComputeResult add_column_bias_f32(State& state, BufferView input, BufferView bias, Buffer& output);
    [[nodiscard]] static ComputeResult sum_columns_f32(State& state, BufferView input, Buffer& output);
    [[nodiscard]] static ComputeResult where_positive_f32(State& state, BufferView condition, BufferView values, Buffer& output);
    [[nodiscard]] static ComputeResult scaled_difference_f32(
        State& state, BufferView a, BufferView b, float scale, Buffer& output
    );
    [[nodiscard]] static ComputeResult squared_distance_f32(
        State& state, BufferView a, BufferView b, std::size_t divisor, Buffer& scalar
    );
    [[nodiscard]] static ComputeResult softmax_f32(State& state, BufferView input, Buffer& output);
    [[nodiscard]] static ComputeResult softmax_backward_f32(State& state, BufferView input, BufferView dy, Buffer& output);
    [[nodiscard]] static ComputeResult add_scaled_inplace_f32(
        State& state, Buffer& dst, const TensorLayout& layout, BufferView src, float alpha
    );

    [[nodiscard]] id<MTLComputePipelineState> pipeline_for(NSString* name);

    template<typename Params>
    [[nodiscard]] ComputeResult dispatch(
        NSString* name, const Buffer& first, const Buffer* second, Buffer& output, const Params& params,
        MTLSize grid, NSString* shared_name = nil, NSUInteger reduction_count = 0
    );
};

struct GpuContext::Buffer {
    id<MTLBuffer> resource;
};

id<MTLComputePipelineState> GpuContext::State::pipeline_for(NSString* name) {
    // 引擎副本共享缓存。只在查找和首次创建时持锁，提交命令和等待计算时不持锁。
    const std::lock_guard lock(pipeline_mutex);
    id<MTLComputePipelineState> pipeline = pipelines[name];
    if (pipeline) {
        return pipeline;
    }
    if (!library) {
        MTLCompileOptions* options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
#else
        options.fastMathEnabled = NO;
#endif
        NSString* source = [NSString stringWithUTF8String:matrix_source];
        library = [device newLibraryWithSource:source options:options error:nil];
        if (!library) {
            return nil;
        }
        pipelines = [NSMutableDictionary new];
    }
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        return nil;
    }
    pipeline = [device newComputePipelineStateWithFunction:function error:nil];
    if (pipeline) {
        pipelines[name] = pipeline;
    }
    return pipeline;
}

MetalAdapter::MetalAdapter() noexcept {
    GpuContext::metal_factory_.store(&GpuContext::create_metal);
}

GpuContext::Result GpuContext::create_metal(DeviceInfo device) {
    // C++ 分配放在池外，避免分配失败时跨过自动释放池抛出异常。
    static constexpr Operations operations{
        .max_kernel_elements = metal::matrix_index_limit,
        .allocate = State::allocate,
        .map = State::map,
        .matmul_f32 = State::matmul_f32,
        .add_column_bias_f32 = State::add_column_bias_f32,
        .sum_columns_f32 = State::sum_columns_f32,
        .where_positive_f32 = State::where_positive_f32,
        .scaled_difference_f32 = State::scaled_difference_f32,
        .squared_distance_f32 = State::squared_distance_f32,
        .softmax_f32 = State::softmax_f32,
        .softmax_backward_f32 = State::softmax_backward_f32,
        .add_scaled_inplace_f32 = State::add_scaled_inplace_f32,
    };
    StateHandle state(new State{}, [](State* p) { delete p; });
    @autoreleasepool {
        state->device = MTLCreateSystemDefaultDevice();
        if (!state->device) {
            return std::unexpected(ContextError::backend_unavailable);
        }
        state->queue = [state->device newCommandQueue];
        if (!state->queue) {
            return std::unexpected(ContextError::initialization_failure);
        }
    }
    return std::shared_ptr<GpuContext>(new GpuContext(device, std::move(state), operations));
}

GpuContext::BufferResult GpuContext::State::allocate(State& state, std::size_t bytes) {
    BufferHandle buffer(nullptr, [](Buffer* value) { delete value; });
    if (bytes == 0) {
        return buffer;
    }
    id<MTLBuffer> resource;
    @autoreleasepool {
        if (bytes > state.device.maxBufferLength) {
            return std::unexpected(AllocationError::size_overflow);
        }
        resource = [state.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    if (!resource) {
        return std::unexpected(AllocationError::allocation_failure);
    }
    buffer.reset(new Buffer{resource});
    return buffer;
}

std::span<std::byte> GpuContext::State::map(Buffer* buffer, std::size_t bytes) noexcept {
    if (!buffer || bytes == 0 || buffer->resource.length < bytes) {
        return {};
    }
    // 所有计算在返回前等待命令完成，后续同步读写可以直接访问共享存储。
    auto* data = static_cast<std::byte*>(buffer->resource.contents);
    if (!data) {
        return {};
    }
    return {data, bytes};
}

template<typename Params>
GpuContext::ComputeResult GpuContext::State::dispatch(
    NSString* name, const Buffer& first, const Buffer* second, Buffer& output, const Params& params,
    MTLSize grid, NSString* shared_name, NSUInteger reduction_count
) {
    @autoreleasepool {
        // 两个视图共享同一分配时，内核只绑定一次输入缓冲区。
        if (second == &first) {
            name = shared_name;
            second = nullptr;
        }
        id<MTLComputePipelineState> pipeline = pipeline_for(name);
        if (!pipeline) {
            return std::unexpected(ComputeError::initialization_failure);
        }

        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            return std::unexpected(ComputeError::execution_failure);
        }
        [encoder setComputePipelineState:pipeline];
        // 原地更新可能从目标缓冲区读取，此时只绑定可读写的目标参数。
        if (&first != &output) {
            [encoder setBuffer:first.resource offset:0 atIndex:0];
        }
        if (second) {
            [encoder setBuffer:second->resource offset:0 atIndex:1];
        }
        [encoder setBuffer:output.resource offset:0 atIndex:2];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];

        // 标量归约只发一个线程组。宽度取 2 的幂，且不能超过内核的工作区容量。
        const auto width = reduction_count == 0 ? pipeline.threadExecutionWidth
            : std::bit_floor(std::min<NSUInteger>({reduction_count, pipeline.maxTotalThreadsPerThreadgroup, 256}));
        // 一维内核只发一行线程，避免多个线程重复写入同一结果。
        const auto height = std::min(grid.height, pipeline.maxTotalThreadsPerThreadgroup / width);
        const auto groups = MTLSizeMake((grid.width + width - 1) / width, (grid.height + height - 1) / height, 1);
        [encoder dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(width, height, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            return std::unexpected(ComputeError::execution_failure);
        }
    }
    return {};
}

GpuContext::ComputeResult GpuContext::State::matmul_f32(State& state, BufferView left, BufferView right, Buffer& output) {
    const auto params = metal::matmul_params(left.layout, right.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto grid = MTLSizeMake(right.layout.shape().dimensions()[1], left.layout.shape().dimensions()[0], 1);
    return state.dispatch(@"matmul_f32", left.buffer, &right.buffer, output, *params, grid, @"matmul_shared_f32");
}

GpuContext::ComputeResult GpuContext::State::add_column_bias_f32(State& state, BufferView input, BufferView bias, Buffer& output) {
    const auto params = metal::matrix_pair(input.layout, bias.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto dims = input.layout.shape().dimensions();
    return state.dispatch(@"add_column_bias_f32", input.buffer, &bias.buffer, output, *params,
                            MTLSizeMake(dims[1], dims[0], 1), @"add_column_bias_shared_f32");
}

GpuContext::ComputeResult GpuContext::State::sum_columns_f32(State& state, BufferView input, Buffer& output) {
    const auto params = metal::matrix_layout(input.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto rows = input.layout.shape().dimensions()[0];
    return state.dispatch(@"sum_columns_f32", input.buffer, nullptr, output, *params, MTLSizeMake(rows, 1, 1));
}

GpuContext::ComputeResult GpuContext::State::where_positive_f32(State& state, BufferView condition, BufferView values, Buffer& output) {
    const auto params = metal::matrix_pair(condition.layout, values.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto dims = condition.layout.shape().dimensions();
    return state.dispatch(@"where_positive_f32", condition.buffer, &values.buffer, output, *params,
                            MTLSizeMake(dims[1], dims[0], 1), @"where_positive_shared_f32");
}

GpuContext::ComputeResult GpuContext::State::scaled_difference_f32(
    State& state, BufferView a, BufferView b, float scale, Buffer& output
) {
    const auto params = metal::matrix_pair(a.layout, b.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto dims = a.layout.shape().dimensions();
    return state.dispatch(@"scaled_difference_f32", a.buffer, &b.buffer, output, metal::ScaledPair{*params, scale},
                            MTLSizeMake(dims[1], dims[0], 1), @"scaled_difference_shared_f32");
}

GpuContext::ComputeResult GpuContext::State::squared_distance_f32(
    State& state, BufferView a, BufferView b, std::size_t divisor, Buffer& scalar
) {
    const auto params = metal::matrix_pair(a.layout, b.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const metal::ScaledPair args{*params, static_cast<float>(divisor)};
    return state.dispatch(@"squared_distance_f32", a.buffer, &b.buffer, scalar, args,
                            MTLSizeMake(1, 1, 1), @"squared_distance_shared_f32", a.layout.shape().numel());
}

GpuContext::ComputeResult GpuContext::State::softmax_f32(State& state, BufferView input, Buffer& output) {
    const auto params = metal::matrix_layout(input.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto cols = input.layout.shape().dimensions()[1];
    return state.dispatch(@"softmax_f32", input.buffer, nullptr, output, *params, MTLSizeMake(cols, 1, 1));
}

GpuContext::ComputeResult GpuContext::State::softmax_backward_f32(State& state, BufferView input, BufferView dy, Buffer& output) {
    const auto params = metal::matrix_pair(input.layout, dy.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto cols = input.layout.shape().dimensions()[1];
    return state.dispatch(@"softmax_backward_f32", input.buffer, &dy.buffer, output, *params,
                            MTLSizeMake(cols, 1, 1), @"softmax_backward_shared_f32");
}

GpuContext::ComputeResult GpuContext::State::add_scaled_inplace_f32(
    State& state, Buffer& dst, const TensorLayout& layout, BufferView src, float alpha
) {
    const auto params = metal::inplace_params(layout, src.layout, alpha);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    NSString* name = &dst == &src.buffer ? @"add_scaled_inplace_shared_f32" : @"add_scaled_inplace_f32";
    return state.dispatch(name, src.buffer, nullptr, dst, *params, MTLSizeMake(layout.shape().numel(), 1, 1));
}

} // namespace neuralforge::detail
