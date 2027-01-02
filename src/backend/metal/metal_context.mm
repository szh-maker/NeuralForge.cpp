#include <neuralforge/backend/gpu/gpu_context.h>

#import <Availability.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <ratio>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

#include <neuralforge/core/allocation.h>
#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/tensor_layout.h>

#include "adamw_plan.h"
#include "buffer_cache.h"
#include "buffer_pool.h"
#include "command_schedule.h"
#include "embedding_plan.h"
#include "matmul_plan.h"
#ifdef NEURALFORGE_METAL_BENCHMARK
#include "../adamw_formula.h"
#include "adamw_probe.h"
#include "command_probe.h"
#include "embedding_probe.h"
#include "layer_norm_probe.h"
#include "matmul_probe.h"
#endif
#include "matrix_params.h"
#include "matrix_source.h"

namespace neuralforge::detail {

// Metal ulong 与宿主的列索引、token ID、类别编号和正确数共用相同的字宽。
static_assert(sizeof(std::size_t) == sizeof(std::uint64_t));
static_assert(std::endian::native == std::endian::little);

// ARC 管理原生对象的强引用，C++ 头文件只需要不透明的资源类型。
struct GpuContext::State {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    metal::BufferPool<Buffer> buffers;
    std::mutex pipeline_mutex;
    id<MTLLibrary> library;
    id<MTLLibrary> simdgroup_library;
    bool simdgroup_library_attempted = false;
    id<MTLComputePipelineState> adamw_multi_pipeline;
    NSMutableSet<NSString*>* unavailable_simdgroup_pipelines;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipelines;

    // 每四条延迟统计记录切分一次，最多十六条汇总一次。整组完成前不复用临时资源。
    struct Deferred {
        static constexpr std::size_t capacity = 16;
        static constexpr metal::CommandSchedule schedule{metal::SubmissionMode::asynchronous, 4, 4};
        std::array<std::size_t, capacity> sizes{};
        std::size_t count = 0;
        BufferHandle report;
        BatchTotals* totals = nullptr;

        [[nodiscard]] ComputeResult collect() noexcept;
    };

    using CommandBuffer = id<MTLCommandBuffer>;

    struct Commands {
        State& owner;
        metal::CommandSchedule schedule;
        // 作用域提供强引用槽位。提交、等待和异常清理都不再扩容。
        std::span<CommandBuffer> pending;
        std::span<metal::BufferCache<Buffer>> caches{};
        CommandBuffer command = nil;
        Deferred* deferred = nullptr;
        ComputeResult status{};
        std::size_t units = 0;
        std::size_t head = 0;
        std::size_t count = 0;

        [[nodiscard]] ComputeResult advance() noexcept;
        void submit() noexcept;
        void finish(CommandBuffer buffer, bool wait) noexcept;
        void retire_oldest() noexcept;
        void drain() noexcept;
        [[nodiscard]] ComputeResult flush() noexcept;
    };
    // 每个调用线程独立编码，复制的引擎仅在上下文相同时共用当前批次。
    static thread_local Commands* active;
    [[nodiscard]] static ComputeResult with_command_batch(State& state, void* data, void (*work)(void*), BatchTotals* totals);
    [[nodiscard]] static BufferResult allocate(State& state, std::size_t bytes);
    [[nodiscard]] std::expected<BufferHandle, ComputeError> upload(std::span<const std::byte> source);
    [[nodiscard]] static std::span<std::byte> map(State& state, Buffer* buffer, std::size_t bytes) noexcept;
    [[nodiscard]] static ComputeResult gather_columns(
        State& state, BufferView input, std::span<const std::size_t> indices, std::size_t element_bytes, Buffer& output
    );
    [[nodiscard]] static ComputeResult prepare_embedding_groups(State& state, std::span<const std::byte> ids, std::shared_ptr<const EmbeddingGroups>& groups);
    [[nodiscard]] static ComputeResult embedding_f32(
        State& state, BufferView weight, BufferView ids, bool validated, Buffer& output
    );
    [[nodiscard]] static ComputeResult embedding_backward_f32(
        State& state, BufferView ids, BufferView dy, std::size_t vocab_size,
        bool validated, const EmbeddingGroups* groups, Buffer& output
    );
    [[nodiscard]] static ComputeResult matmul_f32(State& state, BufferView left, BufferView right, Buffer& output);
    [[nodiscard]] static ComputeResult batched_matmul_f32(
        State& state, BufferView left, BufferView right, bool weighted, Buffer& output
    );
    [[nodiscard]] static ComputeResult pack_heads_f32(State& state, std::span<const BufferView> inputs, Buffer& output);
    [[nodiscard]] static ComputeResult matmul_bias_f32(
        State& state, BufferView left, BufferView right, BufferView bias, bool positive, Buffer& output
    );
    [[nodiscard]] static ComputeResult add_column_bias_f32(State& state, BufferView input, BufferView bias, Buffer& output);
    [[nodiscard]] static ComputeResult sum_columns_f32(State& state, BufferView input, Buffer& output);
    [[nodiscard]] static ComputeResult where_positive_f32(State& state, BufferView condition, BufferView values, Buffer& output);
    [[nodiscard]] static ComputeResult gelu_f32(State& state, BufferView input, Buffer& output);
    [[nodiscard]] static ComputeResult gelu_backward_f32(State& state, BufferView input, BufferView dy, Buffer& output);
    [[nodiscard]] static ComputeResult scaled_difference_f32(
        State& state, BufferView a, BufferView b, float scale, Buffer& output
    );
    [[nodiscard]] static ComputeResult squared_distance_f32(
        State& state, BufferView a, BufferView b, std::size_t divisor, Buffer& scalar
    );
    [[nodiscard]] static ComputeResult softmax_f32(State& state, BufferView input, Buffer& output);
    [[nodiscard]] static ComputeResult softmax_backward_f32(State& state, BufferView input, BufferView dy, Buffer& output);
    [[nodiscard]] static ComputeResult causal_softmax_f32(State& state, BufferView input, float scale, Buffer& output);
    [[nodiscard]] static ComputeResult causal_softmax_backward_f32(
        State& state, BufferView probabilities, BufferView dy, float scale, Buffer& output
    );
    [[nodiscard]] static ComputeResult layer_norm_f32(
        State& state, BufferView input, BufferView gamma, BufferView beta, float epsilon, Buffer& output, Buffer* cache
    );
    [[nodiscard]] static ComputeResult layer_norm_dx_f32(State& state, BufferView cache, BufferView gamma, BufferView dy, Buffer& dx);
    [[nodiscard]] static ComputeResult layer_norm_params_f32(State& state, BufferView cache, BufferView dy, Buffer& dgamma, Buffer& dbeta);
    [[nodiscard]] static ComputeResult argmax_columns_f32(State& state, BufferView scores, Buffer& output);
    template<bool ConfusionMatrix>
    [[nodiscard]] static ComputeResult classification_f32(State& state, BufferView scores, TargetView target, Buffer& output);
    template<bool Gradient>
    [[nodiscard]] static ComputeResult cross_entropy_f32(
        State& state, BufferView input, TargetView target, std::size_t divisor, Buffer& output
    );
    [[nodiscard]] static ComputeResult log_softmax_batch_f32(
        State& state, BufferView input, TargetView target, std::size_t divisor, Buffer& gradient, float& loss, std::size_t& correct
    );
    [[nodiscard]] static ComputeResult enqueue_log_softmax_batch_f32(State& state, BufferView input, TargetView target, Buffer& gradient);
    [[nodiscard]] ComputeResult encode_log_softmax(
        BufferView input, TargetView target, std::size_t divisor, Buffer& gradient, const Buffer& report, std::uint32_t slot
    );
    [[nodiscard]] static ComputeResult add_scaled_inplace_f32(
        State& state, Buffer& dst, const TensorLayout& layout, BufferView src, float alpha
    );
    [[nodiscard]] static ComputeResult adamw_inplace_f32(
        State& state, MutableBufferView value, BufferView gradient, MutableBufferView first, MutableBufferView second, AdamWCoefficients coefficients
    );
    [[nodiscard]] static ComputeResult prepare_adamw_f32(State& state, std::span<const AdamWBindingView> bindings, std::shared_ptr<const AdamWDevicePlan>& result);
    [[nodiscard]] static ComputeResult adamw_multi_inplace_f32(State& state, const AdamWDevicePlan& plan, std::span<const BufferView> gradients, AdamWCoefficients coefficients);
    [[nodiscard]] ComputeResult flush_adamw_validation();

    [[nodiscard]] id<MTLComputePipelineState> pipeline_for_adamw_multi();
    [[nodiscard]] id<MTLComputePipelineState> pipeline_for(NSString* name, bool simdgroup = false);

    enum class Dispatch { standard, checked, clear_output, checked_clear_output };
    template<Dispatch Mode = Dispatch::standard, typename Params>
    [[nodiscard]] ComputeResult encode(
        id<MTLComputePipelineState> pipeline, const Buffer& first, const Buffer* second, Buffer& output,
        const Params& params, MTLSize groups, MTLSize threads, const Buffer* extra, Buffer* saved = nullptr
    );
    template<typename Params>
    [[nodiscard]] ComputeResult dispatch_matmul(
        const Buffer& left, const Buffer& right, Buffer& output, const Params& params, const Buffer* bias = nullptr
    );
    [[nodiscard]] ComputeResult dispatch_layer_norm_rows(
        NSString* name, NSString* simd_name, const Buffer& first, const Buffer& second,
        Buffer& output, const metal::LayerNormParams& params, const Buffer& extra, Buffer* saved = nullptr
    );
    template<Dispatch Mode = Dispatch::standard, typename Params>
    [[nodiscard]] ComputeResult dispatch(
        NSString* name, const Buffer& first, const Buffer* second, Buffer& output, const Params& params,
        MTLSize grid, NSString* shared_name = nil, NSUInteger reduction_count = 0, const Buffer* extra = nullptr, Buffer* saved = nullptr
    );
};

struct GpuContext::Buffer {
    id<MTLBuffer> resource;

    [[nodiscard]] std::uint64_t gpu_address(const TensorLayout& layout) const noexcept;
};

// 计划只保存设备地址快照和资源，不借用临时视图。命令编码时仍需声明所有间接访问的资源。
struct AdamWDevicePlan {
    struct StateBinding {
        std::uint64_t value, first, second;
        std::uint32_t count, decay;
    };
    struct Block {
        std::uint32_t parameter, start;
    };
    static_assert(sizeof(StateBinding) == 32 && sizeof(Block) == 8);

    struct Gradients {
        GpuContext::BufferHandle table;
        std::vector<id<MTLResource>> reads;
    };
    struct Dispatch {
        const AdamWDevicePlan& plan;
        const Gradients& gradients;
        const GpuContext::AdamWCoefficients& coefficients;
    };

    GpuContext::State* owner;
    id<MTLComputePipelineState> pipeline;
    std::size_t count, groups, width;
    GpuContext::BufferHandle states;
    GpuContext::BufferHandle blocks;
    Gradients bound;
    std::unordered_set<const GpuContext::Buffer*> writable;
    std::vector<id<MTLResource>> read_write;

    template<typename GetGradient>
    [[nodiscard]] GpuContext::ComputeResult prepare_gradients(Gradients& output, GetGradient get) const;
};

thread_local GpuContext::State::Commands* GpuContext::State::active = nullptr;

#ifdef NEURALFORGE_METAL_BENCHMARK
using ProfileClock = std::chrono::steady_clock;

// 与端到端计时使用同一时钟。普通运行和预热都不读取阶段时间戳。
static ProfileClock::time_point profile_start(const metal::MatmulProfile* profile) noexcept {
    return profile ? ProfileClock::now() : ProfileClock::time_point{};
}
#endif

GpuContext::ComputeResult GpuContext::State::Deferred::collect() noexcept {
    if (count == 0) {
        return {};
    }
    std::array<metal::BatchStats, capacity + 1> records{};
    void* data = report->resource.contents;
    if (!data) {
        return std::unexpected(ComputeError::execution_failure);
    }
    std::memcpy(records.data(), data, (count + 1) * sizeof(metal::BatchStats));
    if (records[0].invalid != 0) {
        return std::unexpected(ComputeError::invalid_argument);
    }
    // 保留各批次原有的单精度平均值，在宿主按实际样本数顺序累加。
    for (std::size_t i = 0; i < count; ++i) {
        const auto& entry = records[i + 1];
        if (sizes[i] > std::numeric_limits<std::size_t>::max() - totals->total) {
            return std::unexpected(ComputeError::size_overflow);
        }
        totals->weighted_loss += static_cast<double>(entry.loss) * static_cast<double>(sizes[i]);
        totals->correct += entry.correct;
        totals->total += sizes[i];
    }
    count = 0;
    return {};
}

GpuContext::ComputeResult GpuContext::State::Commands::advance() noexcept {
    switch (schedule.action(units)) {
    case metal::CommandAction::none:
        break;
    case metal::CommandAction::submit:
        @autoreleasepool {
            submit();
        }
        break;
    case metal::CommandAction::flush:
        return flush();
    }
    return status;
}

void GpuContext::State::Commands::submit() noexcept {
    if (!command || !status) {
        return;
    }
    if (count == pending.size()) {
        retire_oldest();
        if (!status) {
            command = nil;
            return;
        }
    }
    pending[(head + count) % pending.size()] = command;
    ++count;
#ifdef NEURALFORGE_METAL_BENCHMARK
    auto* profile = deferred ? nullptr : metal::MatmulProbe::profile();
    const auto start = profile_start(profile);
#endif
    [command commit];
#ifdef NEURALFORGE_METAL_BENCHMARK
    if (profile) {
        profile->commit += ProfileClock::now() - start;
    }
    if (auto* probe = metal::MatmulProbe::active(); probe && !deferred) {
        probe->submitted();
    }
    if (auto* probe = metal::CommandProbe::active(); probe && !deferred) {
        probe->submitted();
    }
#endif
    command = nil;
    units = 0;
}

void GpuContext::State::Commands::finish(CommandBuffer buffer, bool wait) noexcept {
#ifdef NEURALFORGE_METAL_BENCHMARK
    auto* timing = deferred ? nullptr : metal::CommandProbe::active();
    double wait_ms = 0.;
#endif
    if (wait) {
#ifdef NEURALFORGE_METAL_BENCHMARK
        auto* profile = deferred ? nullptr : metal::MatmulProbe::profile();
        const bool measure = profile || (timing && timing->measuring());
        const auto start = measure ? ProfileClock::now() : ProfileClock::time_point{};
#endif
        [buffer waitUntilCompleted];
#ifdef NEURALFORGE_METAL_BENCHMARK
        if (measure) {
            const auto elapsed = ProfileClock::now() - start;
            if (profile) {
                profile->wait += elapsed;
            }
            wait_ms = std::chrono::duration<double, std::milli>(elapsed).count();
        }
#endif
    }
    if (buffer.status != MTLCommandBufferStatusCompleted) {
        if (status) {
            status = std::unexpected(ComputeError::execution_failure);
        }
        return;
    }
#ifdef NEURALFORGE_METAL_BENCHMARK
    auto* matmul = metal::MatmulProbe::active();
    auto* layer_norm = metal::LayerNormProbe::active();
    if (!deferred && (matmul || layer_norm || timing)) {
        double start = 0, end = 0;
        if (@available(macOS 10.15, *)) {
            start = buffer.GPUStartTime;
            end = buffer.GPUEndTime;
        }
        if (matmul) {
            matmul->completed(start, end, wait);
        }
        if (layer_norm) {
            layer_norm->completed(start, end);
        }
        if (timing) {
            timing->completed(start, end, wait, wait_ms);
        }
    }
#endif
}

void GpuContext::State::Commands::retire_oldest() noexcept {
    // 只腾出一个提交槽位。后续命令仍可能使用同一批临时缓冲区和训练报告。
    finish(pending[head], true);
    pending[head] = nil;
    head = (head + 1) % pending.size();
    --count;
}

void GpuContext::State::Commands::drain() noexcept {
    // 先等待同一队列中最新的提交，再逐条核对状态。失败也必须回收其余提交。
    bool latest = true;
    while (count != 0) {
        --count;
        auto& buffer = pending[(head + count) % pending.size()];
        bool wait = latest;
        if (!latest) {
            const auto state = buffer.status;
            wait = state != MTLCommandBufferStatusCompleted && state != MTLCommandBufferStatusError;
        }
        finish(buffer, wait);
        buffer = nil;
        latest = false;
    }
    head = 0;
}

GpuContext::ComputeResult GpuContext::State::Commands::flush() noexcept {
    @autoreleasepool {
        submit();
        drain();
        if (status && deferred) {
            status = deferred->collect();
        }
        if (status) {
            for (auto& cache : caches) {
                cache.completed();
            }
        }
    }
    return status;
}

GpuContext::ComputeResult GpuContext::State::with_command_batch(State& state, void* data, void (*work)(void*), BatchTotals* totals) {
    if (active) {
        return std::unexpected(ComputeError::invalid_argument);
    }
    auto schedule = totals ? Deferred::schedule : metal::CommandSchedule{};
    bool reuse = true;
    bool cold = false;
#ifdef NEURALFORGE_METAL_BENCHMARK
    if (auto* probe = metal::MatmulProbe::active(); probe && !totals) {
        schedule = probe->schedule();
        reuse = probe->reuse_buffers();
        cold = probe->first_sample();
    }
#endif
    if (!schedule.valid()) {
        return std::unexpected(ComputeError::invalid_argument);
    }
    std::array<CommandBuffer, Deferred::schedule.max_in_flight> local{};
    std::vector<CommandBuffer> extended;
    std::span<CommandBuffer> slots = local;
    if (schedule.max_in_flight > local.size()) {
        if (schedule.max_in_flight > extended.max_size()) {
            return std::unexpected(ComputeError::size_overflow);
        }
        try {
            extended.resize(schedule.max_in_flight);
        } catch (const std::bad_alloc&) {
            return std::unexpected(ComputeError::allocation_failure);
        }
        slots = extended;
    }
    Commands batch{state, schedule, slots.first(schedule.max_in_flight)};
    Deferred deferred{};
    if (totals) {
        const std::array<metal::BatchStats, Deferred::capacity + 1> records{};
        auto report = state.upload(std::as_bytes(std::span{records}));
        if (!report) {
            return std::unexpected(report.error());
        }
        deferred.report = std::move(*report);
        deferred.totals = totals;
        batch.deferred = &deferred;
    }
    auto caches = state.buffers.begin(totals ? Deferred::capacity : 1, reuse && !cold);
    batch.caches = caches;
    active = &batch;
    try {
        work(data);
    } catch (...) {
        active = nullptr;
        (void)batch.flush();
        state.buffers.end();
        throw;
    }
    active = nullptr;
    const auto status = batch.flush();
    if (!status || !reuse) {
        caches.clear();
    }
    state.buffers.end(std::move(caches));
    return status;
}

static bool supports_simdgroup_library(id<MTLDevice> device) noexcept {
    if (@available(macOS 11.0, *)) {
        return [device supportsFamily:MTLGPUFamilyApple7];
    }
    return false;
}

#ifdef NEURALFORGE_METAL_BENCHMARK
bool metal::supports_simdgroup_matmul() noexcept {
    @autoreleasepool {
        return supports_simdgroup_library(MTLCreateSystemDefaultDevice());
    }
}
#endif

static id<MTLLibrary> compile_library(id<MTLDevice> device, const char* source) {
    MTLCompileOptions* options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
#else
    options.fastMathEnabled = NO;
#endif
    return [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:nil];
}

id<MTLComputePipelineState> GpuContext::State::pipeline_for_adamw_multi() {
    const std::lock_guard lock(pipeline_mutex);
    if (!adamw_multi_pipeline) {
        auto source = compile_library(device, adamw_multi_source.data());
        id<MTLFunction> function = [source newFunctionWithName:@"adamw_multi_f32"];
        if (function) {
            adamw_multi_pipeline = [device newComputePipelineStateWithFunction:function error:nil];
        }
    }
    return adamw_multi_pipeline;
}

id<MTLComputePipelineState> GpuContext::State::pipeline_for(NSString* name, bool simdgroup) {
    // 引擎副本共享缓存。只在查找和首次创建时持锁，提交命令和等待计算时不持锁。
    const std::lock_guard lock(pipeline_mutex);
    id<MTLComputePipelineState> pipeline = pipelines[name];
    if (pipeline) {
        return pipeline;
    }
    // 各 SIMD-group 管线共用可选库，单个入口创建失败不影响其余管线。
    if (simdgroup && [unavailable_simdgroup_pipelines containsObject:name]) {
        return nil;
    }
    if (simdgroup && !simdgroup_library) {
        if (simdgroup_library_attempted) {
            return nil;
        }
        simdgroup_library_attempted = true;
        if (!supports_simdgroup_library(device)) {
            return nil;
        }
    }
    // 按需编译独立的 SIMD-group 源码。两套库可以按任意顺序初始化。
    auto& selected = simdgroup ? simdgroup_library : library;
    if (!selected) {
        selected = compile_library(device, simdgroup ? simdgroup_source.data() : matrix_source.data());
        if (!selected) {
            return nil;
        }
    }
    if (!pipelines) {
        pipelines = [NSMutableDictionary new];
    }
    id<MTLFunction> function = [selected newFunctionWithName:name];
    if (function) {
        pipeline = [device newComputePipelineStateWithFunction:function error:nil];
    }
    if (pipeline) {
        pipelines[name] = pipeline;
    } else if (simdgroup) {
        if (!unavailable_simdgroup_pipelines) {
            unavailable_simdgroup_pipelines = [NSMutableSet new];
        }
        [unavailable_simdgroup_pipelines addObject:name];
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
        .with_command_batch = State::with_command_batch,
        .gather_columns = State::gather_columns,
        .prepare_embedding_groups = State::prepare_embedding_groups,
        .embedding_f32 = State::embedding_f32,
        .embedding_backward_f32 = State::embedding_backward_f32,
        .matmul_f32 = State::matmul_f32,
        .batched_matmul_f32 = State::batched_matmul_f32,
        .pack_heads_f32 = State::pack_heads_f32,
        .matmul_bias_f32 = State::matmul_bias_f32,
        .add_column_bias_f32 = State::add_column_bias_f32,
        .sum_columns_f32 = State::sum_columns_f32,
        .where_positive_f32 = State::where_positive_f32,
        .gelu_f32 = State::gelu_f32,
        .gelu_backward_f32 = State::gelu_backward_f32,
        .scaled_difference_f32 = State::scaled_difference_f32,
        .squared_distance_f32 = State::squared_distance_f32,
        .softmax_f32 = State::softmax_f32,
        .softmax_backward_f32 = State::softmax_backward_f32,
        .causal_softmax_f32 = State::causal_softmax_f32,
        .causal_softmax_backward_f32 = State::causal_softmax_backward_f32,
        .layer_norm_f32 = State::layer_norm_f32,
        .layer_norm_dx_f32 = State::layer_norm_dx_f32,
        .layer_norm_params_f32 = State::layer_norm_params_f32,
        .argmax_columns_f32 = State::argmax_columns_f32,
        .count_correct_f32 = State::classification_f32<false>,
        .confusion_matrix_f32 = State::classification_f32<true>,
        .negative_log_softmax_sum_f32 = State::cross_entropy_f32<false>,
        .normalized_exp_difference_f32 = State::cross_entropy_f32<true>,
        .log_softmax_batch_f32 = State::log_softmax_batch_f32,
        .enqueue_log_softmax_batch_f32 = State::enqueue_log_softmax_batch_f32,
        .add_scaled_inplace_f32 = State::add_scaled_inplace_f32,
        .adamw_inplace_f32 = State::adamw_inplace_f32,
        .prepare_adamw_f32 = State::prepare_adamw_f32,
        .adamw_multi_inplace_f32 = State::adamw_multi_inplace_f32,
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
    if (bytes == 0) {
        return BufferHandle{};
    }
#ifdef NEURALFORGE_METAL_BENCHMARK
    auto* profile = metal::MatmulProbe::profile();
    const auto start = profile_start(profile);
#endif
    auto* commands = active && &active->owner == &state ? active : nullptr;
    metal::BufferCache<Buffer>* cache = nullptr;
    if (commands && !commands->caches.empty()) {
        const auto index = commands->deferred ? commands->deferred->count % Deferred::capacity : 0;
        cache = &commands->caches[index];
    }
    if (cache) {
        if (auto buffer = cache->acquire(bytes)) {
#ifdef NEURALFORGE_METAL_BENCHMARK
            if (profile) {
                profile->allocate += ProfileClock::now() - start;
                ++profile->reused_buffers;
            }
#endif
            return buffer;
        }
    }
    id<MTLBuffer> resource;
    @autoreleasepool {
        if (bytes > state.device.maxBufferLength) {
            return std::unexpected(AllocationError::size_overflow);
        }
        resource = [state.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!resource) {
            // 内存紧张时先释放缓存引用。张量和已编码的命令仍持有各自需要的资源。
            state.buffers.clear();
            if (commands) {
                for (auto& pool : commands->caches) {
                    pool = {};
                }
            }
            resource = [state.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
    }
    if (!resource) {
        return std::unexpected(AllocationError::allocation_failure);
    }
    try {
        auto buffer = std::make_shared<Buffer>(resource);
        if (cache) {
            // 延迟模式下十六个缓存共保留至多 64 MiB。
            if (commands->deferred) {
                cache->remember(buffer, bytes, 4 * 1024 * 1024, 32);
            } else {
                cache->remember(buffer, bytes);
            }
        }
#ifdef NEURALFORGE_METAL_BENCHMARK
        if (profile) {
            profile->allocate += ProfileClock::now() - start;
            ++profile->new_buffers;
        }
#endif
        return buffer;
    } catch (const std::bad_alloc&) {
        return std::unexpected(AllocationError::allocation_failure);
    }
}

std::expected<GpuContext::BufferHandle, GpuContext::ComputeError> GpuContext::State::upload(std::span<const std::byte> source) {
    auto buffer = allocate(*this, source.size());
    if (!buffer) {
        return std::unexpected(buffer.error() == AllocationError::size_overflow ? ComputeError::size_overflow : ComputeError::allocation_failure);
    }
    // 仅初始化新取得的独立缓冲区，前面的命令不会再访问它，无需触发 map 的等待。
    void* contents = *buffer ? (*buffer)->resource.contents : nullptr;
    if (!contents) {
        return std::unexpected(ComputeError::execution_failure);
    }
    std::memcpy(contents, source.data(), source.size());
    return std::move(*buffer);
}

std::span<std::byte> GpuContext::State::map(State& state, Buffer* buffer, std::size_t bytes) noexcept {
    if (!buffer || bytes == 0 || buffer->resource.length < bytes) {
        return {};
    }
    // 共享存储在宿主访问前必须等待此前的 GPU 读写完成。
    if (active && &active->owner == &state && !active->flush()) {
        return {};
    }
    auto* data = static_cast<std::byte*>(buffer->resource.contents);
    if (!data) {
        return {};
    }
    return {data, bytes};
}

template<GpuContext::State::Dispatch Mode, typename Params>
GpuContext::ComputeResult GpuContext::State::dispatch(
    NSString* name, const Buffer& first, const Buffer* second, Buffer& output, const Params& params,
    MTLSize grid, NSString* shared_name, NSUInteger reduction_count, const Buffer* extra, Buffer* saved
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

        // 归约时 grid 表示独立归约的个数，每个线程组负责一项。宽度为 2 的幂且不超过工作区容量。
        if (reduction_count != 0) {
            const auto width = std::bit_floor(std::min<NSUInteger>({reduction_count, pipeline.maxTotalThreadsPerThreadgroup, 256}));
            return encode<Mode>(pipeline, first, second, output, params, grid, MTLSizeMake(width, 1, 1), extra, saved);
        }
        const auto width = pipeline.threadExecutionWidth;
        const auto height = std::min(grid.height, pipeline.maxTotalThreadsPerThreadgroup / width);
        const auto groups = MTLSizeMake((grid.width + width - 1) / width, (grid.height + height - 1) / height, 1);
        return encode<Mode>(pipeline, first, second, output, params, groups, MTLSizeMake(width, height, 1), extra, saved);
    }
}

// 调用方已选择管线及派发尺寸。普通算子、归约和矩阵乘法共用命令与资源生命周期。
template<GpuContext::State::Dispatch Mode, typename Params>
GpuContext::ComputeResult GpuContext::State::encode(
    id<MTLComputePipelineState> pipeline, const Buffer& first, const Buffer* second, Buffer& output,
    const Params& params, MTLSize groups, MTLSize threads, const Buffer* extra, Buffer* saved
) {
    constexpr bool check_values = Mode == Dispatch::checked || Mode == Dispatch::checked_clear_output;
    // 每次提交独占校验标记，避免同一上下文并发调用时互相覆盖。
    std::uint32_t invalid{};
    BufferHandle error_flag;
    if constexpr (check_values) {
        auto flag = upload(std::as_bytes(std::span{&invalid, 1}));
        if (!flag) {
            return std::unexpected(flag.error());
        }
        error_flag = std::move(*flag);
    }

    std::array<CommandBuffer, 1> slot{};
    Commands immediate{*this, {metal::SubmissionMode::immediate}, slot};
    auto& commands = active && &active->owner == this ? *active : immediate;
    if (!commands.status) {
        return commands.status;
    }
#ifdef NEURALFORGE_METAL_BENCHMARK
    auto* profile = metal::MatmulProbe::profile();
    auto* probe = commands.deferred ? nullptr : metal::CommandProbe::active();
    const bool time_encode = probe && probe->measuring_encode();
    const auto start = profile || time_encode ? ProfileClock::now() : ProfileClock::time_point{};
#endif
    // 普通 commandBuffer 持有已绑定的缓冲区，即使中间张量在提交前析构也安全。
    if (!commands.command) {
        commands.command = [queue commandBuffer];
    }
    if constexpr (Mode == Dispatch::clear_output || Mode == Dispatch::checked_clear_output) {
        // 未被引用的词表行也必须为零，缓存回收的缓冲区可能仍有旧值。
        id<MTLBlitCommandEncoder> clear = [commands.command blitCommandEncoder];
        if (!clear) {
            return std::unexpected(ComputeError::execution_failure);
        }
        [clear fillBuffer:output.resource range:NSMakeRange(0, output.resource.length) value:0];
        [clear endEncoding];
    }
    id<MTLComputeCommandEncoder> encoder = [commands.command computeCommandEncoder];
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
    if constexpr (std::same_as<Params, AdamWDevicePlan::Dispatch>) {
        // 参数、矩及其共享切片统一按读写声明，纯梯度缓冲区只读。每个编码器都要重新声明。
        const auto& writes = params.plan.read_write;
        const auto& reads = params.gradients.reads;
        [encoder useResources:writes.data() count:writes.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        if (!reads.empty()) {
            [encoder useResources:reads.data() count:reads.size() usage:MTLResourceUsageRead];
        }
        static_assert(sizeof(AdamWCoefficients) == 28);
        [encoder setBytes:&params.coefficients length:sizeof(params.coefficients) atIndex:3];
    } else {
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
    }
    if constexpr (check_values) {
        [encoder setBuffer:error_flag->resource offset:0 atIndex:4];
    } else if (extra) {
        [encoder setBuffer:extra->resource offset:0 atIndex:4];
    }
    if (saved) {
        [encoder setBuffer:saved->resource offset:0 atIndex:5];
    }

    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    [encoder endEncoding];
#ifdef NEURALFORGE_METAL_BENCHMARK
    const auto elapsed = profile || time_encode ? ProfileClock::now() - start : ProfileClock::duration{};
    if (probe) {
        probe->dispatched(std::chrono::duration<double, std::milli>(elapsed).count());
    }
    if (profile) {
        profile->encode += elapsed;
    }
#endif
    if constexpr (!check_values) {
        // 训练按延迟统计记录切分，前向、反向和参数更新不单独推进记录计数。
        if (commands.deferred) {
            return {};
        }
        ++commands.units;
        return commands.advance();
    }
    if (auto status = commands.flush(); !status) {
        return status;
    }
    if constexpr (check_values) {
        const void* contents = error_flag->resource.contents;
        if (!contents) {
            return std::unexpected(ComputeError::execution_failure);
        }
        std::memcpy(&invalid, contents, sizeof(invalid));
        if (invalid != 0) {
            return std::unexpected(ComputeError::invalid_argument);
        }
    }
    return {};
}

GpuContext::ComputeResult GpuContext::State::gather_columns(
    State& state, BufferView input, std::span<const std::size_t> indices, std::size_t element_bytes, Buffer& output
) {
    const auto params = metal::gather_params(input.layout, indices.size(), element_bytes);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    @autoreleasepool {
        // 只上传已校验的列索引，源张量始终留在设备上。
        auto order = state.upload(std::as_bytes(indices));
        if (!order) {
            return std::unexpected(order.error());
        }
        const auto grid = MTLSizeMake(indices.size(), input.layout.shape().dimensions()[0], 1);
        return state.dispatch(@"gather_columns", input.buffer, order->get(), output, *params, grid);
    }
}

GpuContext::ComputeResult GpuContext::State::prepare_embedding_groups(State& state, std::span<const std::byte> ids, std::shared_ptr<const EmbeddingGroups>& groups) {
    auto requested = metal::EmbeddingKernel::automatic;
#ifdef NEURALFORGE_METAL_BENCHMARK
    auto* probe = metal::EmbeddingPreparationProbe::active();
    const auto start = probe ? ProfileClock::now() : ProfileClock::time_point{};
    if (probe) {
        requested = probe->requested();
    }
#endif
    ComputeResult status{};
    try {
        const auto plan = metal::make_embedding_plan(ids, requested);
        if (!plan.packed.empty()) {
            auto packed = state.upload(std::as_bytes(std::span{plan.packed}));
            if (packed) {
                groups = std::make_shared<const EmbeddingGroups>(std::move(*packed), plan.packed.front(), plan.max_frequency);
            } else {
                status = std::unexpected(packed.error());
            }
        }
    } catch (const std::length_error&) {
        status = std::unexpected(ComputeError::size_overflow);
    } catch (const std::bad_alloc&) {
        status = std::unexpected(ComputeError::allocation_failure);
    }
#ifdef NEURALFORGE_METAL_BENCHMARK
    if (probe && requested != metal::EmbeddingKernel::atomic) {
        const auto elapsed = std::chrono::duration<double, std::milli>(ProfileClock::now() - start);
        probe->prepared(groups ? groups->count : 0, groups ? groups->max_frequency : 0, elapsed.count());
    }
#endif
    // 分组索引是可选加速项。空间不足时自动回退，同时保留尝试分组的计时。
    if (!status && requested == metal::EmbeddingKernel::automatic &&
        (status.error() == ComputeError::allocation_failure || status.error() == ComputeError::size_overflow)) {
        return {};
    }
    return status;
}

GpuContext::ComputeResult GpuContext::State::embedding_f32(
    State& state, BufferView weight, BufferView ids, bool validated, Buffer& output
) {
    const auto params = metal::embedding_params(weight.layout, ids.layout, weight.layout.shape().dimensions()[0]);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
#ifdef NEURALFORGE_METAL_BENCHMARK
    if (auto* probe = metal::EmbeddingProbe::active()) {
        probe->dispatched();
    }
#endif
    const auto grid = MTLSizeMake(params->width, params->tokens, 1);
    if (validated) {
        return state.dispatch(@"embedding_cached_f32", weight.buffer, &ids.buffer, output, *params, grid);
    }
    return state.dispatch<Dispatch::checked>(@"embedding_f32", weight.buffer, &ids.buffer, output, *params, grid);
}

GpuContext::ComputeResult GpuContext::State::embedding_backward_f32(
    State& state, BufferView ids, BufferView dy, std::size_t vocab_size,
    bool validated, const EmbeddingGroups* groups, Buffer& output
) {
    const auto params = metal::embedding_params(dy.layout, ids.layout, vocab_size);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    if (groups) {
        // 一组线程负责一个 ID 的 32 个相邻特征。尾块线程也参与同步。
        @autoreleasepool {
            auto pipeline = state.pipeline_for(@"embedding_backward_grouped_f32");
            if (pipeline && pipeline.maxTotalThreadsPerThreadgroup >= 32) {
                const auto lanes = std::min<NSUInteger>({8, groups->max_frequency, pipeline.maxTotalThreadsPerThreadgroup / 32});
                const auto tiles = MTLSizeMake((params->width + 31) / 32, groups->count, 1);
#ifdef NEURALFORGE_METAL_BENCHMARK
                if (auto* probe = metal::EmbeddingProbe::active()) {
                    probe->dispatched(metal::EmbeddingKernel::grouped);
                }
#endif
                return state.encode<Dispatch::clear_output>(pipeline, dy.buffer, groups->packed.get(), output,
                                                            *params, tiles, MTLSizeMake(32, lanes, 1), nullptr);
            }
        }
    }
#ifdef NEURALFORGE_METAL_BENCHMARK
    if (auto* probe = metal::EmbeddingProbe::active()) {
        probe->dispatched(metal::EmbeddingKernel::atomic);
    }
#endif
    const auto grid = MTLSizeMake(params->width, params->tokens, 1);
    if (validated) {
        return state.dispatch<Dispatch::clear_output>(@"embedding_backward_cached_f32", dy.buffer, &ids.buffer, output, *params, grid);
    }
    return state.dispatch<Dispatch::checked_clear_output>(@"embedding_backward_f32", dy.buffer, &ids.buffer, output, *params, grid);
}

// bias 与 bias_relu 共用相同入口，激活标记由 MatmulBiasParams 传入。
static NSString* matmul_entry(metal::MatmulKernel kernel, metal::MatmulEpilogue epilogue, bool batched) {
    const auto entry = [batched, epilogue](NSString* plain, NSString* fused, NSString* batch) {
        if (batched) {
            return batch;
        }
        return epilogue == metal::MatmulEpilogue::none ? plain : fused;
    };
    switch (kernel) {
    case metal::MatmulKernel::naive:
        return entry(@"matmul_f32", @"matmul_bias_f32", @"batched_matmul_f32");
    case metal::MatmulKernel::shared:
        return batched ? @"batched_matmul_shared_f32" : @"matmul_shared_f32";
    case metal::MatmulKernel::shared_tiled:
        return @"batched_matmul_shared_tiled_f32";
    case metal::MatmulKernel::shared_simdgroup:
        return @"batched_matmul_shared_simdgroup_f32";
    case metal::MatmulKernel::tiled:
        return entry(@"matmul_tiled_f32", @"matmul_bias_tiled_f32", @"batched_matmul_tiled_f32");
    case metal::MatmulKernel::register_tiled:
        return entry(@"matmul_register_tiled_f32", @"matmul_bias_register_tiled_f32", @"batched_matmul_register_tiled_f32");
    case metal::MatmulKernel::register_tiled_4x4:
        return entry(@"matmul_register_tiled_4x4_f32", @"matmul_bias_register_tiled_4x4_f32", @"batched_matmul_register_tiled_4x4_f32");
    case metal::MatmulKernel::simdgroup:
        return entry(@"matmul_simdgroup_f32", @"matmul_bias_simdgroup_f32", @"batched_matmul_simdgroup_f32");
    }
    std::unreachable();
}

template<typename Params>
GpuContext::ComputeResult GpuContext::State::dispatch_matmul(
    const Buffer& left, const Buffer& right, Buffer& output, const Params& params, const Buffer* bias
) {
    @autoreleasepool {
        // 保留最终候选管线。回退时重新读取该管线的限制，编码时无需再次访问缓存。
        id<MTLComputePipelineState> pipeline = nil;
        constexpr bool batched = std::same_as<Params, metal::BatchedMatmulParams>;
        const auto query = [&](metal::MatmulKernel kernel, metal::MatmulEpilogue operation) -> std::optional<metal::MatmulCapabilities> {
            pipeline = pipeline_for(matmul_entry(kernel, operation, batched), metal::uses_simdgroup(kernel));
            if (!pipeline) {
                return std::nullopt;
            }
            return metal::MatmulCapabilities{pipeline.threadExecutionWidth, pipeline.maxTotalThreadsPerThreadgroup};
        };
        std::optional<metal::MatmulKernel> requested;
#ifdef NEURALFORGE_METAL_BENCHMARK
        auto* probe = metal::MatmulProbe::active();
        if (probe) {
            requested = probe->requested();
        }
        auto* profile = metal::MatmulProbe::profile();
        const auto start = profile_start(profile);
#endif
        std::optional<metal::MatmulPlan> plan;
        if constexpr (batched) {
            plan = metal::select_matmul_plan(params.inputs, query, metal::MatmulEpilogue::none, &left == &right, requested, params.matrices);
        } else if constexpr (std::same_as<Params, metal::MatmulBiasParams>) {
            const auto epilogue = params.positive ? metal::MatmulEpilogue::bias_relu : metal::MatmulEpilogue::bias;
            plan = metal::select_matmul_plan(params.inputs, query, epilogue, &left == &right, requested);
        } else {
            plan = metal::select_matmul_plan(params, query, metal::MatmulEpilogue::none, &left == &right, requested);
        }
        if (!plan) {
            return std::unexpected(ComputeError::initialization_failure);
        }
#ifdef NEURALFORGE_METAL_BENCHMARK
        if (profile) {
            profile->plan += ProfileClock::now() - start;
        }
        if (probe) {
            probe->dispatched(plan->kernel, plan->epilogue);
        }
#endif
        const auto groups = MTLSizeMake(plan->groups_x, plan->groups_y, plan->groups_z);
        const auto threads = MTLSizeMake(plan->threads_x, plan->threads_y, 1);
        const Buffer* second = metal::uses_shared_input(plan->kernel) ? nullptr : &right;
        return encode(pipeline, left, second, output, params, groups, threads, bias);
    }
}

GpuContext::ComputeResult GpuContext::State::matmul_f32(State& state, BufferView left, BufferView right, Buffer& output) {
    const auto params = metal::matmul_params(left.layout, right.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    return state.dispatch_matmul(left.buffer, right.buffer, output, *params);
}

GpuContext::ComputeResult GpuContext::State::batched_matmul_f32(
    State& state, BufferView left, BufferView right, bool weighted, Buffer& output
) {
    const auto params = metal::batched_matmul_params(left.layout, right.layout, weighted);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    return state.dispatch_matmul(left.buffer, right.buffer, output, *params);
}

GpuContext::ComputeResult GpuContext::State::pack_heads_f32(State& state, std::span<const BufferView> inputs, Buffer& output) {
    // EngineBase 已校验连续、同形、非空，且输入与输出的逻辑元素数均不超过索引上限。
    for (const auto& input : inputs) {
        if (input.layout.address_bounds()->last > metal::matrix_index_limit) {
            return std::unexpected(ComputeError::size_overflow);
        }
    }
    const auto& first = inputs.front();
    const auto dims = first.layout.shape().dimensions();
    metal::HeadLayoutParams params{
        static_cast<std::uint32_t>(dims[1]), static_cast<std::uint32_t>(dims[2]), static_cast<std::uint32_t>(dims[3]),
        static_cast<std::uint32_t>(first.layout.shape().numel() / dims[3]), static_cast<std::uint32_t>(first.layout.offset()), 0, 0
    };
    const auto grid = MTLSizeMake(params.width, params.rows, 1);
    if (inputs.size() == 1) {
        return state.dispatch(@"merge_heads_f32", first.buffer, nullptr, output, params, grid);
    }
    const auto& k = inputs[1];
    const auto& v = inputs[2];
    assert(&first.buffer != &k.buffer && &first.buffer != &v.buffer && &k.buffer != &v.buffer);
    params.k_offset = static_cast<std::uint32_t>(k.layout.offset());
    params.v_offset = static_cast<std::uint32_t>(v.layout.offset());
    return state.dispatch(@"pack_qkv_f32", first.buffer, &k.buffer, output, params, grid, nil, 0, &v.buffer);
}

GpuContext::ComputeResult GpuContext::State::matmul_bias_f32(
    State& state, BufferView left, BufferView right, BufferView bias, bool positive, Buffer& output
) {
    const auto params = metal::matmul_bias_params(left.layout, right.layout, bias.layout, positive);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    return state.dispatch_matmul(left.buffer, right.buffer, output, *params, &bias.buffer);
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

GpuContext::ComputeResult GpuContext::State::gelu_f32(State& state, BufferView input, Buffer& output) {
    const auto params = metal::matrix_layout(input.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto dims = input.layout.shape().dimensions();
    return state.dispatch(@"gelu_f32", input.buffer, nullptr, output, *params, MTLSizeMake(dims[1], dims[0], 1));
}

GpuContext::ComputeResult GpuContext::State::gelu_backward_f32(State& state, BufferView input, BufferView dy, Buffer& output) {
    const auto params = metal::matrix_pair(input.layout, dy.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto dims = input.layout.shape().dimensions();
    return state.dispatch(@"gelu_backward_f32", input.buffer, &dy.buffer, output, *params,
                            MTLSizeMake(dims[1], dims[0], 1), @"gelu_backward_shared_f32");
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

GpuContext::ComputeResult GpuContext::State::causal_softmax_f32(State& state, BufferView input, float scale, Buffer& output) {
    const auto params = metal::causal_softmax_params(input.layout, input.layout, scale);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto length = input.layout.shape().dimensions().back();
    const auto rows = input.layout.shape().numel() / length;
    return state.dispatch(@"causal_softmax_f32", input.buffer, nullptr, output, *params, MTLSizeMake(rows, 1, 1), nil, length);
}

GpuContext::ComputeResult GpuContext::State::causal_softmax_backward_f32(
    State& state, BufferView probabilities, BufferView dy, float scale, Buffer& output
) {
    const auto params = metal::causal_softmax_params(probabilities.layout, dy.layout, scale);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto length = probabilities.layout.shape().dimensions().back();
    const auto rows = probabilities.layout.shape().numel() / length;
    return state.dispatch(@"causal_softmax_backward_f32", probabilities.buffer, &dy.buffer, output, *params,
                          MTLSizeMake(rows, 1, 1), @"causal_softmax_backward_shared_f32", length);
}

GpuContext::ComputeResult GpuContext::State::dispatch_layer_norm_rows(
    NSString* name, NSString* simd_name, const Buffer& first, const Buffer& second,
    Buffer& output, const metal::LayerNormParams& params, const Buffer& extra, Buffer* saved
) {
    @autoreleasepool {
        constexpr auto lanes = metal::layer_norm_lanes;
        bool try_simd = metal::prefer_layer_norm_simdgroup(params.cols);
#ifdef NEURALFORGE_METAL_BENCHMARK
        auto* probe = metal::LayerNormProbe::active();
        if (probe && probe->requested()) {
            try_simd = probe->requested() == metal::LayerNormKernel::simdgroup;
        }
#endif
        id<MTLComputePipelineState> pipeline = try_simd ? pipeline_for(simd_name, true) : nil;
        // SIMD 归约的有效范围是一个完整的 SIMD-group，不能跨组归约同一行。
        const bool use_simd = pipeline && pipeline.threadExecutionWidth == lanes && pipeline.maxTotalThreadsPerThreadgroup >= lanes;
#ifdef NEURALFORGE_METAL_BENCHMARK
        if (probe) {
            probe->dispatched(use_simd ? metal::LayerNormKernel::simdgroup : metal::LayerNormKernel::threadgroup);
        }
#endif
        const auto grid = MTLSizeMake(params.rows, 1, 1);
        if (use_simd) {
            return encode(pipeline, first, &second, output, params, grid, MTLSizeMake(lanes, 1, 1), &extra, saved);
        }
        return dispatch(name, first, &second, output, params, grid, nil, params.cols, &extra, saved);
    }
}

GpuContext::ComputeResult GpuContext::State::layer_norm_f32(
    State& state, BufferView input, BufferView gamma, BufferView beta, float epsilon, Buffer& output, Buffer* cache
) {
    const auto params = metal::layer_norm_params(input.layout, gamma.layout, beta.layout, epsilon);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    NSString* name = cache ? @"layer_norm_train_f32" : @"layer_norm_f32";
    NSString* simd_name = cache ? @"layer_norm_train_simdgroup_f32" : @"layer_norm_simdgroup_f32";
    return state.dispatch_layer_norm_rows(name, simd_name, input.buffer, gamma.buffer, output, *params, beta.buffer, cache);
}

GpuContext::ComputeResult GpuContext::State::layer_norm_dx_f32(State& state, BufferView cache, BufferView gamma, BufferView dy, Buffer& dx) {
    const auto params = metal::layer_norm_params(dy.layout, gamma.layout, cache.layout, 0.f);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    return state.dispatch_layer_norm_rows(@"layer_norm_dx_f32", @"layer_norm_dx_simdgroup_f32",
                                          cache.buffer, dy.buffer, dx, *params, gamma.buffer);
}

GpuContext::ComputeResult GpuContext::State::layer_norm_params_f32(State& state, BufferView cache, BufferView dy, Buffer& dgamma, Buffer& dbeta) {
    const auto params = metal::layer_norm_params(dy.layout, cache.layout);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    @autoreleasepool {
        // 与 layer_norm_params_tiled_f32 的共享内存布局一致。短序列和窄行保留按列归约。
        constexpr auto features = metal::layer_norm_tile_cols;
        constexpr auto partitions = metal::layer_norm_tile_rows;
        bool try_tiled = metal::prefer_layer_norm_tiled(params->rows, params->cols);
#ifdef NEURALFORGE_METAL_BENCHMARK
        auto* probe = metal::LayerNormProbe::active();
        if (probe && probe->requested_params()) {
            try_tiled = probe->requested_params() == metal::LayerNormParamsKernel::tiled;
        }
#endif
        id<MTLComputePipelineState> pipeline = try_tiled ? state.pipeline_for(@"layer_norm_params_tiled_f32") : nil;
        const bool tiled = pipeline && pipeline.maxTotalThreadsPerThreadgroup >= features * partitions;
#ifdef NEURALFORGE_METAL_BENCHMARK
        if (probe) {
            probe->dispatched_params(tiled ? metal::LayerNormParamsKernel::tiled : metal::LayerNormParamsKernel::column);
        }
#endif
        if (tiled) {
            const auto groups = MTLSizeMake((params->cols + features - 1) / features, 1, 1);
            return state.encode(pipeline, cache.buffer, &dy.buffer, dgamma, *params,
                                groups, MTLSizeMake(features, partitions, 1), &dbeta);
        }
        return state.dispatch(@"layer_norm_params_f32", cache.buffer, &dy.buffer, dgamma, *params,
                              MTLSizeMake(params->cols, 1, 1), nil, params->rows, &dbeta);
    }
}

GpuContext::ComputeResult GpuContext::State::argmax_columns_f32(State& state, BufferView scores, Buffer& output) {
    const auto layout = metal::matrix_layout(scores.layout);
    if (!layout) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const auto cols = scores.layout.shape().dimensions()[1];
    return state.dispatch<Dispatch::checked>(@"argmax_columns_f32", scores.buffer, nullptr, output, *layout, MTLSizeMake(cols, 1, 1));
}

template<bool ConfusionMatrix>
GpuContext::ComputeResult GpuContext::State::classification_f32(State& state, BufferView scores, TargetView target, Buffer& output) {
    const auto pair = metal::matrix_pair(scores.layout, target.values.layout);
    if (!pair) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const metal::ClassificationParams params{*pair, target.index_bytes, target.signed_index};
    const auto cols = scores.layout.shape().dimensions()[1];
    if constexpr (ConfusionMatrix) {
        // 输出是新分配或已完成且独占的共享缓冲区。直接清零，避免 map 提前提交前向命令。
        void* counts = output.resource.contents;
        if (!counts) {
            return std::unexpected(ComputeError::execution_failure);
        }
        std::memset(counts, 0, output.resource.length);
        return state.dispatch<Dispatch::checked>(@"confusion_matrix_f32", scores.buffer, &target.values.buffer, output, params,
                                    MTLSizeMake(cols, 1, 1), @"confusion_matrix_shared_f32");
    }
    return state.dispatch<Dispatch::checked>(@"count_correct_f32", scores.buffer, &target.values.buffer, output, params,
                                MTLSizeMake(1, 1, 1), @"count_correct_shared_f32", cols);
}

template<bool Gradient>
GpuContext::ComputeResult GpuContext::State::cross_entropy_f32(
    State& state, BufferView input, TargetView target, std::size_t divisor, Buffer& output
) {
    const auto pair = metal::matrix_pair(input.layout, target.values.layout);
    if (!pair) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const metal::CrossEntropyParams params{{*pair, target.index_bytes, target.signed_index}, static_cast<float>(divisor)};
    const auto cols = input.layout.shape().dimensions()[1];
    NSString* name = Gradient ? @"normalized_exp_difference_f32" : @"negative_log_softmax_sum_f32";
    NSString* shared = Gradient ? @"normalized_exp_difference_shared_f32" : @"negative_log_softmax_sum_shared_f32";
    return state.dispatch<Dispatch::checked>(name, input.buffer, &target.values.buffer, output, params,
                                MTLSizeMake(Gradient ? cols : 1, 1, 1), shared, Gradient ? 0 : cols);
}

GpuContext::ComputeResult GpuContext::State::encode_log_softmax(
    BufferView input, TargetView target, std::size_t divisor, Buffer& gradient, const Buffer& report, std::uint32_t slot
) {
    const auto pair = metal::matrix_pair(input.layout, target.values.layout);
    if (!pair) {
        return std::unexpected(ComputeError::size_overflow);
    }
    const metal::BatchParams params{{{*pair, target.index_bytes, target.signed_index}, static_cast<float>(divisor)}, slot};
    const auto cols = input.layout.shape().dimensions()[1];
    return dispatch(@"log_softmax_batch_f32", input.buffer, &target.values.buffer, gradient, params,
                    MTLSizeMake(1, 1, 1), @"log_softmax_batch_shared_f32", cols, &report);
}

GpuContext::ComputeResult GpuContext::State::enqueue_log_softmax_batch_f32(State& state, BufferView input, TargetView target, Buffer& gradient) {
    if (!active || &active->owner != &state || !active->deferred) {
        return std::unexpected(ComputeError::invalid_argument);
    }
    auto& pending = *active->deferred;
    // 下一条记录之前再切分，保留上一批的反向和 SGD。提交后 units 清零，重试不会重复提交。
    if (auto status = pending.count == Deferred::capacity ? active->flush() : active->advance(); !status) {
        return status;
    }
    const auto cols = input.layout.shape().dimensions()[1];
    const auto slot = static_cast<std::uint32_t>(pending.count + 1);
    if (auto status = state.encode_log_softmax(input, target, cols, gradient, *pending.report, slot); !status) {
        return status;
    }
    pending.sizes[pending.count++] = cols;
    ++active->units;
    return {};
}

GpuContext::ComputeResult GpuContext::State::log_softmax_batch_f32(
    State& state, BufferView input, TargetView target, std::size_t divisor, Buffer& gradient, float& loss, std::size_t& correct
) {
    // 校验标记和两个统计值共用一个缓冲区。即便复用旧缓冲区也要清零 invalid。
    metal::BatchStats stats{};
    auto report = state.upload(std::as_bytes(std::span{&stats, 1}));
    if (!report) {
        return std::unexpected(report.error());
    }
    const auto status = state.encode_log_softmax(input, target, divisor, gradient, **report, 0);
    if (!status) {
        return status;
    }
    // map 等待本次归约完成，梯度留在设备上供后续反向传播使用。
    const auto bytes = map(state, report->get(), sizeof(stats));
    if (bytes.empty()) {
        return std::unexpected(ComputeError::execution_failure);
    }
    std::memcpy(&stats, bytes.data(), sizeof(stats));
    if (stats.invalid != 0) {
        return std::unexpected(ComputeError::invalid_argument);
    }
    loss = stats.loss;
    correct = stats.correct;
    return {};
}

GpuContext::ComputeResult GpuContext::State::add_scaled_inplace_f32(
    State& state, Buffer& dst, const TensorLayout& layout, BufferView src, float alpha
) {
    const auto params = metal::inplace_params(layout, src.layout, alpha);
    if (!params) {
        return std::unexpected(ComputeError::size_overflow);
    }
    if (active && &active->owner == &state && active->deferred && active->deferred->count > 0) {
        // 同一队列中前序归约发现错误后，本批及后续批次的参数更新都必须跳过。
        NSString* guarded = &dst == &src.buffer ? @"guarded_add_scaled_inplace_shared_f32" : @"guarded_add_scaled_inplace_f32";
        return state.dispatch(guarded, src.buffer, nullptr, dst, *params, MTLSizeMake(layout.shape().numel(), 1, 1),
                              nil, 0, active->deferred->report.get());
    }
    NSString* name = &dst == &src.buffer ? @"add_scaled_inplace_shared_f32" : @"add_scaled_inplace_f32";
    return state.dispatch(name, src.buffer, nullptr, dst, *params, MTLSizeMake(layout.shape().numel(), 1, 1));
}

std::uint64_t GpuContext::Buffer::gpu_address(const TensorLayout& layout) const noexcept {
    if (@available(macOS 13.0, *)) {
        const auto base = resource.gpuAddress;
        const auto offset = static_cast<std::uint64_t>(layout.offset());
        if (base != 0 && offset <= (std::numeric_limits<std::uint64_t>::max() - base) / sizeof(float)) {
            return base + offset * sizeof(float);
        }
    }
    return 0;
}

template<typename GetGradient>
GpuContext::ComputeResult AdamWDevicePlan::prepare_gradients(Gradients& output, GetGradient get) const {
    std::vector<std::uint64_t> addresses(count);
    std::unordered_set<const GpuContext::Buffer*> seen;
    seen.reserve(count);
    output.reads.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto view = get(i);
        addresses[i] = view.buffer.gpu_address(view.layout);
        if (!addresses[i] || !view.layout.is_contiguous()) {
            return std::unexpected(GpuContext::ComputeError::invalid_argument);
        }
        // 多个参数可读取同一梯度。地址表按参数排列，资源声明按底层分配去重。
        if (!writable.contains(&view.buffer) && seen.insert(&view.buffer).second) {
            output.reads.push_back(view.buffer.resource);
        }
    }
    auto table = owner->upload(std::as_bytes(std::span{addresses}));
    if (!table) {
        return std::unexpected(table.error());
    }
    output.table = std::move(*table);
    return {};
}

GpuContext::ComputeResult GpuContext::State::prepare_adamw_f32(State& state, std::span<const AdamWBindingView> bindings, std::shared_ptr<const AdamWDevicePlan>& result) try {
    result.reset();
    using StateBinding = AdamWDevicePlan::StateBinding;
    using Block = AdamWDevicePlan::Block;
    const auto max_bytes = state.device.maxBufferLength;
    constexpr auto max_index = std::numeric_limits<std::uint32_t>::max();
    if (bindings.size() < 2 || bindings.size() > max_index || bindings.size() > max_bytes / sizeof(StateBinding)) {
        return {};
    }
    // 能力缺失时保留逐项路径。支持融合的设备如果编译失败，必须向调用方报告。
    if (@available(macOS 13.0, *)) {
        if (state.device.argumentBuffersSupport != MTLArgumentBuffersTier2) {
            return {};
        }
    } else {
        return {};
    }
    id<MTLComputePipelineState> pipeline;
    @autoreleasepool {
        pipeline = state.pipeline_for_adamw_multi();
    }
    if (!pipeline) {
        return std::unexpected(ComputeError::initialization_failure);
    }
    const auto limit = std::min(pipeline.maxTotalThreadsPerThreadgroup, state.device.maxThreadsPerThreadgroup.width);
    auto width = std::min<NSUInteger>(256, limit);
#ifdef NEURALFORGE_METAL_BENCHMARK
    auto* probe = metal::AdamWProbe::active();
    if (probe) {
        width = probe->dispatched(metal::AdamWKernel::scalar, width, limit);
    }
#endif
    if (width == 0) {
        return std::unexpected(ComputeError::invalid_argument);
    }
    // 每个线程组只处理一个张量的一段，避免在内核中查找参数边界或填充到最大张量尺寸。
    const auto max_groups = std::min<std::size_t>(max_index / width, max_bytes / sizeof(Block));
    std::size_t groups = 0;
    for (const auto& binding : bindings) {
        const auto count = binding.value.layout.shape().numel();
        if (count == 0 || count > metal::matrix_index_limit || !binding.value.layout.is_contiguous() ||
            !binding.first.layout.is_contiguous() || !binding.second.layout.is_contiguous()) {
            return {};
        }
        const auto tiles = 1 + (count - 1) / width;
        if (tiles > max_groups - groups) {
            return {};
        }
        groups += tiles;
    }
    auto plan = std::make_shared<AdamWDevicePlan>();
    plan->owner = &state;
    plan->pipeline = pipeline;
    plan->count = bindings.size();
    plan->groups = groups;
    plan->width = width;
    plan->writable.reserve(bindings.size() * 3);
    plan->read_write.reserve(bindings.size() * 3);
    const auto address = [&](MutableBufferView view) {
        if (plan->writable.insert(&view.buffer).second) {
            plan->read_write.push_back(view.buffer.resource);
        }
        return view.buffer.gpu_address(view.layout);
    };
    std::vector<StateBinding> states;
    std::vector<Block> blocks;
    states.reserve(bindings.size());
    blocks.reserve(groups);
    for (const auto& binding : bindings) {
        const auto count = static_cast<std::uint32_t>(binding.value.layout.shape().numel());
        const auto index = static_cast<std::uint32_t>(states.size());
        const StateBinding row{address(binding.value), address(binding.first), address(binding.second), count, binding.decay};
        if (!row.value || !row.first || !row.second) {
            return {};
        }
        states.push_back(row);
        for (std::size_t start = 0; start < count; start += width) {
            blocks.push_back({index, static_cast<std::uint32_t>(start)});
        }
    }
    auto state_table = state.upload(std::as_bytes(std::span{states}));
    if (!state_table) {
        return std::unexpected(state_table.error());
    }
    auto block_table = state.upload(std::as_bytes(std::span{blocks}));
    if (!block_table) {
        return std::unexpected(block_table.error());
    }
    plan->states = std::move(*state_table);
    plan->blocks = std::move(*block_table);
    if (bindings.front().gradient) {
        auto status = plan->prepare_gradients(plan->bound, [&](std::size_t i) { return *bindings[i].gradient; });
        if (!status) {
            return status.error() == ComputeError::invalid_argument ? ComputeResult{} : status;
        }
    }
#ifdef NEURALFORGE_METAL_BENCHMARK
    if (probe) {
        probe->prepared_fusion();
    }
#endif
    result = std::move(plan);
    return {};
} catch (const std::bad_alloc&) {
    return std::unexpected(ComputeError::allocation_failure);
} catch (const std::length_error&) {
    return std::unexpected(ComputeError::size_overflow);
}

GpuContext::ComputeResult GpuContext::State::flush_adamw_validation() {
    // 步数由宿主推进。第一项更新前先确认待处理的标签校验，失败时参数、矩和步数都保持原值。
    if (active && &active->owner == this && active->deferred && active->deferred->count > 0) {
        return active->flush();
    }
    return {};
}

GpuContext::ComputeResult GpuContext::State::adamw_multi_inplace_f32(State& state, const AdamWDevicePlan& plan, std::span<const BufferView> gradients, AdamWCoefficients coefficients) try {
    if (plan.owner != &state || (gradients.empty() ? !plan.bound.table : gradients.size() != plan.count)) {
        return std::unexpected(ComputeError::invalid_argument);
    }
    if (auto status = state.flush_adamw_validation(); !status) {
        return status;
    }
#ifdef NEURALFORGE_METAL_BENCHMARK
    if (auto* formula = AdamWFormulaProbe::active()) {
        formula->select_fused();
    }
#endif
    // 同一个命令缓冲区可以连续编码多步。动态梯度每步使用独立快照，由命令持有直到执行结束。
    AdamWDevicePlan::Gradients snapshot;
    if (!gradients.empty()) {
        if (auto status = plan.prepare_gradients(snapshot, [&](std::size_t i) { return gradients[i]; }); !status) {
            return status;
        }
    }
    const auto& inputs = gradients.empty() ? plan.bound : snapshot;
    const AdamWDevicePlan::Dispatch dispatch{plan, inputs, coefficients};
    @autoreleasepool {
        return state.encode(plan.pipeline, *plan.states, inputs.table.get(), *plan.blocks, dispatch,
                            MTLSizeMake(plan.groups, 1, 1), MTLSizeMake(plan.width, 1, 1), nullptr);
    }
} catch (const std::bad_alloc&) {
    return std::unexpected(ComputeError::allocation_failure);
} catch (const std::length_error&) {
    return std::unexpected(ComputeError::size_overflow);
}

GpuContext::ComputeResult GpuContext::State::adamw_inplace_f32(
    State& state, MutableBufferView value, BufferView gradient, MutableBufferView first, MutableBufferView second, AdamWCoefficients coefficients
) {
    const auto count = value.layout.shape().numel();
    if (count > metal::matrix_index_limit) {
        return std::unexpected(ComputeError::size_overflow);
    }
    if (auto status = state.flush_adamw_validation(); !status) {
        return status;
    }

    // 同一分配的不同切片只能绑定一次。逻辑槽 0 为参数，剩余槽按梯度、一阶矩、二阶矩首次出现的顺序分配。
    std::array<const Buffer*, 4> bindings{&value.buffer};
    std::uint32_t used = 1;
    const auto slot = [&](const Buffer& buffer) {
        for (std::uint32_t i = 0; i < used; ++i) {
            if (bindings[i] == &buffer) {
                return i;
            }
        }
        bindings[used] = &buffer;
        return used++;
    };
    // 线程数受内核上限约束，连续切片在底层分配中的偏移仍可超过 32 位。
    struct AdamWParams {
        std::size_t value_offset;
        std::size_t gradient_offset;
        std::size_t first_offset;
        std::size_t second_offset;
        std::uint32_t count;
        std::uint32_t slots[3];
        AdamWCoefficients coefficients;
    };
    static_assert(sizeof(AdamWParams) == 80 && offsetof(AdamWParams, coefficients) == 48);
    AdamWParams params{
        static_cast<std::size_t>(value.layout.offset()), static_cast<std::size_t>(gradient.layout.offset()),
        static_cast<std::size_t>(first.layout.offset()), static_cast<std::size_t>(second.layout.offset()),
        static_cast<std::uint32_t>(count), {slot(gradient.buffer), slot(first.buffer), slot(second.buffer)}, coefficients
    };

    auto requested = metal::AdamWKernel::automatic;
#ifdef NEURALFORGE_METAL_BENCHMARK
    auto* probe = metal::AdamWProbe::active();
    if (probe) {
        requested = probe->requested();
    }
#endif
    const auto plan = metal::adamw_plan(requested, count, used, {
        params.value_offset, params.gradient_offset, params.first_offset, params.second_offset
    });
    static NSString* const names[] = {@"adamw_one_f32", @"adamw_two_f32", @"adamw_three_f32", @"adamw_f32"};
    NSString* name = plan.kernel == metal::AdamWKernel::float4 ? @"adamw_float4_f32" : names[used - 1];
    // dispatch 将逻辑槽 0、1、2、3 分别绑定到 MSL 参数 2、0、1、4。
    const auto& input = used == 1 ? value.buffer : *bindings[1];
#ifdef NEURALFORGE_METAL_BENCHMARK
    if (auto* formula = AdamWFormulaProbe::active()) {
        // 实验入口只接受四块独立存储。共享切片保留原始公式与绑定方式。
        const auto selected = formula->select(params.coefficients, coefficients.sqrt_correction2, used == bindings.size());
        const bool vectorized = plan.kernel == metal::AdamWKernel::float4;
        if (selected == AdamWFormula::precomputed) {
            name = vectorized ? @"adamw_precomputed_float4_f32" : @"adamw_precomputed_f32";
        } else if (selected == AdamWFormula::memory) {
            name = vectorized ? @"adamw_memory_float4_f32" : @"adamw_memory_f32";
        }
    }
    if (probe) {
        @autoreleasepool {
            auto pipeline = state.pipeline_for(name);
            if (!pipeline) {
                return std::unexpected(ComputeError::initialization_failure);
            }
            // 一维线程组同时受设备的 X 维和当前计算管线的线程总数限制。
            const auto limit = std::min(pipeline.maxTotalThreadsPerThreadgroup, state.device.maxThreadsPerThreadgroup.width);
            const auto width = probe->dispatched(plan.kernel, pipeline.threadExecutionWidth, limit);
            if (width == 0) {
                return std::unexpected(ComputeError::invalid_argument);
            }
            const auto groups = MTLSizeMake(1 + (plan.threads - 1) / width, 1, 1);
            return state.encode<Dispatch::standard>(pipeline, input, bindings[2], value.buffer, params,
                                                    groups, MTLSizeMake(width, 1, 1), bindings[3]);
        }
    }
#endif
    return state.dispatch(name, input, bindings[2], value.buffer,
                          params, MTLSizeMake(plan.threads, 1, 1), nil, 0, bindings[3]);
}

} // namespace neuralforge::detail
