#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <system_error>
#include <type_traits>
#include <utility>

#include <neuralforge/backend/cpu/cpu_allocation.h>
#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/backend/cpu/cpu_executor.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/detail/causal_softmax.h>
#include <neuralforge/engine/detail/classification.h>
#include <neuralforge/engine/detail/cross_entropy.h>
#include <neuralforge/engine/detail/embedding.h>
#include <neuralforge/engine/detail/gelu.h>
#include <neuralforge/engine/detail/inplace.h>
#include <neuralforge/engine/detail/integer.h>
#include <neuralforge/engine/detail/layer_norm.h>
#include <neuralforge/engine/detail/matmul.h>
#include <neuralforge/engine/detail/normalized_exp.h>
#include <neuralforge/engine/detail/transfer.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_base.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/storage.h>
#include <neuralforge/engine/tensor.h>

#ifdef NEURALFORGE_ADAMW_BENCHMARK
#include <backend/adamw_formula.h>
#endif

namespace neuralforge {

// 这里的约束是 CPU 存储和支持复制的元素类型
template<typename T>
concept CpuValue = std::same_as<T, std::remove_cv_t<T>> && (std::is_arithmetic_v<T> || std::same_as<T, f16>);

namespace detail {

// 同型乘积，或在存储类型和累加类型之间传递批量乘积。
template<typename Out, typename L, typename R>
concept CpuBatchedProduct = (std::same_as<Out, R> && (std::same_as<L, R> || std::same_as<L, accumulator_t<R>>)) ||
                            (std::same_as<L, R> && std::same_as<Out, accumulator_t<R>>);

} // namespace detail

class CpuEngine final : public detail::EngineBase<CpuEngine, detail::CpuContext> {
    using Base = detail::EngineBase<CpuEngine, detail::CpuContext>;
    friend Base;

public:
    // 线程数包含调用线程。默认单线程，0 返回 invalid_argument。副本共享工作线程。
    [[nodiscard]] static EngineResult<CpuEngine> create(std::size_t threads = 1);

private:
    explicit CpuEngine(std::shared_ptr<detail::CpuContext> context) noexcept;

    std::shared_ptr<detail::CpuExecutor> executor_;

    // 以下操作由 EngineBase 在完成归属、形状与布局检查后调用。
    template<CpuValue T>
    [[nodiscard]] static EngineResult<Storage<T>> allocate_impl(const std::shared_ptr<context_type>& owner, std::size_t count);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> zero_impl(Tensor<T>& dst);

    template<CpuValue T, typename Generator>
    [[nodiscard]] static EngineResult<void> generate_impl(Tensor<T>& output, Generator& generator);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> read_impl(const Tensor<T>& input, std::span<T> destination);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> write_impl(Tensor<T>& output, std::span<const T> values);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> write_many_impl(std::span<Tensor<T>> outputs, std::span<const std::type_identity_t<T>> values);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> clone_impl(const Tensor<T>& input, Tensor<T>& output);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> gather_columns_impl(const Tensor<T>& input, std::span<const std::size_t> indices, Tensor<T>& output);

    [[nodiscard]] static EngineResult<void> prepare_embedding_ids_impl(const Tensor<std::size_t>& ids, detail::EmbeddingSnapshot& snapshot);

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> embedding_impl(const Tensor<T>& weight, const Tensor<std::size_t>& ids, bool validated, Tensor<T>& output) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> embedding_backward_impl(const Tensor<std::size_t>& ids, const Tensor<T>& dy, const detail::EmbeddingSnapshot* snapshot, Tensor<T>& output) const;

    template<CpuValue T, bool Batched = false, CpuValue L, CpuValue R>
    [[nodiscard]] EngineResult<void> matmul_impl(const Tensor<L>& left, const Tensor<R>& right, Tensor<T>& output) const;

    template<CpuValue T, CpuValue L, CpuValue R>
    [[nodiscard]] EngineResult<void> batched_matmul_impl(const Tensor<L>& left, const Tensor<R>& right, Tensor<T>& output, bool weighted) const
        requires detail::CpuBatchedProduct<T, L, R>;

    template<TrainingValue T, std::size_t N>
    [[nodiscard]] static EngineResult<void> pack_heads_impl(const std::array<const Tensor<T>*, N>& inputs, Tensor<T>& output);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> add_column_bias_impl(const Tensor<T>& input, const Tensor<T>& bias, Tensor<T>& output);

    template<CpuValue T>
    [[nodiscard]] static EngineResult<void> sum_columns_impl(const Tensor<T>& input, Tensor<T>& output);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> argmax_columns_impl(const Tensor<T>& scores, Tensor<std::size_t>& output);

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] static EngineResult<std::size_t> count_correct_impl(const Tensor<T>& scores, const Tensor<Target>& target);

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] static EngineResult<void> confusion_matrix_impl(const Tensor<T>& scores, const Tensor<Target>& target, Tensor<std::size_t>& output);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> where_positive_impl(const Tensor<T>& condition, const Tensor<T>& values, Tensor<T>& output);

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> gelu_impl(const Tensor<T>& input, Tensor<T>& output) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> gelu_backward_impl(const Tensor<T>& input, const Tensor<T>& dy, Tensor<T>& output) const;

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> normalized_exp_columns_impl(const Tensor<T>& input, Tensor<T>& output);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> normalized_exp_columns_backward_impl(const Tensor<T>& input, const Tensor<T>& dy, Tensor<T>& output);

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> causal_softmax_impl(const Tensor<T>& input, accumulator_t<T> scale, Tensor<T>& output) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> causal_softmax_backward_impl(const Tensor<T>& probabilities, const Tensor<T>& dy, accumulator_t<T> scale, Tensor<T>& output) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> layer_norm_impl(
        const Tensor<T>& input, const Tensor<T>& gamma, const Tensor<T>& beta,
        accumulator_t<T> epsilon, Tensor<T>& output, Tensor<accumulator_t<T>>* cache
    ) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> layer_norm_backward_impl(const Tensor<accumulator_t<T>>& cache, const Tensor<T>& gamma, const Tensor<T>& dy, LayerNormGradients<T>& gradients) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> layer_norm_parameter_gradients_impl(const Tensor<accumulator_t<T>>& cache, const Tensor<T>& dy, std::array<Tensor<T>, 2>& gradients) const;

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] static EngineResult<accumulator_t<T>> negative_log_softmax_sum_impl(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor);

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] static EngineResult<void> normalized_exp_difference_impl(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor, Tensor<T>& output);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<accumulator_t<T>> squared_distance_impl(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> scaled_difference_impl(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale, Tensor<T>& output);

    // 非 bool 整数加法越界时返回 arithmetic_overflow，整个目标保持原值。
    template<CpuValue T>
    [[nodiscard]] EngineResult<void> add_inplace_impl(Tensor<T>& dst, const Tensor<T>& src) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> add_scaled_inplace_impl(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> adamw_inplace_impl(Tensor<T>& value, const Tensor<T>& gradient, AdamWMoments<T>& moments, const AdamWUpdate<accumulator_t<T>>& update) const;

    static constexpr std::size_t adamw_block_size = 2048;

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> prepare_adamw_impl(AdamWPlan<T>& plan);

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> adamw_multi_inplace_impl(AdamWPlan<T>& plan, std::span<const Tensor<T>> gradients, const AdamWUpdate<accumulator_t<T>>& update) const;

    // 调用方已验证绑定和元素数。写入目标必须连续，二维读取按逻辑坐标访问。
    template<CpuValue T>
    [[nodiscard]] static std::span<T> contiguous_span(Tensor<T>& output);

    template<CpuValue T>
    [[nodiscard]] static std::span<const T> contiguous_span(const Tensor<T>& input);

    template<CpuValue T>
    static void copy_to_contiguous(const Tensor<T>& input, std::span<T> destination);

    template<CpuValue T>
    [[nodiscard]] static auto matrix_reader(const Tensor<T>& input, std::size_t batch = 0);

    template<TrainingValue T>
    [[nodiscard]] static EngineResult<void> check_exp_capacity(const Tensor<T>& input) noexcept;

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] static EngineResult<void> check_class_targets(const Tensor<T>& scores, const Tensor<Target>& target);

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] static EngineResult<void> check_exp_difference_input(const Tensor<T>& input, const Tensor<Target>& target);

    template<TrainingValue T, typename Transform>
    void transform_matrix(Tensor<T>& output, Transform transform) const;

    template<bool RootProbability = false, TrainingValue T, typename Transform>
    [[nodiscard]] static EngineResult<void> transform_exp_columns(const Tensor<T>& input, Tensor<T>& output, Transform transform);

    template<TrainingValue T, typename Transform>
    void transform_causal_rows(Tensor<T>& output, Transform transform) const;

    template<typename Task>
    void run_blocks(std::size_t elements, std::size_t blocks, const Task& task) const;

    template<CpuValue T, typename Op>
    [[nodiscard]] EngineResult<void> binary_inplace(Tensor<T>& dst, const Tensor<T>& src, Op op) const;
};

inline CpuEngine::CpuEngine(std::shared_ptr<detail::CpuContext> context) noexcept
    : Base(std::move(context)) {}

// 每次创建独立上下文，复制引擎共享该上下文。
inline EngineResult<CpuEngine> CpuEngine::create(std::size_t threads) {
    if (threads == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        CpuEngine engine(std::make_shared<detail::CpuContext>());
        if (threads > 1) {
            engine.executor_ = std::make_shared<detail::CpuExecutor>(threads);
        }
        return engine;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    } catch (const std::system_error&) {
        return std::unexpected(EngineError{EngineErrorCode::initialization_failure});
    }
}

template<CpuValue T>
EngineResult<Storage<T>> CpuEngine::allocate_impl(const std::shared_ptr<context_type>& owner, std::size_t count) {
    return wrap_allocation<T>(detail::CpuAllocation<T>::create_for_overwrite(owner, count));
}

template<CpuValue T>
EngineResult<void> CpuEngine::zero_impl(Tensor<T>& dst) {
    std::ranges::fill(contiguous_span(dst), T{});
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::read_impl(const Tensor<T>& input, std::span<T> destination) {
    copy_to_contiguous(input, destination);
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::write_impl(Tensor<T>& output, std::span<const T> values) {
    std::ranges::copy(std::as_bytes(values), std::as_writable_bytes(contiguous_span(output)).begin());
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::write_many_impl(std::span<Tensor<T>> outputs, std::span<const std::type_identity_t<T>> values) {
    for (auto& output : outputs) {
        const auto target = contiguous_span(output);
        std::ranges::copy(std::as_bytes(values.first(target.size())), std::as_writable_bytes(target).begin());
        values = values.subspan(target.size());
    }
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::clone_impl(const Tensor<T>& input, Tensor<T>& output) {
    return read_impl(input, contiguous_span(output));
}

template<CpuValue T, typename Generator>
EngineResult<void> CpuEngine::generate_impl(Tensor<T>& output, Generator& generator) {
    for (auto& value : contiguous_span(output)) {
        value = static_cast<T>(generator());
    }
    return {};
}

template<CpuValue T>
std::span<T> CpuEngine::contiguous_span(Tensor<T>& output) {
    const auto& handle = storage_of(output).cpu_handle();
    const auto& layout = output.layout();
    return handle->span().subspan(static_cast<std::size_t>(layout.offset()), layout.shape().numel());
}

template<CpuValue T>
std::span<const T> CpuEngine::contiguous_span(const Tensor<T>& input) {
    const auto& handle = storage_of(input).cpu_handle();
    const auto& layout = input.layout();
    return std::as_const(*handle).span().subspan(static_cast<std::size_t>(layout.offset()), layout.shape().numel());
}

template<CpuValue T>
void CpuEngine::copy_to_contiguous(const Tensor<T>& input, std::span<T> destination) {
    const auto& allocation = *storage_of(input).cpu_handle();
    detail::pack_layout<T>(input.layout(), std::as_bytes(allocation.span()), std::as_writable_bytes(destination));
}

template<CpuValue T>
auto CpuEngine::matrix_reader(const Tensor<T>& input, std::size_t batch) {
    const auto& handle = storage_of(input).cpu_handle();
    const auto values = std::as_const(*handle).span();
    auto offset = input.layout().offset();
    const auto strides = input.layout().strides();
    // 四维张量的两个批次轴可独立置换或广播，须先从平铺编号恢复各轴坐标。
    if (batch != 0) {
        const auto dims = input.layout().shape().dimensions();
        if (dims.size() == 4) {
            offset += static_cast<std::ptrdiff_t>(batch % dims[1]) * strides[1];
            batch /= dims[1];
        }
        offset += static_cast<std::ptrdiff_t>(batch) * strides[0];
    }
    // 布局已验证所有可达地址。保留有符号步长，支持反向切片和广播。
    return [values, offset, row_stride = strides[strides.size() - 2], col_stride = strides.back()](std::size_t row, std::size_t col) {
        const auto position = offset + static_cast<std::ptrdiff_t>(row) * row_stride
                                     + static_cast<std::ptrdiff_t>(col) * col_stride;
        return values[static_cast<std::size_t>(position)];
    };
}

template<CpuValue T>
EngineResult<void> CpuEngine::gather_columns_impl(const Tensor<T>& input, std::span<const std::size_t> indices, Tensor<T>& output) {
    const auto dims = input.layout().shape().dimensions();
    const auto input_at = matrix_reader(input);
    auto result = contiguous_span(output);
    std::size_t pos = 0;
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (const auto col : indices) {
            result[pos++] = input_at(row, col);
        }
    }
    return {};
}

inline EngineResult<void> CpuEngine::prepare_embedding_ids_impl(const Tensor<std::size_t>& ids, detail::EmbeddingSnapshot& snapshot) {
    const auto input = contiguous_span(ids);
    const auto output = contiguous_span(snapshot.ids);
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto id = input[i];
        if (id >= snapshot.vocab_size) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        output[i] = id;
    }
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::embedding_impl(const Tensor<T>& weight, const Tensor<std::size_t>& ids, bool validated, Tensor<T>& output) const {
    const auto indices = contiguous_span(ids);
    const auto table = contiguous_span(weight);
    const auto result = contiguous_span(output);
    const auto dims = weight.layout().shape().dimensions();
    if (!validated && std::ranges::any_of(indices, [&](auto id) { return id >= dims[0]; })) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    constexpr std::size_t block_rows = 16;
    run_blocks(result.size(), 1 + (indices.size() - 1) / block_rows, [&](std::size_t block) noexcept {
        const auto first = block * block_rows;
        const auto end = std::min(first + block_rows, indices.size());
        for (auto i = first; i < end; ++i) {
            std::copy_n(table.data() + indices[i] * dims[1], dims[1], result.data() + i * dims[1]);
        }
    });
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::embedding_backward_impl(const Tensor<std::size_t>& ids, const Tensor<T>& dy, const detail::EmbeddingSnapshot* snapshot, Tensor<T>& output) const {
    const auto indices = contiguous_span(ids);
    const auto grad = contiguous_span(dy);
    const auto result = contiguous_span(output);
    const auto dims = output.layout().shape().dimensions();
    const auto rows = dims[0];
    const auto width = dims[1];
    if (rows > std::numeric_limits<std::size_t>::max() / sizeof(std::size_t)) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        // 逆序插入使同一 ID 的梯度按原 token 顺序相加，线程数不改变求和顺序。
        auto first = std::make_unique_for_overwrite<std::size_t[]>(rows);
        auto next = std::make_unique_for_overwrite<std::size_t[]>(indices.size());
        std::fill_n(first.get(), rows, indices.size());
        for (auto i = indices.size(); i-- > 0;) {
            const auto id = indices[i];
            if (!snapshot && id >= rows) {
                return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
            }
            next[i] = std::exchange(first[id], i);
        }
        constexpr std::size_t block_rows = 16;
        run_blocks(result.size(), 1 + (rows - 1) / block_rows, [&](std::size_t block) noexcept {
            const auto begin = block * block_rows;
            const auto end = std::min(begin + block_rows, rows);
            for (auto row = begin; row < end; ++row) {
                detail::embedding_gradient_row(result.subspan(row * width, width), grad, first[row], {next.get(), indices.size()});
            }
        });
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<CpuValue T, CpuValue L, CpuValue R>
EngineResult<void> CpuEngine::batched_matmul_impl(const Tensor<L>& left, const Tensor<R>& right, Tensor<T>& output, bool weighted) const
    requires detail::CpuBatchedProduct<T, L, R> {
    auto status = matmul_impl<T, true>(left, right, output);
    if constexpr (TrainingValue<T>) {
        // 概率和及累加的舍入可能让有限值的凸组合溢出。普通乘积和梯度保留原有语义。
        if (status && weighted) {
            for (auto& value : contiguous_span(output)) {
                if constexpr (std::same_as<T, f16>) {
                    if (value.is_inf()) {
                        value = static_cast<float>(value) < 0 ? -f16::max_finite() : f16::max_finite();
                    }
                } else {
                    constexpr auto limit = std::numeric_limits<T>::max();
                    value = std::clamp(value, -limit, limit);
                }
            }
        }
    }
    return status;
}

template<CpuValue T, bool Batched, CpuValue L, CpuValue R>
EngineResult<void> CpuEngine::matmul_impl(const Tensor<L>& left, const Tensor<R>& right, Tensor<T>& output) const {
    // 广播视图可能只占一个元素。与 Matrix 保持相同的字节数边界，在遍历前拒绝溢出。
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (left.layout().shape().numel() > limit / sizeof(L) || right.layout().shape().numel() > limit / sizeof(R)) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    const auto a = left.layout().shape().dimensions();
    const auto first = Batched ? a.size() - 2 : 0;
    const auto rows = a[first];
    const auto inner = a[first + 1];
    const auto cols = right.layout().shape().dimensions()[first + 1];
    const auto dst = contiguous_span(output);
    const auto matrix_size = Batched ? rows * cols : dst.size();
    const auto batches = Batched ? dst.size() / matrix_size : 1;
    if constexpr (detail::CheckedInteger<T>) {
        for (std::size_t batch = 0; batch < batches; ++batch) {
            const auto out = dst.subspan(batch * matrix_size, matrix_size);
            const auto status = detail::checked_matmul(matrix_reader(left, batch), matrix_reader(right, batch), out, rows, inner, cols);
            if (!status) {
                return status;
            }
        }
    } else {
        constexpr bool tiled = std::floating_point<T> && std::same_as<T, accumulator_t<T>> && std::same_as<T, L> && std::same_as<T, R>;
        const auto compute = [&](std::size_t batch, std::size_t begin, std::size_t end) noexcept {
            const auto lhs = matrix_reader(left, batch);
            const auto rhs = matrix_reader(right, batch);
            const auto out = dst.subspan(batch * matrix_size, matrix_size);
            if constexpr (tiled) {
                if (cols == 1) {
                    detail::tiled_matvec(lhs, rhs, out, inner);
                } else {
                    detail::tiled_matmul_columns(lhs, rhs, out, rows, inner, cols, begin, end);
                }
            } else {
                detail::scalar_matmul(lhs, rhs, out, rows, inner, cols);
            }
        };
        // 每个任务独占一张矩阵或其列块，不拆分点积。按总输出量判断阈值以免乘以 K 溢出。
        constexpr std::size_t threshold = 4 * 1024 * 1024;
        constexpr auto width = detail::matmul_tile_cols<T>;
        const auto blocks = tiled ? std::max<std::size_t>(1, cols / width) : 1;
        if (executor_ && batches * blocks > 1 && dst.size() > (threshold - 1) / inner) {
            const auto task = [&](std::size_t i) noexcept {
                const auto batch = Batched ? i / blocks : 0;
                const auto block = i - batch * blocks;
                const auto end = block + 1 == blocks ? cols : (block + 1) * width;
                compute(batch, block * width, end);
            };
            if (executor_->parallel_for(batches * blocks, task)) {
                return {};
            }
        }
        for (std::size_t batch = 0; batch < batches; ++batch) {
            compute(batch, 0, cols);
        }
    }
    return {};
}

template<TrainingValue T, std::size_t N>
EngineResult<void> CpuEngine::pack_heads_impl(const std::array<const Tensor<T>*, N>& inputs, Tensor<T>& output) {
    const auto dims = inputs.front()->layout().shape().dimensions();
    const auto heads = dims[1], tokens = dims[2], width = dims[3];
    std::array<const T*, N> sources{};
    for (std::size_t i = 0; i < N; ++i) {
        const auto& allocation = *storage_of(*inputs[i]).cpu_handle();
        sources[i] = allocation.span().data() + inputs[i]->layout().offset();
    }
    auto* dst = contiguous_span(output).data();
    for (std::size_t b = 0; b < dims[0]; ++b) {
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t h = 0; h < heads; ++h) {
                const auto offset = ((b * heads + h) * tokens + t) * width;
                for (const auto* src : sources) {
                    dst = std::copy_n(src + offset, width, dst);
                }
            }
        }
    }
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::add_column_bias_impl(const Tensor<T>& input, const Tensor<T>& bias, Tensor<T>& output) {
    const auto dims = input.layout().shape().dimensions();
    const auto input_at = matrix_reader(input);
    const auto bias_at = matrix_reader(bias);
    auto result = contiguous_span(output);
    for (std::size_t row = 0; row < dims[0]; ++row) {
        const T delta = bias_at(row, 0);
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const T value = input_at(row, col);
            if constexpr (detail::CheckedInteger<T>) {
                if (detail::addition_overflows(value, delta)) {
                    return std::unexpected(EngineError{EngineErrorCode::arithmetic_overflow});
                }
            }
            result[row * dims[1] + col] = static_cast<T>(value + delta);
        }
    }

    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::sum_columns_impl(const Tensor<T>& input, Tensor<T>& output) {
    const auto dims = input.layout().shape().dimensions();
    const auto input_at = matrix_reader(input);
    auto result = contiguous_span(output);

    using Acc = accumulator_t<T>;
    for (std::size_t row = 0; row < dims[0]; ++row) {
        Acc sum{};
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const Acc value = static_cast<Acc>(input_at(row, col));
            if constexpr (detail::CheckedInteger<T>) {
                if (detail::addition_overflows(sum, value)) {
                    return std::unexpected(EngineError{EngineErrorCode::arithmetic_overflow});
                }
            }
            sum += value;
        }
        result[row] = static_cast<T>(sum);
    }
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::argmax_columns_impl(const Tensor<T>& scores, Tensor<std::size_t>& output) {
    const auto dims = scores.layout().shape().dimensions();
    const auto at = matrix_reader(scores);
    auto result = contiguous_span(output);
    for (std::size_t col = 0; col < dims[1]; ++col) {
        const auto best = detail::column_argmax(at, dims[0], col);
        if (!best) {
            return std::unexpected(best.error());
        }
        result[col] = *best;
    }
    return {};
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<std::size_t> CpuEngine::count_correct_impl(const Tensor<T>& scores, const Tensor<Target>& target) {
    const auto dims = scores.layout().shape().dimensions();
    const auto target_at = matrix_reader(target);
    if (auto status = detail::check_target_values(target_at, dims); !status) {
        return std::unexpected(status.error());
    }
    std::size_t correct = 0;
    const auto count = [&](std::size_t truth, std::size_t prediction) { correct += truth == prediction; };
    const auto status = detail::visit_class_pairs(matrix_reader(scores), target_at, dims, count);
    if (!status) {
        return std::unexpected(status.error());
    }
    return correct;
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<void> CpuEngine::confusion_matrix_impl(const Tensor<T>& scores, const Tensor<Target>& target, Tensor<std::size_t>& output) {
    const auto dims = scores.layout().shape().dimensions();
    const auto classes = dims[0];
    auto counts = contiguous_span(output);
    std::ranges::fill(counts, std::size_t{});
    const auto count = [&](std::size_t truth, std::size_t prediction) { ++counts[truth * classes + prediction]; };
    return detail::visit_class_pairs(matrix_reader(scores), matrix_reader(target), dims, count);
}

template<TrainingValue T>
EngineResult<void> CpuEngine::where_positive_impl(const Tensor<T>& condition, const Tensor<T>& values, Tensor<T>& output) {
    const auto dims = condition.layout().shape().dimensions();
    const auto condition_at = matrix_reader(condition);
    const auto value_at = matrix_reader(values);
    auto result = contiguous_span(output);
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const T x = condition_at(row, col);
            const auto index = row * dims[1] + col;
            // 显式写入零，避免用乘法屏蔽 NaN 或无穷大。
            if (x > T{}) {
                result[index] = value_at(row, col);
            } else if (std::isnan(static_cast<accumulator_t<T>>(x))) {
                result[index] = x;
            } else {
                result[index] = T{};
            }
        }
    }
    return {};
}

template<TrainingValue T, typename Transform>
void CpuEngine::transform_matrix(Tensor<T>& output, Transform transform) const {
    const auto result = contiguous_span(output);
    const auto cols = output.layout().shape().dimensions()[1];
    // 按输出元素分块，单行宽矩阵也能并行。只在块首从线性下标恢复行列坐标。
    constexpr std::size_t block_size = 1024;
    run_blocks(result.size(), 1 + (result.size() - 1) / block_size, [&](std::size_t block) noexcept {
        const auto begin = block * block_size;
        const auto end = std::min(result.size(), begin + block_size);
        auto row = begin / cols;
        auto col = begin % cols;
        for (auto i = begin; i < end; ++i) {
            result[i] = transform(row, col);
            if (++col == cols) {
                ++row;
                col = 0;
            }
        }
    });
}

template<TrainingValue T>
EngineResult<void> CpuEngine::gelu_impl(const Tensor<T>& input, Tensor<T>& output) const {
    const auto input_at = matrix_reader(input);
    transform_matrix(output, [&](std::size_t row, std::size_t col) {
        return detail::gelu_element<false>(input_at(row, col));
    });
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::gelu_backward_impl(const Tensor<T>& input, const Tensor<T>& dy, Tensor<T>& output) const {
    const auto input_at = matrix_reader(input);
    const auto dy_at = matrix_reader(dy);
    transform_matrix(output, [&](std::size_t row, std::size_t col) {
        return detail::gelu_element<true>(input_at(row, col), dy_at(row, col));
    });
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::check_exp_capacity(const Tensor<T>& input) noexcept {
    using Wide = std::common_type_t<double, accumulator_t<T>>;
    const auto& shape = input.layout().shape();
    const auto rows = shape.dimensions()[0];
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (!shape.empty() && (rows > max / sizeof(Wide) || shape.numel() > max / sizeof(T))) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::normalized_exp_columns_impl(const Tensor<T>& input, Tensor<T>& output) {
    return transform_exp_columns(input, output, [](auto, std::size_t, const auto&) {});
}

template<TrainingValue T>
EngineResult<void> CpuEngine::normalized_exp_columns_backward_impl(const Tensor<T>& input, const Tensor<T>& dy, Tensor<T>& output) {
    const auto dy_at = matrix_reader(dy);
    return transform_exp_columns<true>(input, output, [&](auto roots, std::size_t col, const auto& stats) {
        detail::apply_normalized_exp_gradient(roots, dy_at, col, stats.peak);
    });
}

template<TrainingValue T, typename Transform>
void CpuEngine::transform_causal_rows(Tensor<T>& output, Transform transform) const {
    const auto length = output.layout().shape().dimensions().back();
    const auto result = contiguous_span(output);
    const auto rows = result.size() / length;
    // 同一头中，越靠后的查询可见的键越多。让工作线程动态领取小块，避免按头静态分配。
    constexpr std::size_t block_rows = 8;
    const auto blocks = 1 + (rows - 1) / block_rows;
    const auto task = [&](std::size_t block) noexcept {
        const auto begin = block * block_rows;
        const auto end = std::min(begin + block_rows, rows);
        for (auto i = begin; i < end; ++i) {
            const auto query = i % length;
            const auto row = result.subspan(i * length, length);
            transform(i / length, query, row.first(query + 1));
            std::ranges::fill(row.subspan(query + 1), T{});
        }
    };
    if (executor_ && result.size() >= 16384 && executor_->parallel_for(blocks, task)) {
        return;
    }
    for (std::size_t block = 0; block < blocks; ++block) {
        task(block);
    }
}

template<TrainingValue T>
EngineResult<void> CpuEngine::causal_softmax_impl(const Tensor<T>& input, accumulator_t<T> scale, Tensor<T>& output) const {
    transform_causal_rows(output, [&](std::size_t batch, std::size_t query, std::span<T> visible) {
        detail::causal_softmax_row(matrix_reader(input, batch), query, scale, visible);
    });
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::causal_softmax_backward_impl(const Tensor<T>& probabilities, const Tensor<T>& dy, accumulator_t<T> scale, Tensor<T>& output) const {
    transform_causal_rows(output, [&](std::size_t batch, std::size_t query, std::span<T> visible) {
        detail::causal_softmax_gradient(matrix_reader(probabilities, batch), matrix_reader(dy, batch), query, scale, visible);
    });
    return {};
}

template<typename Task>
void CpuEngine::run_blocks(std::size_t elements, std::size_t blocks, const Task& task) const {
    if (executor_ && elements >= 16384 && executor_->parallel_for(blocks, task)) {
        return;
    }
    for (std::size_t i = 0; i < blocks; ++i) {
        task(i);
    }
}

template<TrainingValue T>
EngineResult<void> CpuEngine::layer_norm_impl(
    const Tensor<T>& input, const Tensor<T>& gamma, const Tensor<T>& beta,
    accumulator_t<T> epsilon, Tensor<T>& output, Tensor<accumulator_t<T>>* cache
) const {
    const auto x = contiguous_span(input);
    const auto scale = contiguous_span(gamma);
    const auto shift = contiguous_span(beta);
    const auto y = contiguous_span(output);
    const auto saved = cache ? contiguous_span(*cache) : std::span<accumulator_t<T>>{};
    const auto width = scale.size();
    const auto rows = x.size() / width;
    constexpr std::size_t block_rows = 8;
    run_blocks(x.size(), 1 + (rows - 1) / block_rows, [&](std::size_t block) noexcept {
        const auto first = block * block_rows;
        const auto end = std::min(rows, first + block_rows);
        for (auto row = first; row < end; ++row) {
            const auto stats = cache ? saved.subspan(row * (width + 1), width + 1) : saved;
            detail::layer_norm_row<T>(x.subspan(row * width, width), scale, shift, epsilon, y.subspan(row * width, width), stats);
        }
    });
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::layer_norm_backward_impl(const Tensor<accumulator_t<T>>& cache, const Tensor<T>& gamma, const Tensor<T>& dy, LayerNormGradients<T>& gradients) const {
    const auto saved = contiguous_span(cache);
    const auto scale = contiguous_span(gamma);
    const auto upstream = contiguous_span(dy);
    const auto dx = contiguous_span(gradients.dx);
    const auto dg = contiguous_span(gradients.dparams[0]);
    const auto db = contiguous_span(gradients.dparams[1]);
    const auto width = scale.size();
    const auto rows = dx.size() / width;
    constexpr std::size_t block_rows = 8;
    const auto row_blocks = 1 + (rows - 1) / block_rows;
    const auto col_blocks = 1 + (width - 1) / detail::layer_norm_block;
    // 行块写入 dX，列块写入 dgamma 和 dbeta，两者只读同一份缓存，可一起派发。
    run_blocks(dx.size(), row_blocks + col_blocks, [&](std::size_t block) noexcept {
        if (block < col_blocks) {
            detail::layer_norm_parameter_gradients<T>(saved, upstream, dg, db, block * detail::layer_norm_block);
            return;
        }
        const auto first = (block - col_blocks) * block_rows;
        const auto end = std::min(rows, first + block_rows);
        for (auto row = first; row < end; ++row) {
            detail::layer_norm_input_gradient<T>(saved.subspan(row * (width + 1), width + 1), scale,
                                                 upstream.subspan(row * width, width), dx.subspan(row * width, width));
        }
    });
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::layer_norm_parameter_gradients_impl(const Tensor<accumulator_t<T>>& cache, const Tensor<T>& dy, std::array<Tensor<T>, 2>& gradients) const {
    const auto saved = contiguous_span(cache);
    const auto upstream = contiguous_span(dy);
    const auto dg = contiguous_span(gradients[0]);
    const auto db = contiguous_span(gradients[1]);
    const auto blocks = 1 + (dg.size() - 1) / detail::layer_norm_block;
    run_blocks(upstream.size(), blocks, [&](std::size_t block) noexcept {
        detail::layer_norm_parameter_gradients<T>(saved, upstream, dg, db, block * detail::layer_norm_block);
    });
    return {};
}

template<bool RootProbability, TrainingValue T, typename Transform>
EngineResult<void> CpuEngine::transform_exp_columns(const Tensor<T>& input, Tensor<T>& output, Transform transform) {
    const auto dims = input.layout().shape().dimensions();
    const auto rows = dims[0];
    const auto cols = dims[1];
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;

    // 复用一列工作区，所有计算完成后才转回张量的存储类型。
    std::unique_ptr<Wide[]> buffer;
    try {
        buffer = std::make_unique_for_overwrite<Wide[]>(rows);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }

    const auto x_at = matrix_reader(input);
    const std::span<Wide> workspace{buffer.get(), rows};
    auto result = contiguous_span(output);
    for (std::size_t col = 0; col < cols; ++col) {
        const auto stats = detail::shifted_exp_column<Wide, RootProbability>(x_at, col, rows, workspace);
        transform(workspace, col, stats);
        for (std::size_t row = 0; row < rows; ++row) {
            result[row * cols + col] = static_cast<T>(static_cast<Acc>(workspace[row]));
        }
    }
    return {};
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<accumulator_t<T>> CpuEngine::negative_log_softmax_sum_impl(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) {
    const auto dims = input.layout().shape().dimensions();
    const auto y_at = matrix_reader(target);
    if (auto status = detail::check_target_values(y_at, dims); !status) {
        return std::unexpected(status.error());
    }
    return detail::negative_log_softmax_sum(matrix_reader(input), y_at, dims, divisor);
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<void> CpuEngine::check_class_targets(const Tensor<T>& scores, const Tensor<Target>& target) {
    return detail::check_target_values(matrix_reader(target), scores.layout().shape().dimensions());
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<void> CpuEngine::check_exp_difference_input(const Tensor<T>& input, const Tensor<Target>& target) {
    // 广播标签可能极大。先检查输出和单列工作区的容量，再逐个校验标签。
    if (auto status = check_exp_capacity(input); !status) {
        return status;
    }
    return check_class_targets(input, target);
}

template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<void> CpuEngine::normalized_exp_difference_impl(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor, Tensor<T>& output) {
    const auto y_at = matrix_reader(target);
    return transform_exp_columns(input, output, [&](auto p, std::size_t col, const auto& stats) {
        detail::apply_target_difference(p, stats, [&](std::size_t row) { return y_at(row, col); }, divisor);
    });
}

template<TrainingValue T>
EngineResult<accumulator_t<T>> CpuEngine::squared_distance_impl(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor) {
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;
    const auto& shape = a.layout().shape();
    const auto dims = shape.dimensions();
    const auto a_at = matrix_reader(a);
    const auto b_at = matrix_reader(b);
    const Wide n = static_cast<Wide>(divisor);
    // 普通项的平方和最多占用一半数值范围。极大项先除再乘，单独累加。
    const Wide limit = std::sqrt((std::numeric_limits<Wide>::max() / 2) / static_cast<Wide>(shape.numel()));
    Wide sum{};
    Wide scaled_sum{};
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (std::size_t col = 0; col < dims[1]; ++col) {
            // f16 先解码为 float，减法、平方和累加至少使用 double。
            const Wide x = static_cast<Acc>(a_at(row, col));
            const Wide y = static_cast<Acc>(b_at(row, col));
            const Wide diff = x - y;
            if constexpr (std::same_as<Acc, Wide>) {
                if (std::abs(diff) > limit) {
                    scaled_sum += (diff / n) * diff;
                    continue;
                }
            }
            sum += diff * diff;
        }
    }
    return static_cast<Acc>(sum / n + scaled_sum);
}

template<TrainingValue T>
EngineResult<void> CpuEngine::scaled_difference_impl(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale, Tensor<T>& output) {
    using Acc = accumulator_t<T>;
    const auto dims = a.layout().shape().dimensions();
    const auto a_at = matrix_reader(a);
    const auto b_at = matrix_reader(b);
    auto result = contiguous_span(output);
    for (std::size_t row = 0; row < dims[0]; ++row) {
        for (std::size_t col = 0; col < dims[1]; ++col) {
            const Acc x = static_cast<Acc>(a_at(row, col));
            const Acc y = static_cast<Acc>(b_at(row, col));
            const Acc diff = x - y;
            // 异号有限值的差可能溢出，但按批大小缩放后的梯度仍可表示。
            const Acc scaled = std::isinf(diff) && std::isfinite(x) && std::isfinite(y)
                ? scale * x - scale * y
                : scale * diff;
            result[row * dims[1] + col] = static_cast<T>(scaled);
        }
    }
    return {};
}

template<CpuValue T>
EngineResult<void> CpuEngine::add_inplace_impl(Tensor<T>& dst, const Tensor<T>& src) const {
    return binary_inplace(dst, src, detail::add_to_span<T>);
}

template<TrainingValue T>
EngineResult<void> CpuEngine::add_scaled_inplace_impl(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const {
    return binary_inplace(dst, src, [alpha](std::span<T> out, std::span<const T> in) -> EngineResult<void> {
        detail::add_scaled_to_span(out, in, alpha);
        return {};
    });
}

template<TrainingValue T>
EngineResult<void> CpuEngine::adamw_inplace_impl(Tensor<T>& value, const Tensor<T>& gradient, AdamWMoments<T>& moments, const AdamWUpdate<accumulator_t<T>>& update) const {
    const auto weights = contiguous_span(value);
    const auto grads = contiguous_span(gradient);
    const auto first = contiguous_span(moments.first);
    const auto second = contiguous_span(moments.second);
    const auto run = [&](auto kernel) {
        run_blocks(weights.size(), 1 + (weights.size() - 1) / adamw_block_size, [&](std::size_t block) noexcept {
            const auto start = block * adamw_block_size;
            const auto count = std::min(adamw_block_size, weights.size() - start);
            kernel(weights.subspan(start, count), grads.subspan(start, count), first.subspan(start, count), second.subspan(start, count));
        });
    };
#ifdef NEURALFORGE_ADAMW_BENCHMARK
    if constexpr (std::same_as<T, float>) {
        if (auto* probe = detail::AdamWFormulaProbe::active()) {
            auto coefficients = update;
            const auto formula = probe->select(coefficients, std::sqrt(update.correction2));
            if (formula == detail::AdamWFormula::precomputed) {
                run([&](auto... spans) { detail::adamw_update_span<true>(spans..., coefficients); });
                return {};
            }
            if (formula == detail::AdamWFormula::memory) {
                run(detail::adamw_memory_span);
                return {};
            }
        }
    }
#endif
    run([&](auto... spans) { detail::adamw_update_span(spans..., update); });
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::prepare_adamw_impl(AdamWPlan<T>& plan) {
    std::size_t total = 0;
    for (const auto& binding : plan.bindings_) {
        const auto size = binding.value.layout().shape().numel();
        if (size > std::numeric_limits<std::size_t>::max() - total) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        total += size;
    }
    const auto blocks = 1 + (total - 1) / adamw_block_size;
    if (blocks > plan.host_blocks_.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        plan.host_blocks_.reserve(blocks);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
    // 依次定位各块起点。小张量可以共用一个块，大张量可以跨多个块。
    std::size_t parameter = 0, begin = 0;
    auto end = plan.bindings_.front().value.layout().shape().numel();
    for (std::size_t block = 0; block < blocks; ++block) {
        const auto start = block * adamw_block_size;
        while (start >= end) {
            begin = end;
            ++parameter;
            end += plan.bindings_[parameter].value.layout().shape().numel();
        }
        plan.host_blocks_.push_back({parameter, start - begin});
    }
    plan.host_elements_ = total;
    return {};
}

template<TrainingValue T>
EngineResult<void> CpuEngine::adamw_multi_inplace_impl(AdamWPlan<T>& plan, std::span<const Tensor<T>> gradients, const AdamWUpdate<accumulator_t<T>>& update) const {
#ifdef NEURALFORGE_ADAMW_BENCHMARK
    if (auto* probe = detail::AdamWFormulaProbe::active()) {
        probe->select_fused();
    }
#endif
    // 按整组规模决定是否并行。每个任务独占一个逻辑区间，只在张量边界处切换存储。
    run_blocks(plan.host_elements_, plan.host_blocks_.size(), [&](std::size_t block) noexcept {
        auto [index, offset] = plan.host_blocks_[block];
        auto remaining = std::min(adamw_block_size, plan.host_elements_ - block * adamw_block_size);
        while (remaining > 0) {
            auto& binding = plan.bindings_[index];
            auto& moments = plan.moments_[index];
            const auto& gradient = gradients.empty() ? *binding.gradient : gradients[index];
            const auto weights = contiguous_span(binding.value);
            const auto count = std::min(remaining, weights.size() - offset);
            auto factors = update;
            if (!binding.decay) {
                factors.decay_factor = 1;
            }
            detail::adamw_update_span(weights.subspan(offset, count), contiguous_span(gradient).subspan(offset, count),
                                      contiguous_span(moments.first).subspan(offset, count),
                                      contiguous_span(moments.second).subspan(offset, count), factors);
            remaining -= count;
            ++index;
            offset = 0;
        }
    });
    return {};
}

template<CpuValue T, typename Op>
EngineResult<void> CpuEngine::binary_inplace(Tensor<T>& dst, const Tensor<T>& src, Op op) const {
    const auto out = contiguous_span(dst);
    const bool shared = storage_of(src).cpu_handle() == storage_of(dst).cpu_handle();
    // 整数加法需要先验证整个目标区间，只有浮点运算可以直接按行更新。
    if constexpr (TrainingValue<T>) {
        if (!shared && src.layout().is_broadcast_row()) {
            const auto width = src.layout().shape().dimensions()[1];
            const auto offset = static_cast<std::size_t>(src.layout().offset());
            const auto row = std::as_const(*storage_of(src).cpu_handle()).span().subspan(offset, width);
            for (std::size_t i = 0; i < out.size(); i += width) {
                if (auto status = op(out.subspan(i, width), row); !status) {
                    return status;
                }
            }
            return {};
        }
    }
    return with_contiguous_source(dst, src, shared, [&](const Tensor<T>& input) {
        const auto& handle = storage_of(input).cpu_handle();
        const auto offset = static_cast<std::size_t>(input.layout().offset());
        return op(out, std::as_const(*handle).span().subspan(offset, out.size()));
    });
}

} // namespace neuralforge
