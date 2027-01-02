#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/allocation.h>
#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/detail/adamw.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/storage.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge::detail {

// 只在请求某种元素类型的操作时检查派生类，避免在 CRTP 基类实例化时访问未完成的类型。
template<typename Derived, DeviceContext Context>
class EngineBase {
    template<typename T>
    static constexpr bool supports_storage = requires(
        const Derived& engine, const std::shared_ptr<Context>& owner, const Storage<T>& storage,
        const Tensor<T>& input, Tensor<T>& output, std::span<T> dst, std::span<const T> src
    ) {
        { storage.belongs_to(std::as_const(*owner)) } noexcept -> std::same_as<bool>;
        { engine.template allocate_impl<T>(owner, std::size_t{}) } -> std::same_as<EngineResult<Storage<T>>>;
        { engine.zero_impl(output) } -> std::same_as<EngineResult<void>>;
        { engine.read_impl(input, dst) } -> std::same_as<EngineResult<void>>;
        { engine.write_impl(output, src) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_write_many = supports_storage<T> && requires(const Derived& engine, std::span<Tensor<T>> outputs, std::span<const T> values) {
        { engine.write_many_impl(outputs, values) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_clone = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.clone_impl(input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T, typename Generator>
    static constexpr bool supports_generate = supports_storage<T> && requires(const Derived& engine, Tensor<T>& output, Generator& generator) {
        { generator() } -> std::convertible_to<T>;
        { engine.generate_impl(output, generator) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_gather_columns = supports_storage<T> && requires(
        const Derived& engine, const Tensor<T>& input, std::span<const std::size_t> indices, Tensor<T>& output
    ) {
        { engine.gather_columns_impl(input, indices, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_embedding = supports_storage<T> && supports_storage<std::size_t> && requires(
        const Derived& engine, const Tensor<T>& weight, const Tensor<std::size_t>& ids, Tensor<T>& output
    ) {
        { engine.embedding_impl(weight, ids, false, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_prepare_embedding = supports_embedding<T> && requires(
        const Derived& engine, const Tensor<std::size_t>& ids, EmbeddingSnapshot& snapshot
    ) {
        { engine.prepare_embedding_ids_impl(ids, snapshot) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_embedding_backward = supports_storage<T> && supports_storage<std::size_t> && requires(
        const Derived& engine, const Tensor<std::size_t>& ids, const Tensor<T>& dy, Tensor<T>& output
    ) {
        { engine.embedding_backward_impl(ids, dy, nullptr, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_matmul = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.matmul_impl(input, input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename Out, typename L = Out, typename R = Out>
    static constexpr bool supports_batched_matmul = supports_storage<Out> && supports_storage<L> && supports_storage<R> &&
        requires(const Derived& engine, const Tensor<L>& left, const Tensor<R>& right, Tensor<Out>& output) {
            { engine.batched_matmul_impl(left, right, output, false) } -> std::same_as<EngineResult<void>>;
        };

    template<TrainingValue T, std::size_t N>
    static constexpr bool supports_pack_heads = supports_storage<T> && requires(
        const Derived& engine, const std::array<const Tensor<T>*, N>& inputs, Tensor<T>& output
    ) {
        { engine.pack_heads_impl(inputs, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_add_column_bias = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.add_column_bias_impl(input, input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_sum_columns = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.sum_columns_impl(input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_argmax_columns = supports_storage<T> && supports_storage<std::size_t> && requires(
        const Derived& engine, const Tensor<T>& scores, Tensor<std::size_t>& output
    ) {
        { engine.argmax_columns_impl(scores, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T, TrainingTarget<T> Target>
    static constexpr bool supports_count_correct = supports_storage<T> && supports_storage<Target> && requires(
        const Derived& engine, const Tensor<T>& scores, const Tensor<Target>& target
    ) {
        { engine.count_correct_impl(scores, target) } -> std::same_as<EngineResult<std::size_t>>;
    };

    template<TrainingValue T, TrainingTarget<T> Target>
    static constexpr bool supports_confusion_matrix = supports_storage<T> && supports_storage<Target> && supports_storage<std::size_t> && requires(
        const Derived& engine, const Tensor<T>& scores, const Tensor<Target>& target, Tensor<std::size_t>& output
    ) {
        { engine.confusion_matrix_impl(scores, target, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_where_positive = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.where_positive_impl(input, input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_matmul_bias = supports_matmul<T> && supports_add_column_bias<T> && supports_where_positive<T>
        && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
            { engine.matmul_bias_impl(input, input, input, false, output) } -> std::same_as<EngineResult<void>>;
        };

    template<TrainingValue T>
    static constexpr bool supports_gelu = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.gelu_impl(input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_gelu_backward = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.gelu_backward_impl(input, input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_normalized_exp_columns = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.normalized_exp_columns_impl(input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_normalized_exp_columns_backward = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, Tensor<T>& output) {
        { engine.normalized_exp_columns_backward_impl(input, input, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_causal_softmax = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, accumulator_t<T> scale, Tensor<T>& output) {
        { engine.causal_softmax_impl(input, scale, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_causal_softmax_backward = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& p, accumulator_t<T> scale, Tensor<T>& output) {
        { engine.causal_softmax_backward_impl(p, p, scale, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_layer_norm = supports_storage<T> && supports_storage<accumulator_t<T>> && requires(
        const Derived& engine, const Tensor<T>& x, accumulator_t<T> epsilon, Tensor<T>& y, Tensor<accumulator_t<T>>* cache
    ) {
        { engine.layer_norm_impl(x, x, x, epsilon, y, cache) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_layer_norm_backward = supports_storage<T> && supports_storage<accumulator_t<T>> && requires(
        const Derived& engine, const Tensor<accumulator_t<T>>& cache, const Tensor<T>& x, LayerNormGradients<T>& gradients
    ) {
        { engine.layer_norm_backward_impl(cache, x, x, gradients) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_layer_norm_parameter_gradients = supports_storage<T> && supports_storage<accumulator_t<T>> && requires(
        const Derived& engine, const Tensor<accumulator_t<T>>& cache, const Tensor<T>& dy, std::array<Tensor<T>, 2>& gradients
    ) {
        { engine.layer_norm_parameter_gradients_impl(cache, dy, gradients) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T, TrainingTarget<T> Target>
    static constexpr bool supports_negative_log_softmax_sum = supports_storage<T> && supports_storage<Target> && requires(
        const Derived& engine, const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor
    ) {
        { engine.negative_log_softmax_sum_impl(input, target, divisor) } -> std::same_as<EngineResult<accumulator_t<T>>>;
    };

    template<TrainingValue T, TrainingTarget<T> Target>
    static constexpr bool supports_normalized_exp_difference = supports_storage<T> && supports_storage<Target> && requires(
        const Derived& engine, const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor, Tensor<T>& output
    ) {
        { engine.normalized_exp_difference_impl(input, target, divisor, output) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T, TrainingTarget<T> Target>
    static constexpr bool supports_log_softmax_batch = supports_storage<T> && supports_storage<Target> && requires(
        const Derived& engine, const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor, ClassificationBatch<T>& batch
    ) {
        { engine.log_softmax_batch_impl(input, target, divisor, batch) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_squared_distance = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, std::size_t divisor) {
        { engine.squared_distance_impl(input, input, divisor) } -> std::same_as<EngineResult<accumulator_t<T>>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_scaled_difference = supports_storage<T> && requires(const Derived& engine, const Tensor<T>& input, accumulator_t<T> scale, Tensor<T>& output) {
        { engine.scaled_difference_impl(input, input, scale, output) } -> std::same_as<EngineResult<void>>;
    };

    template<typename T>
    static constexpr bool supports_add = supports_storage<T> && requires(const Derived& engine, Tensor<T>& dst, const Tensor<T>& src) {
        { engine.add_inplace_impl(dst, src) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_add_scaled = supports_storage<T> && requires(const Derived& engine, Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) {
        { engine.add_scaled_inplace_impl(dst, src, alpha) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_adamw = supports_storage<T> && supports_storage<accumulator_t<T>> && requires(
        const Derived& engine, Tensor<T>& value, const Tensor<T>& gradient,
        AdamWMoments<T>& moments, const AdamWUpdate<accumulator_t<T>>& update
    ) {
        { engine.adamw_inplace_impl(value, gradient, moments, update) } -> std::same_as<EngineResult<void>>;
    };

    template<TrainingValue T>
    static constexpr bool supports_adamw_fusion = supports_adamw<T> && requires(
        const Derived& engine, AdamWPlan<T>& plan, std::span<const Tensor<T>> gradients, const AdamWUpdate<accumulator_t<T>>& update
    ) {
        { engine.prepare_adamw_impl(plan) } -> std::same_as<EngineResult<void>>;
        { engine.adamw_multi_inplace_impl(plan, gradients, update) } -> std::same_as<EngineResult<void>>;
    };

public:
    using context_type = Context;

    [[nodiscard]] bool valid() const noexcept;

    // 前置条件为 valid()。相同的设备描述符不保证两个上下文能互相访问。
    [[nodiscard]] DeviceInfo device() const noexcept;

    // 按整个张量计算时，先检查归属、秩、逻辑元素数和同形输出的字节数。允许非连续视图。
    template<typename T>
    [[nodiscard]] EngineResult<void> check_compute_input(const Tensor<T>& input, std::size_t rank) const requires supports_storage<T>;

    // 允许非连续矩阵。写入时另行检查连续性和重复地址。
    template<typename T>
    [[nodiscard]] EngineResult<void> check_matrix(const Tensor<T>& input) const noexcept requires supports_storage<T>;

    [[nodiscard]] static EngineResult<void> check_write_layout(const TensorLayout& layout) noexcept;

    // 两个连续张量的写入区间必须互不相交。空张量不占用任何元素。
    template<typename T>
    [[nodiscard]] EngineResult<void> check_disjoint(const Tensor<T>& a, const Tensor<T>& b) const noexcept requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> zeros(const Shape& shape) const requires supports_storage<T>;

    // 分配成功后按行主序调用同一个宿主生成器。空张量不调用，生成和转换异常向上传播。
    template<typename T, typename Generator>
    [[nodiscard]] EngineResult<Tensor<T>> generate(const Shape& shape, Generator&& generator) const requires supports_generate<T, Generator>;

    // 导入后张量拥有独立的连续存储；读写按逻辑行主序进行。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> from_host(const Shape& shape, std::span<const T> values) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<void> read(const Tensor<T>& input, std::span<std::type_identity_t<T>> destination) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<void> write(Tensor<T>& output, std::span<const std::type_identity_t<T>> values) const requires supports_storage<T>;

    // 按目标顺序将平铺的主机数据写入连续张量。共享区间的写入值须逐位相同，
    // 否则返回 overlapping_write。所有检查通过后才修改存储，失败时所有目标保持原值。
    template<typename T>
    [[nodiscard]] EngineResult<void> write_many(std::span<Tensor<T>> outputs, std::span<const std::type_identity_t<T>> values) const requires supports_write_many<T>;

    // 视图共享存储并持有独立布局，创建视图不会触发后端数据搬运。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> reshape_view(const Tensor<T>& input, const Shape& target) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> transpose_view(const Tensor<T>& input) const requires supports_storage<T>;

    // 输出第 i 轴对应输入的 axes[i]，所有输入轴必须各出现一次。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> permute_view(const Tensor<T>& input, std::span<const std::size_t> axes) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> permute_view(const Tensor<T>& input, std::initializer_list<std::size_t> axes) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> slice_view(
        const Tensor<T>& input, std::size_t axis, std::size_t start, std::size_t count, std::ptrdiff_t step = 1
    ) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> broadcast_view(const Tensor<T>& input, const Shape& target) const requires supports_storage<T>;

    // 同一后端内的深拷贝，源引擎验证归属，目标引擎提供独立连续存储。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> clone(const Tensor<T>& input) const requires supports_clone<T>;

    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> copy_from(const Derived& source, const Tensor<T>& input) const requires supports_clone<T>;

    // 跨后端复制只接受两端都支持的元素类型。源端按逻辑顺序读取，目标端分配独立存储。
    template<typename T, typename Source, DeviceContext SourceContext>
    [[nodiscard]] EngineResult<Tensor<T>> copy_from(const EngineBase<Source, SourceContext>& source, const Tensor<T>& input) const
        requires (!std::same_as<Derived, Source> && supports_storage<T> && Engine<EngineBase<Source, SourceContext>, T>);

    // 按逻辑列索引从 [M, N] 复制到独立连续的 [M, indices.size()]，保留顺序和重复列。
    // 索引从零开始，越界返回 layout_error 并保留 index_out_of_bounds。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> gather_columns(const Tensor<T>& input, std::span<const std::size_t> indices) const requires supports_gather_columns<T>;

    // 校验并复制 [B,T] 的 ID。快照仅可用于同一上下文、词表行数相同的权重。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<EmbeddingIds> prepare_embedding_ids(const Tensor<T>& weight, const Tensor<std::size_t>& ids) const requires supports_prepare_embedding<T>;

    // 连续的 [V,C] 权重按 [B,T] 中的 ID 取行，返回独立的 [B,T,C]。原始张量每次检查 ID 范围。
    template<TrainingValue T, EmbeddingInput Ids>
    [[nodiscard]] EngineResult<Tensor<T>> embedding(const Tensor<T>& weight, const Ids& ids) const requires supports_embedding<T>;

    // 只借用权重的布局。将连续 dy 的每个 token 累加到对应行，未出现的行返回零。
    template<TrainingValue T, EmbeddingInput Ids>
    [[nodiscard]] EngineResult<Tensor<T>> embedding_backward(const Tensor<T>& weight, const Ids& ids, const Tensor<T>& dy) const requires supports_embedding_backward<T>;

    // 同一上下文的 (M,K) × (K,N) 视图相乘，返回独立连续的 (M,N) 张量。K 为零时结果全零。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> matmul(const Tensor<T>& left, const Tensor<T>& right) const requires supports_matmul<T>;

    // (...,M,K) × (...,K,N) → (...,M,N)，前缀为 (B) 或 (B,H)，两侧必须相同。
    // 共享矩阵时先用 broadcast_view。返回独立连续的张量，K 为零时结果全零。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> batched_matmul(const Tensor<T>& left, const Tensor<T>& right) const requires supports_batched_matmul<T>;

    // 显式指定批量乘积的存储类型。仅开放后端支持的组合，累加类型不变。
    template<typename Out, typename L, typename R>
    [[nodiscard]] EngineResult<Tensor<Out>> batched_matmul_as(const Tensor<L>& left, const Tensor<R>& right) const requires supports_batched_matmul<Out, L, R>;

    // 每行权重须为概率分布。有限值的加权平均只在写回时限制到存储类型的有限范围。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> batched_weighted_sum(const Tensor<accumulator_t<T>>& weights, const Tensor<T>& values) const
        requires supports_batched_matmul<T, accumulator_t<T>, T>;

    // 连续 [B,H,T,D] 按位置合并各头，返回独立连续的 [B,T,H*D]。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> merge_heads(const Tensor<T>& input) const requires supports_pack_heads<T, 1>;

    // 三个连续 [B,H,T,D] 按每个头 Q、K、V 的顺序写成 [B,T,H*3D]。Metal 要求输入分配互相独立。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> pack_qkv(const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v) const requires supports_pack_heads<T, 3>;

    // 同一上下文的 (M,K) × (K,N) 加 (M,1) 列偏置，返回独立连续的 (M,N) 张量。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> matmul_bias(const Tensor<T>& left, const Tensor<T>& right, const Tensor<T>& bias) const requires supports_matmul_bias<T>;

    // 对上述结果 Y 再执行 where_positive(Y, Y)，保留 NaN，非正值写入 +0。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> matmul_bias_positive(const Tensor<T>& left, const Tensor<T>& right, const Tensor<T>& bias) const requires supports_matmul_bias<T>;

    // 为 (M,N) 的每一列加上同一上下文的 (M,1) 偏置，返回独立连续的 (M,N) 张量。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> add_column_bias(const Tensor<T>& input, const Tensor<T>& bias) const requires supports_add_column_bias<T>;

    // 对 (M,N) 的每一行求和，返回独立连续的 (M,1) 张量。N 为零时各行的和均为零。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> sum_columns(const Tensor<T>& input) const requires supports_sum_columns<T>;

    // [classes, batch] 逐列取最大值的行号，返回独立连续的 [1, batch] 张量。类别数须大于零。
    // 并列时取最小行号。含 NaN、正无穷或全为负无穷的列返回 invalid_argument。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<std::size_t>> argmax_columns(const Tensor<T>& scores) const requires supports_argmax_columns<T>;

    // 按列统计非空批次的正确预测数，允许非连续视图。得分按 argmax_columns 规则取类别。
    // 标签约定同交叉熵。概率标签取最大值的最小行号，非法标签返回 invalid_argument。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<std::size_t> count_correct(const Tensor<T>& scores, const Tensor<Target>& target) const requires supports_count_correct<T, Target>;

    // 真实类别为行，预测类别为列。返回独立连续的 [classes, classes] 计数矩阵。
    // 输入须非空，支持非连续视图，得分和标签约定同 count_correct。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<Tensor<std::size_t>> confusion_matrix(const Tensor<T>& scores, const Tensor<Target>& target) const
        requires supports_confusion_matrix<T, Target>;

    // 同形二维张量逐元素选择。条件为正时保留 values，非正时置零，NaN 条件原样传播。
    // 输入允许共享存储或使用非连续视图，结果为独立的连续张量。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> where_positive(const Tensor<T>& condition, const Tensor<T>& values) const requires supports_where_positive<T>;

    // 逐元素计算 GELU 的 tanh 近似。二维输入可为空或非连续，结果独立连续且与输入同形。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> gelu(const Tensor<T>& input) const requires supports_gelu<T>;

    // 根据前向输入重算导数并乘以 dy。两者须为同一上下文的同形矩阵，允许非连续视图。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> gelu_backward(const Tensor<T>& input, const Tensor<T>& dy) const requires supports_gelu_backward<T>;

    // 对二维输入的每一列独立计算归一化指数。行数为零时返回 empty_reduction。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> normalized_exp_columns(const Tensor<T>& input) const requires supports_normalized_exp_columns<T>;

    // 从原始输入重算概率 p，逐列返回 p * (dy - dot(p, dy))。允许同形的非连续视图。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> normalized_exp_columns_backward(const Tensor<T>& input, const Tensor<T>& dy) const requires supports_normalized_exp_columns_backward<T>;

    // 对 [B,H,T,T] 的原始得分按行计算 softmax(scale * input)，第 i 行只含键 0..i。
    // scale 须有限且为正，T 为零返回 empty_reduction。输出独立连续，未来位置严格为零。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> causal_softmax(const Tensor<T>& input, accumulator_t<T> scale) const requires supports_causal_softmax<T>;

    // probabilities 是前向输出，dy 为同形上游梯度。使用相同的 scale，返回对原始得分的梯度。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> causal_softmax_backward(const Tensor<T>& probabilities, const Tensor<T>& dy, accumulator_t<T> scale) const
        requires supports_causal_softmax_backward<T>;

    // 校验可训练的 [1,C] 参数，要求连续、互不重叠且能同时绑定到计算内核。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> check_layer_norm_parameters(const Tensor<T>& gamma, const Tensor<T>& beta) const requires supports_layer_norm<T>;

    // 按连续输入 [...,C] 的末轴做总体方差归一化，再应用 [1,C] 的缩放和平移。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> layer_norm(const Tensor<T>& input, const Tensor<T>& gamma, const Tensor<T>& beta, accumulator_t<T> epsilon) const
        requires supports_layer_norm<T>;

    // 训练前向同时生成 [...,C+1] 的独立缓存。推理使用 layer_norm 可省去这次分配。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<LayerNormTraining<T>> layer_norm_train(const Tensor<T>& input, const Tensor<T>& gamma, const Tensor<T>& beta, accumulator_t<T> epsilon) const
        requires supports_layer_norm<T>;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<LayerNormGradients<T>> layer_norm_backward(const Tensor<accumulator_t<T>>& cache, const Tensor<T>& gamma, const Tensor<T>& dy) const
        requires supports_layer_norm_backward<T>;

    // 只计算 [1,C] 的 dgamma、dbeta。输入为训练缓存 [...,C+1] 和上游梯度 [...,C]，无需 gamma 或 dx。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<std::array<Tensor<T>, 2>> layer_norm_parameter_gradients(const Tensor<accumulator_t<T>>& cache, const Tensor<T>& dy) const
        requires supports_layer_norm_parameter_gradients<T>;

    // 对非空 [classes, batch] 得分计算 -sum(target * log_softmax(input)) / divisor，除数须为正。
    // target 为 [1, batch] 的整数类别或同形概率分布，非法标签返回 invalid_argument。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<accumulator_t<T>> negative_log_softmax_sum(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const
        requires supports_negative_log_softmax_sum<T, Target>;

    // 逐列计算 (sum(target) * softmax(input) - target) / divisor，整数类别等价于独热标签。
    // 支持非连续输入和标签，结果为与输入同形的独立连续张量。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<Tensor<T>> normalized_exp_difference(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const
        requires supports_normalized_exp_difference<T, Target>;

    // 对同一批 [classes, batch] 得分联合计算负对数损失、正确数和梯度。
    // 正除数只作用于损失和梯度。得分及标签校验、并列最大值的处理同 count_correct。
    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<ClassificationBatch<T>> log_softmax_batch(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const
        requires supports_log_softmax_batch<T, Target>;

    // 同形二维张量的平方差之和除以 divisor，默认返回总和。空和为零，除数必须为正。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<accumulator_t<T>> squared_distance(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor = 1) const requires supports_squared_distance<T>;

    // 对同形二维张量计算 scale * (a - b)，返回独立的连续张量。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> scaled_difference(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale) const requires supports_scaled_difference<T>;

    // 原地操作要求连续目标，所有共享视图均可见。重叠输入按写入前的值计算。
    template<typename T>
    [[nodiscard]] EngineResult<void> zero_inplace(Tensor<T>& dst) const requires supports_storage<T>;

    template<typename T>
    [[nodiscard]] EngineResult<void> add_inplace(Tensor<T>& dst, const Tensor<T>& src) const requires supports_add<T>;

    // dst += alpha * src，布局和重叠规则同 add_inplace。乘加完成后再转回 T。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> add_scaled_inplace(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const requires supports_add_scaled<T>;

    // 同形、连续且互不重叠。一次遍历更新参数和两份矩，保留输入梯度。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> adamw_inplace(Tensor<T>& value, const Tensor<T>& gradient, AdamWMoments<T>& moments, const AdamWUpdate<accumulator_t<T>>& update) const requires supports_adamw<T>;

    // 创建独立的零矩并持有参数及可选的累计梯度。未启用或不支持融合时仍可逐项更新。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<AdamWPlan<T>> prepare_adamw(std::span<const AdamWBinding<T>> bindings, bool fuse_parameters = false) const requires supports_adamw<T>;

    // 空梯度列表要求已绑定累计梯度。外部梯度只借用于本步，所有项目先统一校验。
    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> adamw_multi_inplace(AdamWPlan<T>& plan, std::span<const Tensor<std::type_identity_t<T>>> gradients, const AdamWUpdate<accumulator_t<T>>& update) const requires supports_adamw<T>;

protected:
    ~EngineBase() = default;

    [[nodiscard]] const Context& context() const noexcept;
    [[nodiscard]] static EngineError translate(LayoutError error) noexcept;

    template<typename T, typename Allocation>
    [[nodiscard]] static EngineResult<Storage<T>> wrap_allocation(std::expected<std::shared_ptr<Allocation>, AllocationError> allocation);

    // 提供给后端内核的借用，调用前须完成上下文检查。
    template<typename T>
    [[nodiscard]] static const Storage<T>& storage_of(const Tensor<T>& input) noexcept;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_matrix_pair(const Tensor<T>& a, const Tensor<T>& b) const noexcept;

    template<TrainingValue T, TrainingTarget<T> Target>
    [[nodiscard]] EngineResult<void> check_class_layout(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor = 1) const noexcept;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_inplace(const Tensor<T>& dst, const Tensor<T>& src) const noexcept;

    // 只用于已校验的非空原地操作，回调执行期间保留必要的源快照。
    template<typename T, typename Op>
    [[nodiscard]] EngineResult<void> with_contiguous_source(const Tensor<T>& dst, const Tensor<T>& src, bool shared, Op op) const;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_transfer(std::span<const Tensor<T>> tensors, std::size_t count) const noexcept;

private:
    // 跨后端复制在分配目标前检查源归属，无须具体引擎彼此声明友元。
    template<typename, DeviceContext>
    friend class EngineBase;

    // 限制基类的构造和赋值，避免切片或把无关类型静态转换为 Derived。
    friend Derived;

    explicit EngineBase(std::shared_ptr<Context> context) noexcept;
    EngineBase(const EngineBase&) noexcept = default;
    EngineBase(EngineBase&&) noexcept = default;
    EngineBase& operator=(const EngineBase&) noexcept = default;
    EngineBase& operator=(EngineBase&&) noexcept = default;

    [[nodiscard]] const Derived& derived() const noexcept;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_access(const Storage<T>& storage) const noexcept;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_rank(const Tensor<T>& input, std::size_t rank) const noexcept;

    template<typename T>
    [[nodiscard]] static EngineResult<Tensor<T>> make_tensor(Storage<T> storage, TensorLayout layout);

    // 新分配只供完整覆盖的内部路径使用，初始化成功前不交给调用者。
    template<typename T>
    [[nodiscard]] EngineResult<Tensor<T>> allocate(const Shape& shape) const;

    [[nodiscard]] EngineResult<void> check_kernel_size(const Shape& shape) const;

    template<TrainingValue T, EmbeddingInput Ids>
    [[nodiscard]] EngineResult<const Tensor<std::size_t>*> check_embedding(const Tensor<T>& weight, const Ids& ids) const;

    template<typename Out, typename L, typename R>
    [[nodiscard]] EngineResult<Tensor<Out>> batched_product(const Tensor<L>& left, const Tensor<R>& right, bool weighted) const;

    template<TrainingValue T, std::size_t N>
    [[nodiscard]] EngineResult<Tensor<T>> pack_heads(const std::array<const Tensor<T>*, N>& inputs) const;

    template<typename T, typename Kernel>
    [[nodiscard]] EngineResult<Tensor<T>> compute_matrix(const Shape& shape, Kernel kernel) const;

    template<typename T>
    [[nodiscard]] EngineResult<Shape> matmul_shape(const Tensor<T>& left, const Tensor<T>& right) const;

    template<typename T>
    [[nodiscard]] EngineResult<void> check_column_bias(const Shape& shape, const Tensor<T>& bias) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<T>> compute_matmul_bias(const Tensor<T>& left, const Tensor<T>& right, const Tensor<T>& bias, bool positive) const;

    template<TrainingValue T, typename Kernel>
    [[nodiscard]] EngineResult<Tensor<T>> compute_exp_columns(const Tensor<T>& input, Kernel kernel) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<void> check_causal_softmax(const Tensor<T>& input, accumulator_t<T> scale) const noexcept;

    template<bool Backward, TrainingValue T, typename U>
    [[nodiscard]] EngineResult<void> check_layer_norm(const Tensor<T>& input, const Tensor<U>& aux, const Tensor<T>* gamma = nullptr) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<Tensor<accumulator_t<T>>> allocate_layer_norm_cache(const Shape& shape) const;

    template<TrainingValue T>
    [[nodiscard]] EngineResult<std::array<Tensor<T>, 2>> allocate_layer_norm_gradients(const Shape& parameters, bool empty) const;

    template<typename T, typename Transform>
    [[nodiscard]] EngineResult<Tensor<T>> transform_view(const Tensor<T>& input, Transform transform) const;

    std::shared_ptr<Context> context_;
};

template<typename Derived, DeviceContext Context>
EngineBase<Derived, Context>::EngineBase(std::shared_ptr<Context> context) noexcept
    : context_(std::move(context)) {}

template<typename Derived, DeviceContext Context>
const Derived& EngineBase<Derived, Context>::derived() const noexcept {
    return static_cast<const Derived&>(*this);
}

template<typename Derived, DeviceContext Context>
const Context& EngineBase<Derived, Context>::context() const noexcept {
    assert(valid());
    return *context_;
}

template<typename Derived, DeviceContext Context>
bool EngineBase<Derived, Context>::valid() const noexcept {
    return static_cast<bool>(context_);
}

template<typename Derived, DeviceContext Context>
DeviceInfo EngineBase<Derived, Context>::device() const noexcept {
    return context().device();
}

template<typename Derived, DeviceContext Context>
template<typename T>
const Storage<T>& EngineBase<Derived, Context>::storage_of(const Tensor<T>& input) noexcept {
    assert(input.valid());
    return input.storage_;
}

template<typename Derived, DeviceContext Context>
EngineError EngineBase<Derived, Context>::translate(LayoutError error) noexcept {
    const auto code = error == LayoutError::allocation_failure
        ? EngineErrorCode::allocation_failure : EngineErrorCode::layout_error;
    return {code, error};
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Allocation>
EngineResult<Storage<T>> EngineBase<Derived, Context>::wrap_allocation(std::expected<std::shared_ptr<Allocation>, AllocationError> allocation) {
    if (!allocation) {
        switch (allocation.error()) {
        case AllocationError::invalid_context:
            return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
        case AllocationError::size_overflow:
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        case AllocationError::allocation_failure:
            return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
        }
        std::unreachable();
    }
    auto storage = Storage<T>::from_allocation(std::move(*allocation));
    if (!storage) {
        const auto code = storage.error() == StorageError::size_overflow ? EngineErrorCode::size_overflow : EngineErrorCode::invalid_tensor;
        return std::unexpected(EngineError{code});
    }
    return std::move(*storage);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_access(const Storage<T>& storage) const noexcept {
    if (!storage.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
    }
    if (!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if (!storage.belongs_to(context())) {
        return std::unexpected(EngineError{EngineErrorCode::device_mismatch});
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_rank(const Tensor<T>& input, std::size_t rank) const noexcept {
    if (auto status = check_access(input.storage_); !status) {
        return status;
    }
    if (input.layout_.shape().rank() != rank) {
        return std::unexpected(translate(LayoutError::rank_mismatch));
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_compute_input(const Tensor<T>& input, std::size_t rank) const requires supports_storage<T> {
    if (auto status = check_rank(input, rank); !status) {
        return status;
    }
    const auto& shape = input.layout_.shape();
    if (shape.numel() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    return check_kernel_size(shape);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_matrix(const Tensor<T>& input) const noexcept requires supports_storage<T> {
    return check_rank(input, 2);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_matrix_pair(const Tensor<T>& a, const Tensor<T>& b) const noexcept {
    if (auto status = check_matrix(a); !status) {
        return status;
    }
    if (auto status = check_matrix(b); !status) {
        return status;
    }
    if (a.layout_.shape() != b.layout_.shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<void> EngineBase<Derived, Context>::check_class_layout(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const noexcept {
    if (auto status = check_matrix(input); !status) {
        return status;
    }
    if (auto status = check_matrix(target); !status) {
        return status;
    }
    const auto& shape = input.layout_.shape();
    const auto dims = shape.dimensions();
    const auto labels = target.layout_.shape().dimensions();
    if (labels[0] != (std::integral<Target> ? 1 : dims[0]) || labels[1] != dims[1]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (divisor == 0 || shape.empty()) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::make_tensor(Storage<T> storage, TensorLayout layout) {
    if (auto status = layout.validate_storage(storage.size()); !status) {
        return std::unexpected(translate(status.error()));
    }
    return Tensor<T>(std::move(storage), std::move(layout));
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_transfer(std::span<const Tensor<T>> tensors, std::size_t count) const noexcept {
    if (tensors.empty() && !valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    std::size_t total = 0;
    for (const auto& tensor : tensors) {
        if (auto status = check_access(tensor.storage_); !status) {
            return status;
        }
        const auto size = tensor.layout_.shape().numel();
        if (size > std::numeric_limits<std::size_t>::max() - total) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        total += size;
    }
    if (count != total) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    return {};
}

template<typename Derived, DeviceContext Context>
EngineResult<void> EngineBase<Derived, Context>::check_write_layout(const TensorLayout& layout) noexcept {
    if (layout.is_contiguous()) {
        return {};
    }
    const auto dimensions = layout.shape().dimensions();
    const auto strides = layout.strides();
    for (std::size_t axis = 0; axis < dimensions.size(); ++axis) {
        if (dimensions[axis] > 1 && strides[axis] == 0) {
            return std::unexpected(EngineError{EngineErrorCode::overlapping_write});
        }
    }
    return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_disjoint(const Tensor<T>& a, const Tensor<T>& b) const noexcept requires supports_storage<T> {
    if (auto status = check_access(a.storage_); !status) {
        return status;
    }
    if (auto status = check_access(b.storage_); !status) {
        return status;
    }
    if (!a.layout_.is_contiguous() || !b.layout_.is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    if (a.storage_.shares_allocation(b.storage_)) {
        const auto left = a.layout_.address_bounds();
        const auto right = b.layout_.address_bounds();
        if (left && right && left->first <= right->last && right->first <= left->last) {
            return std::unexpected(EngineError{EngineErrorCode::overlapping_write});
        }
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_inplace(const Tensor<T>& dst, const Tensor<T>& src) const noexcept {
    if (auto status = check_access(dst.storage_); !status) {
        return status;
    }
    if (auto status = check_access(src.storage_); !status) {
        return status;
    }
    if (dst.layout_.shape() != src.layout_.shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (!dst.layout_.is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Op>
EngineResult<void> EngineBase<Derived, Context>::with_contiguous_source(const Tensor<T>& dst, const Tensor<T>& src, bool shared, Op op) const {
    const auto a = *dst.layout_.address_bounds();
    const auto b = *src.layout_.address_bounds();
    const bool shifted_overlap = shared && a.first != b.first && a.first <= b.last && b.first <= a.last;
    if (src.layout_.is_contiguous() && !shifted_overlap) {
        return op(src);
    }
    auto snapshot = clone(src);
    if (!snapshot) {
        return std::unexpected(snapshot.error());
    }
    return op(std::as_const(*snapshot));
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::allocate(const Shape& shape) const {
    if (!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if (shape.numel() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    auto layout = TensorLayout::contiguous(shape);
    if (!layout) {
        return std::unexpected(translate(layout.error()));
    }
    auto storage = derived().template allocate_impl<T>(context_, shape.numel());
    if (!storage) {
        return std::unexpected(storage.error());
    }
    if (auto status = check_access(*storage); !status) {
        return std::unexpected(status.error());
    }
    return make_tensor(std::move(*storage), std::move(*layout));
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::zeros(const Shape& shape) const requires supports_storage<T> {
    auto output = allocate<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }
    if (auto status = derived().zero_impl(*output); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Generator>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::generate(const Shape& shape, Generator&& generator) const requires supports_generate<T, Generator> {
    auto output = allocate<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }
    if (auto status = derived().generate_impl(*output, generator); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::from_host(const Shape& shape, std::span<const T> values) const requires supports_storage<T> {
    if (!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    if (values.size() != shape.numel()) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    auto output = allocate<T>(shape);
    if (!output || values.empty()) {
        return output;
    }
    if (auto status = derived().write_impl(*output, values); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::read(const Tensor<T>& input, std::span<std::type_identity_t<T>> destination) const requires supports_storage<T> {
    if (auto status = check_transfer<T>({&input, 1}, destination.size()); !status || destination.empty()) {
        return status;
    }
    return derived().read_impl(input, destination);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::write(Tensor<T>& output, std::span<const std::type_identity_t<T>> values) const requires supports_storage<T> {
    if (auto status = check_transfer<T>({&output, 1}, values.size()); !status || values.empty()) {
        return status;
    }
    if (auto status = check_write_layout(output.layout_); !status) {
        return status;
    }
    return derived().write_impl(output, values);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::write_many(std::span<Tensor<T>> outputs, std::span<const std::type_identity_t<T>> values) const
    requires supports_write_many<T> {
    if (auto status = check_transfer<T>(outputs, values.size()); !status || values.empty()) {
        return status;
    }

    // 连续布局的区间已由存储容量约束。只比较同一存储的交集，避免复制整批数据。
    auto remaining = values;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& output = outputs[i];
        if (auto status = check_write_layout(output.layout()); !status) {
            return status;
        }
        const auto start = static_cast<std::size_t>(output.layout().offset());
        const auto size = output.layout().shape().numel();
        auto previous = values;
        for (const auto& other : outputs.first(i)) {
            const auto block = previous.first(other.layout().shape().numel());
            previous = previous.subspan(block.size());
            if (!storage_of(output).shares_allocation(storage_of(other))) {
                continue;
            }
            const auto offset = static_cast<std::size_t>(other.layout().offset());
            const auto first = std::max(start, offset);
            const auto end = std::min(start + size, offset + block.size());
            if (first >= end) {
                continue;
            }
            const auto a = remaining.subspan(first - start, end - first);
            const auto b = block.subspan(first - offset, end - first);
            if (!std::ranges::equal(std::as_bytes(a), std::as_bytes(b))) {
                return std::unexpected(EngineError{EngineErrorCode::overlapping_write});
            }
        }
        remaining = remaining.subspan(size);
    }

    return derived().write_many_impl(outputs, values);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::clone(const Tensor<T>& input) const requires supports_clone<T> {
    return copy_from(derived(), input);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::copy_from(const Derived& source, const Tensor<T>& input) const requires supports_clone<T> {
    if (auto status = source.check_access(input.storage_); !status) {
        return std::unexpected(status.error());
    }
    auto output = allocate<T>(input.layout_.shape());
    if (!output || input.layout_.shape().empty()) {
        return output;
    }
    if (auto status = derived().clone_impl(input, *output); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Source, DeviceContext SourceContext>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::copy_from(const EngineBase<Source, SourceContext>& source, const Tensor<T>& input) const
    requires (!std::same_as<Derived, Source> && supports_storage<T> && Engine<EngineBase<Source, SourceContext>, T>) {
    if (auto status = source.check_access(input.storage_); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = input.layout_.shape();
    auto output = allocate<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }

    // 可借用连续宿主目标时直接读入，其他后端通过临时数组传输。
    if constexpr (requires { { derived().contiguous_span(*output) } -> std::same_as<std::span<T>>; }) {
        if (auto status = source.read(input, derived().contiguous_span(*output)); !status) {
            return std::unexpected(status.error());
        }
    } else {
        try {
            auto host = std::make_unique_for_overwrite<T[]>(shape.numel());
            std::span<T> values(host.get(), shape.numel());
            if (auto status = source.read(input, values); !status) {
                return std::unexpected(status.error());
            }
            if (auto status = derived().write_impl(*output, std::span<const T>{values}); !status) {
                return std::unexpected(status.error());
            }
        } catch (const std::bad_alloc&) {
            return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
        }
    }
    return output;
}

template<typename Derived, DeviceContext Context>
EngineResult<void> EngineBase<Derived, Context>::check_kernel_size(const Shape& shape) const {
    // 即使实际存储只有一个元素，内核也要能索引整个逻辑矩阵。
    if constexpr (requires { context().max_kernel_elements(); }) {
        if (shape.numel() > context().max_kernel_elements()) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Kernel>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::compute_matrix(const Shape& shape, Kernel kernel) const {
    if (auto status = check_kernel_size(shape); !status) {
        return std::unexpected(status.error());
    }
    auto output = allocate<T>(shape);
    if (!output || shape.empty()) {
        return output;
    }
    if (auto status = kernel(*output); !status) {
        return std::unexpected(status.error());
    }
    return output;
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::gather_columns(const Tensor<T>& input, std::span<const std::size_t> indices) const requires supports_gather_columns<T> {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    const auto dims = input.layout_.shape().dimensions();
    // 在分配输出前检查所有索引，零行矩阵也须满足列范围约束。
    for (const auto col : indices) {
        if (col >= dims[1]) {
            return std::unexpected(translate(LayoutError::index_out_of_bounds));
        }
    }
    const auto shape = Shape::create({dims[0], indices.size()});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    return compute_matrix<T>(*shape, [&](Tensor<T>& output) {
        return derived().gather_columns_impl(input, indices, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, EmbeddingInput Ids>
EngineResult<const Tensor<std::size_t>*> EngineBase<Derived, Context>::check_embedding(const Tensor<T>& weight, const Ids& ids) const {
    if (auto status = check_compute_input(weight, 2); !status) {
        return std::unexpected(status.error());
    }
    const Tensor<std::size_t>* input;
    if constexpr (std::same_as<Ids, EmbeddingIds>) {
        if (!ids.snapshot_) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
        }
        input = &ids.snapshot_->ids;
        if (ids.snapshot_->vocab_size != weight.layout_.shape().dimensions()[0]) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
    } else {
        input = &ids;
    }
    if (auto status = check_compute_input(*input, 2); !status) {
        return std::unexpected(status.error());
    }
    if (weight.layout_.shape().empty()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (!weight.layout_.is_contiguous() || !input->layout_.is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    return input;
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<EmbeddingIds> EngineBase<Derived, Context>::prepare_embedding_ids(const Tensor<T>& weight, const Tensor<std::size_t>& ids) const requires supports_prepare_embedding<T> {
    if (auto status = check_embedding(weight, ids); !status) {
        return std::unexpected(status.error());
    }
    const auto rows = weight.layout_.shape().dimensions()[0];
    auto output = allocate<std::size_t>(ids.layout_.shape());
    if (!output) {
        return std::unexpected(output.error());
    }
    EmbeddingSnapshot snapshot{std::move(*output), rows};
    if (!ids.layout_.shape().empty()) {
        if (auto status = derived().prepare_embedding_ids_impl(ids, snapshot); !status) {
            return std::unexpected(status.error());
        }
    }
    try {
        return EmbeddingIds(std::make_shared<const EmbeddingSnapshot>(std::move(snapshot)));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, EmbeddingInput Ids>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::embedding(const Tensor<T>& weight, const Ids& ids) const requires supports_embedding<T> {
    const auto input = check_embedding(weight, ids);
    if (!input) {
        return std::unexpected(input.error());
    }
    const auto dims = (*input)->layout_.shape().dimensions();
    const auto shape = Shape::create({dims[0], dims[1], weight.layout_.shape().dimensions()[1]});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    return compute_matrix<T>(*shape, [&](Tensor<T>& output) {
        return derived().embedding_impl(weight, **input, std::same_as<Ids, EmbeddingIds>, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, EmbeddingInput Ids>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::embedding_backward(const Tensor<T>& weight, const Ids& ids, const Tensor<T>& dy) const requires supports_embedding_backward<T> {
    const auto input = check_embedding(weight, ids);
    if (!input) {
        return std::unexpected(input.error());
    }
    if (auto status = check_compute_input(dy, 3); !status) {
        return std::unexpected(status.error());
    }
    const auto dims = (*input)->layout_.shape().dimensions();
    const auto grad = dy.layout_.shape().dimensions();
    if (grad[0] != dims[0] || grad[1] != dims[1] || grad[2] != weight.layout_.shape().dimensions()[1]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (!dy.layout_.is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    return compute_matrix<T>(weight.layout_.shape(), [&](Tensor<T>& output) {
        if ((*input)->layout_.shape().empty()) {
            return derived().zero_impl(output);
        }
        const EmbeddingSnapshot* snapshot = nullptr;
        if constexpr (std::same_as<Ids, EmbeddingIds>) {
            snapshot = ids.snapshot_.get();
        }
        return derived().embedding_backward_impl(**input, dy, snapshot, output);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Shape> EngineBase<Derived, Context>::matmul_shape(const Tensor<T>& left, const Tensor<T>& right) const {
    if (auto status = check_matrix(left); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_matrix(right); !status) {
        return std::unexpected(status.error());
    }
    const auto a = left.layout_.shape().dimensions();
    const auto b = right.layout_.shape().dimensions();
    if (a[1] != b[0]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    auto shape = Shape::create({a[0], b[1]});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    return std::move(*shape);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::matmul(const Tensor<T>& left, const Tensor<T>& right) const requires supports_matmul<T> {
    const auto shape = matmul_shape(left, right);
    if (!shape) {
        return std::unexpected(shape.error());
    }
    return compute_matrix<T>(*shape, [&](Tensor<T>& output) {
        // 空内积也要先检查输出索引上限，再分配并清零，融合偏置回退同样走此路径。
        if (left.layout_.shape().dimensions()[1] == 0) {
            return derived().zero_impl(output);
        }
        return derived().matmul_impl(left, right, output);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::batched_matmul(const Tensor<T>& left, const Tensor<T>& right) const requires supports_batched_matmul<T> {
    return batched_product<T>(left, right, false);
}

template<typename Derived, DeviceContext Context>
template<typename Out, typename L, typename R>
EngineResult<Tensor<Out>> EngineBase<Derived, Context>::batched_matmul_as(const Tensor<L>& left, const Tensor<R>& right) const requires supports_batched_matmul<Out, L, R> {
    return batched_product<Out>(left, right, false);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::batched_weighted_sum(const Tensor<accumulator_t<T>>& weights, const Tensor<T>& values) const
    requires supports_batched_matmul<T, accumulator_t<T>, T> {
    return batched_product<T>(weights, values, true);
}

template<typename Derived, DeviceContext Context>
template<typename Out, typename L, typename R>
EngineResult<Tensor<Out>> EngineBase<Derived, Context>::batched_product(const Tensor<L>& left, const Tensor<R>& right, bool weighted) const {
    if (auto status = check_access(left.storage_); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_access(right.storage_); !status) {
        return std::unexpected(status.error());
    }
    const auto a = left.layout_.shape().dimensions();
    const auto b = right.layout_.shape().dimensions();
    if (a.size() != b.size() || (a.size() != 3 && a.size() != 4)) {
        return std::unexpected(translate(LayoutError::rank_mismatch));
    }
    const auto prefix = a.size() - 2;
    if (!std::ranges::equal(a.first(prefix), b.first(prefix)) || a.back() != b[prefix]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    const auto shape = a.size() == 3 ? Shape::create({a[0], a[1], b.back()})
                                     : Shape::create({a[0], a[1], a[2], b.back()});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    return compute_matrix<Out>(*shape, [&](Tensor<Out>& output) {
        if (a.back() == 0) {
            return derived().zero_impl(output);
        }
        return derived().batched_matmul_impl(left, right, output, weighted);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::merge_heads(const Tensor<T>& input) const requires supports_pack_heads<T, 1> {
    return pack_heads(std::array{&input});
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::pack_qkv(const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v) const requires supports_pack_heads<T, 3> {
    return pack_heads(std::array{&q, &k, &v});
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, std::size_t N>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::pack_heads(const std::array<const Tensor<T>*, N>& inputs) const {
    for (const auto* input : inputs) {
        if (auto status = check_compute_input(*input, 4); !status) {
            return std::unexpected(status.error());
        }
        if (input->layout_.shape() != inputs.front()->layout_.shape()) {
            return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
        }
        if (!input->layout_.is_contiguous()) {
            return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
        }
    }
    // 零批次也要保证合并后的特征维本身可表示。
    const auto dims = inputs.front()->layout_.shape().dimensions();
    if (dims[3] != 0 && dims[1] > std::numeric_limits<std::size_t>::max() / N / dims[3]) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    if constexpr (N == 3 && requires { derived().check_independent_inputs(inputs); }) {
        if (auto status = derived().check_independent_inputs(inputs); !status) {
            return std::unexpected(status.error());
        }
    }
    const auto shape = Shape::create({dims[0], dims[2], dims[1] * dims[3] * N});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    return compute_matrix<T>(*shape, [&](Tensor<T>& output) {
        return derived().pack_heads_impl(inputs, output);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::check_column_bias(const Shape& shape, const Tensor<T>& bias) const {
    if (auto status = check_matrix(bias); !status) {
        return status;
    }
    const auto bias_dims = bias.layout_.shape().dimensions();
    if (bias_dims[0] != shape.dimensions()[0] || bias_dims[1] != 1) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::matmul_bias(const Tensor<T>& left, const Tensor<T>& right, const Tensor<T>& bias) const requires supports_matmul_bias<T> {
    return compute_matmul_bias(left, right, bias, false);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::matmul_bias_positive(const Tensor<T>& left, const Tensor<T>& right, const Tensor<T>& bias) const requires supports_matmul_bias<T> {
    return compute_matmul_bias(left, right, bias, true);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::compute_matmul_bias(const Tensor<T>& left, const Tensor<T>& right, const Tensor<T>& bias, bool positive) const {
    const auto shape = matmul_shape(left, right);
    if (!shape) {
        return std::unexpected(shape.error());
    }
    if (auto status = check_column_bias(*shape, bias); !status) {
        return std::unexpected(status.error());
    }
    // 融合内核要求三个非空、独立绑定的输入。空内积仍需加偏置。
    if (left.layout_.shape().dimensions()[1] == 0 || left.storage_.shares_allocation(right.storage_) ||
        left.storage_.shares_allocation(bias.storage_) || right.storage_.shares_allocation(bias.storage_)) {
        auto product = matmul(left, right);
        if (!product) {
            return std::unexpected(product.error());
        }
        auto sum = add_column_bias(*product, bias);
        if (!sum || !positive) {
            return sum;
        }
        return where_positive(*sum, *sum);
    }
    return compute_matrix<T>(*shape, [&](Tensor<T>& output) {
        return derived().matmul_bias_impl(left, right, bias, positive, output);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::add_column_bias(const Tensor<T>& input, const Tensor<T>& bias) const requires supports_add_column_bias<T> {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = input.layout_.shape();
    if (auto status = check_column_bias(shape, bias); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<T>(shape, [&](Tensor<T>& output) {
        return derived().add_column_bias_impl(input, bias, output);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::sum_columns(const Tensor<T>& input) const requires supports_sum_columns<T> {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = input.layout_.shape();
    auto output_shape = Shape::create({shape.dimensions()[0], 1});
    if (!output_shape) {
        const auto code = output_shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    if (shape.empty()) {
        return zeros<T>(*output_shape);
    }
    return compute_matrix<T>(*output_shape, [&](Tensor<T>& output) {
        return derived().sum_columns_impl(input, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<std::size_t>> EngineBase<Derived, Context>::argmax_columns(const Tensor<T>& scores) const requires supports_argmax_columns<T> {
    if (auto status = check_matrix(scores); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = scores.layout_.shape();
    const auto dims = shape.dimensions();
    if (dims[0] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    if (auto status = check_kernel_size(shape); !status) {
        return std::unexpected(status.error());
    }
    auto output_shape = Shape::create({1, dims[1]});
    if (!output_shape) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
    return compute_matrix<std::size_t>(*output_shape, [&](Tensor<std::size_t>& output) {
        return derived().argmax_columns_impl(scores, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<std::size_t> EngineBase<Derived, Context>::count_correct(const Tensor<T>& scores, const Tensor<Target>& target) const
    requires supports_count_correct<T, Target> {
    if (auto status = check_class_layout(scores, target); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_kernel_size(scores.layout_.shape()); !status) {
        return std::unexpected(status.error());
    }
    return derived().count_correct_impl(scores, target);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<Tensor<std::size_t>> EngineBase<Derived, Context>::confusion_matrix(const Tensor<T>& scores, const Tensor<Target>& target) const
    requires supports_confusion_matrix<T, Target> {
    if (auto status = check_class_layout(scores, target); !status) {
        return std::unexpected(status.error());
    }
    const auto& input = scores.layout_.shape();
    if (auto status = check_kernel_size(input); !status) {
        return std::unexpected(status.error());
    }
    const auto classes = input.dimensions()[0];
    // 广播视图的逻辑类别数可以极大。先检查 C × C 个计数的字节数，再访问标签。
    if (classes > std::numeric_limits<std::size_t>::max() / sizeof(std::size_t) / classes) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    if constexpr (requires { derived().check_class_targets(scores, target); }) {
        if (auto status = derived().check_class_targets(scores, target); !status) {
            return std::unexpected(status.error());
        }
    }
    const auto shape = Shape::create({classes, classes});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    // 各后端在累加前初始化独立的输出，避免设备端统计先同步读回前向结果。
    return compute_matrix<std::size_t>(*shape, [&](Tensor<std::size_t>& output) {
        return derived().confusion_matrix_impl(scores, target, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::where_positive(const Tensor<T>& condition, const Tensor<T>& values) const requires supports_where_positive<T> {
    if (auto status = check_matrix_pair(condition, values); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<T>(condition.layout_.shape(), [&](Tensor<T>& output) {
        return derived().where_positive_impl(condition, values, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::gelu(const Tensor<T>& input) const requires supports_gelu<T> {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<T>(input.layout_.shape(), [&](Tensor<T>& output) {
        return derived().gelu_impl(input, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::gelu_backward(const Tensor<T>& input, const Tensor<T>& dy) const requires supports_gelu_backward<T> {
    if (auto status = check_matrix_pair(input, dy); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<T>(input.layout_.shape(), [&](Tensor<T>& output) {
        return derived().gelu_backward_impl(input, dy, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, typename Kernel>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::compute_exp_columns(const Tensor<T>& input, Kernel kernel) const {
    const auto& shape = input.layout_.shape();
    if (shape.dimensions()[0] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    // 需要额外工作区的后端在分配输出前检查容量，避免超大广播视图掩盖溢出。
    if constexpr (requires { derived().check_exp_capacity(input); }) {
        if (auto status = derived().check_exp_capacity(input); !status) {
            return std::unexpected(status.error());
        }
    }
    return compute_matrix<T>(shape, kernel);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::normalized_exp_columns(const Tensor<T>& input) const requires supports_normalized_exp_columns<T> {
    if (auto status = check_matrix(input); !status) {
        return std::unexpected(status.error());
    }
    return compute_exp_columns(input, [&](Tensor<T>& output) {
        return derived().normalized_exp_columns_impl(input, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::normalized_exp_columns_backward(const Tensor<T>& input, const Tensor<T>& dy) const
    requires supports_normalized_exp_columns_backward<T> {
    if (auto status = check_matrix_pair(input, dy); !status) {
        return std::unexpected(status.error());
    }
    return compute_exp_columns(input, [&](Tensor<T>& output) {
        return derived().normalized_exp_columns_backward_impl(input, dy, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<void> EngineBase<Derived, Context>::check_causal_softmax(const Tensor<T>& input, accumulator_t<T> scale) const noexcept {
    if (auto status = check_rank(input, 4); !status) {
        return status;
    }
    const auto dims = input.layout_.shape().dimensions();
    if (dims[2] != dims[3]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (dims[3] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    if (!std::isfinite(scale) || scale <= 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::causal_softmax(const Tensor<T>& input, accumulator_t<T> scale) const requires supports_causal_softmax<T> {
    if (auto status = check_causal_softmax(input, scale); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<T>(input.layout_.shape(), [&](Tensor<T>& output) {
        return derived().causal_softmax_impl(input, scale, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::causal_softmax_backward(const Tensor<T>& probabilities, const Tensor<T>& dy, accumulator_t<T> scale) const
    requires supports_causal_softmax_backward<T> {
    if (auto status = check_causal_softmax(probabilities, scale); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_rank(dy, 4); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = probabilities.layout_.shape();
    if (dy.layout_.shape() != shape) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    return compute_matrix<T>(shape, [&](Tensor<T>& output) {
        return derived().causal_softmax_backward_impl(probabilities, dy, scale, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<void> EngineBase<Derived, Context>::check_layer_norm_parameters(const Tensor<T>& gamma, const Tensor<T>& beta) const
    requires supports_layer_norm<T> {
    const std::array parameters{&gamma, &beta};
    for (const auto* param : parameters) {
        if (auto status = check_compute_input(*param, 2); !status) {
            return status;
        }
    }
    const auto& shape = gamma.layout_.shape();
    if (shape.dimensions()[0] != 1 || shape.empty() || shape != beta.layout_.shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (auto status = check_disjoint(gamma, beta); !status) {
        return status;
    }
    if constexpr (requires { derived().check_independent_inputs(parameters); }) {
        return derived().check_independent_inputs(parameters);
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<bool Backward, TrainingValue T, typename U>
EngineResult<void> EngineBase<Derived, Context>::check_layer_norm(const Tensor<T>& input, const Tensor<U>& aux, const Tensor<T>* gamma) const {
    assert(Backward || gamma);
    const auto& shape = input.layout_.shape();
    if (auto status = check_compute_input(input, std::max<std::size_t>(1, shape.rank())); !status) {
        return status;
    }
    if (auto status = check_compute_input(aux, Backward ? shape.rank() : 2); !status) {
        return status;
    }
    const auto dims = shape.dimensions();
    if (dims.back() == 0) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (dims.back() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    if (gamma) {
        if (auto status = check_compute_input(*gamma, 2); !status) {
            return status;
        }
        const auto params = gamma->layout_.shape().dimensions();
        if (params[0] != 1 || params[1] != dims.back()) {
            return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
        }
    }
    if constexpr (Backward) {
        // 校验每个前导维度，避免把相同总行数的不同序列配到一起。
        const auto cache = aux.layout_.shape().dimensions();
        if (cache.back() != dims.back() + 1 || !std::equal(dims.begin(), dims.end() - 1, cache.begin())) {
            return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
        }
    } else if (aux.layout_.shape() != gamma->layout_.shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (!input.layout_.is_contiguous() || !aux.layout_.is_contiguous() || (gamma && !gamma->layout_.is_contiguous())) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    if constexpr (requires { derived().check_independent_inputs(std::array{&input, &aux}); }) {
        return gamma ? derived().check_independent_inputs(std::array{&input, &aux, gamma})
                     : derived().check_independent_inputs(std::array{&input, &aux});
    }
    return {};
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<accumulator_t<T>>> EngineBase<Derived, Context>::allocate_layer_norm_cache(const Shape& shape) const {
    try {
        const auto dims = shape.dimensions();
        std::vector<std::size_t> sizes(dims.begin(), dims.end());
        // 末轴已与非空参数核对，并通过参数字节数上限检查。
        ++sizes.back();
        const auto cache = Shape::create(sizes);
        if (!cache) {
            const auto code = cache.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
            return std::unexpected(EngineError{code});
        }
        if (auto status = check_kernel_size(*cache); !status) {
            return std::unexpected(status.error());
        }
        return allocate<accumulator_t<T>>(*cache);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::layer_norm(const Tensor<T>& input, const Tensor<T>& gamma, const Tensor<T>& beta, accumulator_t<T> epsilon) const
    requires supports_layer_norm<T> {
    if (!std::isfinite(epsilon) || epsilon <= 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (auto status = check_layer_norm<false>(input, beta, &gamma); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<T>(input.layout_.shape(), [&](Tensor<T>& output) {
        return derived().layer_norm_impl(input, gamma, beta, epsilon, output, nullptr);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<LayerNormTraining<T>> EngineBase<Derived, Context>::layer_norm_train(const Tensor<T>& input, const Tensor<T>& gamma, const Tensor<T>& beta, accumulator_t<T> epsilon) const
    requires supports_layer_norm<T> {
    if (!std::isfinite(epsilon) || epsilon <= 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (auto status = check_layer_norm<false>(input, beta, &gamma); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = input.layout_.shape();
    auto cache = allocate_layer_norm_cache<T>(shape);
    if (!cache) {
        return std::unexpected(cache.error());
    }
    auto output = compute_matrix<T>(shape, [&](Tensor<T>& y) {
        return derived().layer_norm_impl(input, gamma, beta, epsilon, y, &*cache);
    });
    if (!output) {
        return std::unexpected(output.error());
    }
    return LayerNormTraining<T>{std::move(*output), std::move(*cache)};
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<std::array<Tensor<T>, 2>> EngineBase<Derived, Context>::allocate_layer_norm_gradients(const Shape& parameters, bool empty) const {
    auto dg = empty ? zeros<T>(parameters) : allocate<T>(parameters);
    if (!dg) {
        return std::unexpected(dg.error());
    }
    auto db = empty ? zeros<T>(parameters) : allocate<T>(parameters);
    if (!db) {
        return std::unexpected(db.error());
    }
    return std::array{std::move(*dg), std::move(*db)};
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<std::array<Tensor<T>, 2>> EngineBase<Derived, Context>::layer_norm_parameter_gradients(const Tensor<accumulator_t<T>>& cache, const Tensor<T>& dy) const
    requires supports_layer_norm_parameter_gradients<T> {
    if (auto status = check_layer_norm<true>(dy, cache); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = dy.layout_.shape();
    const auto params = Shape::create({1, shape.dimensions().back()});
    if (!params) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
    if (auto status = check_kernel_size(*params); !status) {
        return std::unexpected(status.error());
    }
    auto gradients = allocate_layer_norm_gradients<T>(*params, shape.empty());
    if (!gradients || shape.empty()) {
        return gradients;
    }
    if (auto status = derived().layer_norm_parameter_gradients_impl(cache, dy, *gradients); !status) {
        return std::unexpected(status.error());
    }
    return gradients;
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<LayerNormGradients<T>> EngineBase<Derived, Context>::layer_norm_backward(const Tensor<accumulator_t<T>>& cache, const Tensor<T>& gamma, const Tensor<T>& dy) const
    requires supports_layer_norm_backward<T> {
    if (auto status = check_layer_norm<true>(dy, cache, &gamma); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = dy.layout_.shape();
    auto dx = allocate<T>(shape);
    if (!dx) {
        return std::unexpected(dx.error());
    }
    auto dparams = allocate_layer_norm_gradients<T>(gamma.layout_.shape(), shape.empty());
    if (!dparams) {
        return std::unexpected(dparams.error());
    }
    LayerNormGradients<T> gradients{std::move(*dx), std::move(*dparams)};
    if (!shape.empty()) {
        if (auto status = derived().layer_norm_backward_impl(cache, gamma, dy, gradients); !status) {
            return std::unexpected(status.error());
        }
    }
    return gradients;
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<accumulator_t<T>> EngineBase<Derived, Context>::negative_log_softmax_sum(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const
    requires supports_negative_log_softmax_sum<T, Target> {
    if (auto status = check_class_layout(input, target, divisor); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = check_kernel_size(input.layout_.shape()); !status) {
        return std::unexpected(status.error());
    }
    return derived().negative_log_softmax_sum_impl(input, target, divisor);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::normalized_exp_difference(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const
    requires supports_normalized_exp_difference<T, Target> {
    if (auto status = check_class_layout(input, target, divisor); !status) {
        return std::unexpected(status.error());
    }
    // CPU 在分配前检查工作区和标签，设备后端可在计算内核中校验标签。
    if constexpr (requires { derived().check_exp_difference_input(input, target); }) {
        if (auto status = derived().check_exp_difference_input(input, target); !status) {
            return std::unexpected(status.error());
        }
    }
    return compute_matrix<T>(input.layout_.shape(), [&](Tensor<T>& output) {
        return derived().normalized_exp_difference_impl(input, target, divisor, output);
    });
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T, TrainingTarget<T> Target>
EngineResult<ClassificationBatch<T>> EngineBase<Derived, Context>::log_softmax_batch(const Tensor<T>& input, const Tensor<Target>& target, std::size_t divisor) const
    requires supports_log_softmax_batch<T, Target> {
    if (auto status = check_class_layout(input, target, divisor); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = input.layout_.shape();
    if (auto status = check_kernel_size(shape); !status) {
        return std::unexpected(status.error());
    }
    auto gradient = allocate<T>(shape);
    if (!gradient) {
        return std::unexpected(gradient.error());
    }
    ClassificationBatch<T> batch{{}, 0, std::move(*gradient)};
    if (auto status = derived().log_softmax_batch_impl(input, target, divisor, batch); !status) {
        return std::unexpected(status.error());
    }
    return batch;
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<accumulator_t<T>> EngineBase<Derived, Context>::squared_distance(const Tensor<T>& a, const Tensor<T>& b, std::size_t divisor) const
    requires supports_squared_distance<T> {
    if (auto status = check_matrix_pair(a, b); !status) {
        return std::unexpected(status.error());
    }
    if (divisor == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    if (a.layout_.shape().empty()) {
        return accumulator_t<T>{};
    }
    if (auto status = check_kernel_size(a.layout_.shape()); !status) {
        return std::unexpected(status.error());
    }
    return derived().squared_distance_impl(a, b, divisor);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::scaled_difference(const Tensor<T>& a, const Tensor<T>& b, accumulator_t<T> scale) const
    requires supports_scaled_difference<T> {
    if (auto status = check_matrix_pair(a, b); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<T>(a.layout_.shape(), [&](Tensor<T>& output) {
        return derived().scaled_difference_impl(a, b, scale, output);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::zero_inplace(Tensor<T>& dst) const requires supports_storage<T> {
    if (auto status = check_access(dst.storage_); !status) {
        return status;
    }
    if (!dst.layout_.is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    if (dst.layout_.shape().empty()) {
        return {};
    }
    return derived().zero_impl(dst);
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<void> EngineBase<Derived, Context>::add_inplace(Tensor<T>& dst, const Tensor<T>& src) const requires supports_add<T> {
    if (auto status = check_inplace(dst, src); !status || dst.layout_.shape().empty()) {
        return status;
    }
    return derived().add_inplace_impl(dst, src);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<void> EngineBase<Derived, Context>::add_scaled_inplace(Tensor<T>& dst, const Tensor<T>& src, accumulator_t<T> alpha) const requires supports_add_scaled<T> {
    if (auto status = check_inplace(dst, src); !status || dst.layout_.shape().empty()) {
        return status;
    }
    return derived().add_scaled_inplace_impl(dst, src, alpha);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<void> EngineBase<Derived, Context>::adamw_inplace(Tensor<T>& value, const Tensor<T>& gradient, AdamWMoments<T>& moments, const AdamWUpdate<accumulator_t<T>>& update) const requires supports_adamw<T> {
    if (!valid_adamw_update(update)) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (auto status = check_disjoint(value, gradient); !status) {
        return status;
    }
    if (auto status = check_disjoint(moments.first, moments.second); !status) {
        return status;
    }
    const auto& shape = value.layout_.shape();
    if (shape != gradient.layout_.shape() || shape != moments.first.layout_.shape() || shape != moments.second.layout_.shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (auto status = check_kernel_size(shape); !status || shape.empty()) {
        return status;
    }
    if constexpr (std::same_as<T, accumulator_t<T>>) {
        for (const auto* state : {&moments.first, &moments.second}) {
            if (auto status = check_disjoint(*state, value); !status) {
                return status;
            }
            if (auto status = check_disjoint(*state, gradient); !status) {
                return status;
            }
        }
    }
    return derived().adamw_inplace_impl(value, gradient, moments, update);
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<AdamWPlan<T>> EngineBase<Derived, Context>::prepare_adamw(std::span<const AdamWBinding<T>> bindings, bool fuse_parameters) const requires supports_adamw<T> {
    auto plan = AdamWOperations::prepare(derived(), bindings);
    if constexpr (supports_adamw_fusion<T>) {
        if (plan && fuse_parameters && plan->size() > 1) {
            if (auto status = derived().prepare_adamw_impl(*plan); !status) {
                return std::unexpected(status.error());
            }
        }
    }
    return plan;
}

template<typename Derived, DeviceContext Context>
template<TrainingValue T>
EngineResult<void> EngineBase<Derived, Context>::adamw_multi_inplace(AdamWPlan<T>& plan, std::span<const Tensor<std::type_identity_t<T>>> gradients, const AdamWUpdate<accumulator_t<T>>& update) const requires supports_adamw<T> {
    if (!valid_adamw_update(update)) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (auto status = AdamWOperations::validate(derived(), plan, gradients); !status) {
        return status;
    }
    if constexpr (supports_adamw_fusion<T>) {
        if (plan.fused()) {
            return derived().adamw_multi_inplace_impl(plan, gradients, update);
        }
    }
    return AdamWOperations::apply(derived(), plan, gradients, update);
}

template<typename Derived, DeviceContext Context>
template<typename T, typename Transform>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::transform_view(const Tensor<T>& input, Transform transform) const {
    if (auto status = check_access(input.storage_); !status) {
        return std::unexpected(status.error());
    }
    auto layout = transform(input.layout_);
    if (!layout) {
        return std::unexpected(translate(layout.error()));
    }
    return make_tensor(input.storage_, std::move(*layout));
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::reshape_view(const Tensor<T>& input, const Shape& target) const requires supports_storage<T> {
    return transform_view(input, [&target](const TensorLayout& layout) {
        return layout.reshape_view(target);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::transpose_view(const Tensor<T>& input) const requires supports_storage<T> {
    return transform_view(input, [](const TensorLayout& layout) { return layout.transpose(); });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::permute_view(const Tensor<T>& input, std::span<const std::size_t> axes) const requires supports_storage<T> {
    return transform_view(input, [axes](const TensorLayout& layout) { return layout.permute(axes); });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::permute_view(const Tensor<T>& input, std::initializer_list<std::size_t> axes) const requires supports_storage<T> {
    return permute_view(input, std::span<const std::size_t>{axes});
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::slice_view(const Tensor<T>& input, std::size_t axis, std::size_t start, std::size_t count, std::ptrdiff_t step) const requires supports_storage<T> {
    return transform_view(input, [axis, start, count, step](const TensorLayout& layout) {
        return layout.slice(axis, start, count, step);
    });
}

template<typename Derived, DeviceContext Context>
template<typename T>
EngineResult<Tensor<T>> EngineBase<Derived, Context>::broadcast_view(const Tensor<T>& input, const Shape& target) const requires supports_storage<T> {
    return transform_view(input, [&target](const TensorLayout& layout) {
        return layout.broadcast_to(target);
    });
}

} // namespace neuralforge::detail
