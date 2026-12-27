#include <neuralforge/engine/engine.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <type_traits>
#include <utility>

#include <neuralforge/backend/cpu/cpu_context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/data/batch.h>
#include <neuralforge/data/shuffle.h>
#include <neuralforge/data/split.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_base.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/gpu_engine.h>
#include <neuralforge/engine/storage.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/metrics/accuracy.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/parameter.h>
#include <neuralforge/optim/sgd.h>

namespace {

using neuralforge::CpuEngine;
using neuralforge::Engine;
using neuralforge::EngineErrorCode;
using neuralforge::EngineResult;
using neuralforge::GpuEngine;
using neuralforge::Storage;
using neuralforge::Tensor;
using neuralforge::detail::CpuContext;
using neuralforge::detail::EngineBase;

struct UnsupportedValue {};
struct MissingBackend final : EngineBase<MissingBackend, CpuContext> {};

// 仅做接口检测，提供读写声明的后端不会自动获得矩阵运算能力。
struct UnregisteredContext {
    neuralforge::DeviceInfo device() const noexcept;
};

template<typename Context>
struct TransferOnly final : EngineBase<TransferOnly<Context>, Context> {
    template<typename T>
    static EngineResult<Storage<T>> allocate_impl(const std::shared_ptr<Context>& owner, std::size_t count);
    static EngineResult<void> zero_impl(Tensor<float>& dst);
    static EngineResult<void> read_impl(const Tensor<float>& input, std::span<float> dst);
    static EngineResult<void> write_impl(Tensor<float>& output, std::span<const float> src);
};

template<typename E>
concept HasMatmul = requires(const E& engine, const Tensor<float>& tensor) {
    { engine.matmul(tensor, tensor) } -> std::same_as<EngineResult<Tensor<float>>>;
};

template<typename E, typename T>
concept HasColumnBias = requires(const E& engine, const Tensor<T>& input) {
    { engine.add_column_bias(input, input) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept HasSumColumns = requires(const E& engine, const Tensor<T>& input) {
    { engine.sum_columns(input) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept HasWherePositive = requires(const E& engine, const Tensor<T>& input) {
    { engine.where_positive(input, input) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept HasNormalizedExpColumns = requires(const E& engine, const Tensor<T>& input) {
    { engine.normalized_exp_columns(input) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept HasNormalizedExpColumnsBackward = requires(const E& engine, const Tensor<T>& input) {
    { engine.normalized_exp_columns_backward(input, input) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept HasSquaredDistance = requires(const E& engine, const Tensor<T>& input) {
    { engine.squared_distance(input, input) } -> std::same_as<EngineResult<neuralforge::accumulator_t<T>>>;
};

template<typename E, typename T>
concept HasScaledDifference = requires(const E& engine, const Tensor<T>& input, neuralforge::accumulator_t<T> scale) {
    { engine.scaled_difference(input, input, scale) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept HasAddInplace = requires(const E& engine, Tensor<T>& dst, const Tensor<T>& src) {
    { engine.add_inplace(dst, src) } -> std::same_as<EngineResult<void>>;
};

template<typename E, typename T>
concept HasAddScaledInplace = requires(const E& engine, Tensor<T>& dst, const Tensor<T>& src, neuralforge::accumulator_t<T> alpha) {
    { engine.add_scaled_inplace(dst, src, alpha) } -> std::same_as<EngineResult<void>>;
};

static_assert(std::derived_from<CpuEngine, EngineBase<CpuEngine, CpuContext>>);
static_assert(std::is_final_v<CpuEngine> && !std::is_polymorphic_v<CpuEngine>);
static_assert(std::copyable<CpuEngine> && std::movable<CpuEngine>);
static_assert(Engine<CpuEngine, float> && Engine<CpuEngine, neuralforge::f16>);
static_assert(Engine<CpuEngine, int> && Engine<CpuEngine, bool>);
static_assert(!Engine<CpuEngine, const float> && !Engine<CpuEngine, volatile float>);
static_assert(!Engine<CpuEngine, UnsupportedValue>);
static_assert(!Engine<CpuEngine, void> && !Engine<CpuEngine&, int>);
static_assert(!Engine<MissingBackend, float>);
static_assert(Engine<TransferOnly<CpuContext>, float> && !Engine<TransferOnly<CpuContext>, int>);
static_assert(!Engine<TransferOnly<UnregisteredContext>, float>);
static_assert(HasMatmul<CpuEngine> && !HasMatmul<TransferOnly<CpuContext>>);
static_assert(HasColumnBias<CpuEngine, float> && !HasColumnBias<TransferOnly<CpuContext>, float>);
static_assert(HasSumColumns<CpuEngine, float> && !HasSumColumns<TransferOnly<CpuContext>, float>);
static_assert(HasColumnBias<CpuEngine, neuralforge::f16> && HasSumColumns<CpuEngine, neuralforge::f16>);
static_assert(HasWherePositive<CpuEngine, float> && !HasWherePositive<TransferOnly<CpuContext>, float>);
static_assert(HasNormalizedExpColumns<CpuEngine, float> && !HasNormalizedExpColumns<TransferOnly<CpuContext>, float>);
static_assert(HasNormalizedExpColumnsBackward<CpuEngine, float> && !HasNormalizedExpColumnsBackward<TransferOnly<CpuContext>, float>);
static_assert(HasSquaredDistance<CpuEngine, neuralforge::f16> && !HasSquaredDistance<TransferOnly<CpuContext>, float>);
static_assert(HasScaledDifference<CpuEngine, neuralforge::f16> && !HasScaledDifference<TransferOnly<CpuContext>, float>);
static_assert(!HasWherePositive<CpuEngine, int> && !HasNormalizedExpColumns<CpuEngine, int> && !HasNormalizedExpColumnsBackward<CpuEngine, int>);
static_assert(!HasSquaredDistance<CpuEngine, int> && !HasScaledDifference<CpuEngine, int>);
static_assert(HasAddInplace<CpuEngine, int> && !HasAddScaledInplace<CpuEngine, int>);
static_assert(HasAddScaledInplace<CpuEngine, float> && HasAddScaledInplace<CpuEngine, double>);
static_assert(HasAddScaledInplace<CpuEngine, neuralforge::f16>);
static_assert(!HasAddInplace<TransferOnly<CpuContext>, float> && !HasAddScaledInplace<TransferOnly<CpuContext>, float>);

// 直接探测公开算法，确保缺失的算子在重载决议阶段就能被识别。
struct ForwardOnly {
    EngineResult<Tensor<float>> matmul(const Tensor<float>& a, const Tensor<float>& b) const;
    EngineResult<Tensor<float>> add_column_bias(const Tensor<float>& input, const Tensor<float>& bias) const;
};

template<typename E, typename T>
concept HasLinearForward = requires(const E& engine, const neuralforge::Linear<T>& layer, const Tensor<T>& x) {
    layer.forward(engine, x);
};

template<typename E, typename T>
concept HasLinearBackward = requires(const E& engine, const neuralforge::Linear<T>& layer, const Tensor<T>& x) {
    layer.backward(engine, x, x);
};

template<typename E, typename T>
concept HasTrainingPass = requires(const E& engine, const neuralforge::Sequential<T>& model, const Tensor<T>& x) {
    model.forward_train(engine, x);
};

template<typename E, typename T>
concept HasStep = requires(const E& engine, const neuralforge::SGD<T>& optimizer, neuralforge::Parameter<T>& p) {
    optimizer.step(engine, p);
};

template<typename E, typename T, typename Target>
concept HasCrossEntropy = requires(const E& engine, const Tensor<T>& x, const Tensor<Target>& y) {
    { neuralforge::CrossEntropyLoss<T>{}.forward(engine, x, y) } -> std::same_as<EngineResult<neuralforge::accumulator_t<T>>>;
    { neuralforge::CrossEntropyLoss<T>{}.backward(engine, x, y) } -> std::same_as<EngineResult<Tensor<T>>>;
    { neuralforge::CrossEntropyLoss<T>{}.forward_backward(engine, x, y) } -> std::same_as<EngineResult<neuralforge::ClassificationBatch<T>>>;
};

template<typename E, typename T>
concept HasArgmax = requires(const E& engine, const Tensor<T>& x) {
    { engine.argmax_columns(x) } -> std::same_as<EngineResult<Tensor<std::size_t>>>;
};

template<typename E, typename T, typename Target>
concept HasConfusionMatrix = requires(const E& engine, const Tensor<T>& x, const Tensor<Target>& y) {
    { engine.confusion_matrix(x, y) } -> std::same_as<EngineResult<Tensor<std::size_t>>>;
};

template<typename E, typename T, typename Target>
concept HasAccuracy = requires(const E& engine, const Tensor<T>& x, const Tensor<Target>& y) {
    { neuralforge::Accuracy<T>{}.forward(engine, x, y) } -> std::same_as<EngineResult<double>>;
    { neuralforge::Accuracy<T>{}.update(engine, x, y) } -> std::same_as<EngineResult<void>>;
};

using Dataset = neuralforge::TensorDataset<float, int>;
using Callback = EngineResult<void>(const Tensor<float>&, const Tensor<int>&);

template<typename E>
concept HasGather = requires(const E& engine, const Dataset& data) {
    { data.gather(engine, {}) } -> std::same_as<EngineResult<Dataset>>;
};

template<typename E>
concept HasShuffle = requires(const E& engine, const Dataset& data, std::mt19937_64& rng, Callback& fn) {
    { neuralforge::for_each_shuffled_batch(engine, data, 1, rng, fn) } -> std::same_as<EngineResult<void>>;
};

template<typename E>
concept HasSplit = requires(const E& engine, const Dataset& data, std::mt19937_64& rng) {
    { neuralforge::train_test_split(engine, data, 1, rng) } -> std::same_as<EngineResult<std::pair<Dataset, Dataset>>>;
};

static_assert(HasLinearForward<CpuEngine, double> && HasLinearForward<GpuEngine, float>);
static_assert(HasLinearForward<ForwardOnly, float> && !HasLinearBackward<ForwardOnly, float>);
static_assert(!HasLinearForward<GpuEngine, double> && !HasLinearForward<TransferOnly<CpuContext>, float>);
static_assert(HasTrainingPass<GpuEngine, float> && !HasTrainingPass<GpuEngine, double>);
static_assert(HasStep<GpuEngine, float> && !HasStep<GpuEngine, double>);
static_assert(HasCrossEntropy<CpuEngine, float, int> && HasCrossEntropy<CpuEngine, float, float>);
static_assert(HasCrossEntropy<CpuEngine, double, double> && HasCrossEntropy<CpuEngine, neuralforge::f16, int>);
static_assert(HasCrossEntropy<GpuEngine, float, int> && HasCrossEntropy<GpuEngine, float, float>);
static_assert(!HasCrossEntropy<GpuEngine, double, int> && !HasCrossEntropy<GpuEngine, neuralforge::f16, int>);
static_assert(!HasCrossEntropy<GpuEngine, float, bool> && !HasCrossEntropy<TransferOnly<CpuContext>, float, float>);
static_assert(HasArgmax<CpuEngine, double> && HasArgmax<GpuEngine, float> && !HasArgmax<TransferOnly<CpuContext>, float>);
static_assert(!HasArgmax<GpuEngine, double> && !HasArgmax<GpuEngine, neuralforge::f16> && !HasArgmax<GpuEngine, int>);
static_assert(HasConfusionMatrix<CpuEngine, double, int> && HasConfusionMatrix<CpuEngine, neuralforge::f16, neuralforge::f16>);
static_assert(HasConfusionMatrix<GpuEngine, float, int> && HasConfusionMatrix<GpuEngine, float, float>);
static_assert(!HasConfusionMatrix<TransferOnly<CpuContext>, float, float>);
static_assert(HasAccuracy<CpuEngine, double, int> && HasAccuracy<CpuEngine, neuralforge::f16, neuralforge::f16>);
static_assert(HasAccuracy<GpuEngine, float, int> && HasAccuracy<GpuEngine, float, float>);
static_assert(!HasAccuracy<GpuEngine, double, int> && !HasAccuracy<GpuEngine, neuralforge::f16, int>);
static_assert(!HasAccuracy<GpuEngine, float, bool> && !HasAccuracy<TransferOnly<CpuContext>, float, float>);
static_assert(HasGather<CpuEngine> && HasGather<GpuEngine> && !HasGather<TransferOnly<CpuContext>>);
static_assert(HasShuffle<CpuEngine> && HasShuffle<GpuEngine> && !HasShuffle<TransferOnly<CpuContext>>);
static_assert(HasSplit<CpuEngine> && HasSplit<GpuEngine> && !HasSplit<TransferOnly<CpuContext>>);
static_assert(requires(const GpuEngine& engine, const Dataset& data, Callback& fn) {
    data.subset(engine, 0, 1);
    neuralforge::for_each_batch(engine, data, 1, fn);
});
static_assert(requires(const TransferOnly<CpuContext>& engine, const neuralforge::Shape& shape) {
    neuralforge::initialize<float>(engine, shape, neuralforge::Zeros{});
});

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template<Engine<int> E>
void clear_row(const E& engine, Tensor<int>& row) {
    check(engine.valid() && engine.device() == row.device(), "query the engine through its contract");
    const auto zeros = engine.template zeros<int>(row.layout().shape());
    std::array<int, 2> values{7, 8};
    check(zeros && engine.read(*zeros, values) && values == std::array{0, 0}, "read a zero tensor");
    check(engine.write(row, values).has_value(), "write the second row through the engine contract");
}

void test_empty_inplace(const CpuEngine& cpu, const CpuEngine& other) {
    const auto shape = neuralforge::Shape::create({2, 0});
    check(shape.has_value(), "create empty shape");
    auto dst = cpu.zeros<float>(*shape);
    const auto foreign = other.zeros<float>(*shape);
    check(dst && foreign, "create empty tensors");
    check(cpu.add_inplace(*dst, *dst) && cpu.add_scaled_inplace(*dst, *dst, 2.f), "empty updates succeed");
    const auto transposed = cpu.transpose_view(*dst);
    check(transposed.has_value(), "transpose empty matrix");
    const auto mismatch = cpu.add_inplace(*dst, *transposed);
    const auto rejected = cpu.add_scaled_inplace(*dst, *foreign, 2.f);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch, "empty update checks shape");
    check(!rejected && rejected.error().code == EngineErrorCode::device_mismatch, "empty scaled update checks context");
}

void test_reduction_validation(const CpuEngine& cpu, const CpuEngine& other) {
    const auto shape = neuralforge::Shape::create({0, 2});
    check(shape.has_value(), "create a matrix shape with zero rows");
    const auto input = cpu.zeros<float>(*shape);
    const auto foreign = other.zeros<float>(*shape);
    check(input && foreign, "allocate zero-row inputs");
    const auto transposed = cpu.transpose_view(*input);
    check(transposed.has_value(), "transpose zero-row input");
    const auto reject = [&](const Tensor<float>& rhs, EngineErrorCode code) {
        const auto distance = cpu.squared_distance(*input, rhs, 0);
        const auto gradient = cpu.normalized_exp_columns_backward(*input, rhs);
        const auto loss = cpu.negative_log_softmax_sum(*input, rhs, 0);
        const auto difference = cpu.normalized_exp_difference(*input, rhs, 0);
        const auto correct = cpu.count_correct(*input, rhs);
        const auto confusion = cpu.confusion_matrix(*input, rhs);
        check(!distance && distance.error().code == code, "validate both operands before the divisor");
        check(!gradient && gradient.error().code == code, "validate both operands before the row count");
        check(!loss && !difference && loss.error().code == code && difference.error().code == code,
              "validate logits and targets before the cross entropy reduction");
        check(!correct && !confusion && correct.error().code == code && confusion.error().code == code,
              "validate scores and targets before counting");
    };
    reject(*foreign, EngineErrorCode::device_mismatch);
    reject(*transposed, EngineErrorCode::shape_mismatch);
    reject(*input, EngineErrorCode::empty_reduction);
}

void test_exp_workspace_overflow(const CpuEngine& cpu) {
    const auto scalar = cpu.zeros<float>(neuralforge::Shape{});
    const auto shape = neuralforge::Shape::create({std::numeric_limits<std::size_t>::max() / sizeof(double) + 1, 1});
    check(scalar && shape, "create an oversized broadcast shape");
    const auto input = cpu.broadcast_view(*scalar, *shape);
    check(input.has_value(), "broadcast a scalar without allocating matrix storage");
    const auto output = cpu.normalized_exp_columns(*input);
    const auto gradient = cpu.normalized_exp_columns_backward(*input, *input);
    check(!output && output.error().code == EngineErrorCode::size_overflow, "check column workspace before output allocation");
    check(!gradient && gradient.error().code == EngineErrorCode::size_overflow, "check column workspace before gradient allocation");
}

} // namespace

int main() {
    const auto cpu = CpuEngine::create();
    const auto shape = neuralforge::Shape::create({2, 2});
    check(cpu && shape, "create an engine and a matrix shape");
    const auto input = cpu->from_host<int>(*shape, std::array{1, 2, 3, 4});
    check(input.has_value(), "import the matrix");
    auto row = cpu->slice_view(*input, 0, 1, 1);
    check(row.has_value(), "create a view with a nonzero offset");
    const auto snapshot = cpu->clone(*row);
    check(snapshot.has_value(), "clone the second row");

    clear_row(*cpu, *row);
    std::array<int, 4> matrix{};
    std::array<int, 2> saved{};
    check(cpu->read(*input, matrix) && matrix == std::array{1, 2, 0, 0}, "view updates only the selected row");
    check(cpu->read(*snapshot, saved) && saved == std::array{3, 4}, "the clone has independent storage");

    auto assigned = CpuEngine::create();
    check(assigned.has_value(), "create a second context");
    test_empty_inplace(*cpu, *assigned);
    test_reduction_validation(*cpu, *assigned);
    test_exp_workspace_overflow(*cpu);
    auto shared = *cpu;
    *assigned = std::move(shared);
    check(!shared.valid() && assigned->read(*snapshot, saved), "move assignment transfers the original context");
    const auto rejected = shared.zeros<int>(*shape);
    check(!rejected && rejected.error().code == neuralforge::EngineErrorCode::invalid_engine,
          "moved-from base rejects allocation");
    std::puts("Engine checks passed");
}
