#include <neuralforge/engine/gpu_engine.h>

#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include <neuralforge/backend/gpu/gpu_context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_base.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace gpu_engine_test {
bool metal_linked() noexcept;
neuralforge::EngineResult<neuralforge::Tensor<float>> make_scalar(neuralforge::DeviceInfo device);
}

namespace {

using neuralforge::BackendKind;
using neuralforge::CpuEngine;
using neuralforge::Engine;
using neuralforge::EngineErrorCode;
using neuralforge::EngineResult;
using neuralforge::GpuEngine;
using neuralforge::Tensor;

template<typename Destination, typename Source, typename T>
concept CanCopy = requires(const Destination& destination, const Source& source, const Tensor<T>& tensor) {
    { destination.copy_from(source, tensor) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept HasMatmul = requires(const E& engine, const Tensor<T>& input) {
    { engine.matmul(input, input) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept HasColumnBias = requires(const E& engine, const Tensor<T>& input) {
    { engine.add_column_bias(input, input) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept HasColumnSum = requires(const E& engine, const Tensor<T>& input) {
    { engine.sum_columns(input) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename T, typename Generator>
concept CanGenerate = requires(const GpuEngine& engine, const neuralforge::Shape& shape, Generator& generator) {
    { engine.generate<T>(shape, generator) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename T>
concept HasAdd = requires(const GpuEngine& engine, Tensor<T>& dst, const Tensor<T>& src) {
    { engine.add_inplace(dst, src) } -> std::same_as<EngineResult<void>>;
};

template<typename T>
concept HasScaledAdd = requires(const GpuEngine& engine, Tensor<T>& dst, const Tensor<T>& src) {
    { engine.add_scaled_inplace(dst, src, 1.f) } -> std::same_as<EngineResult<void>>;
};

template<typename T>
concept HasWherePositive = requires(const GpuEngine& engine, const Tensor<T>& x) {
    { engine.where_positive(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename T>
concept HasSquaredDistance = requires(const GpuEngine& engine, const Tensor<T>& x) {
    { engine.squared_distance(x, x) } -> std::same_as<EngineResult<neuralforge::accumulator_t<T>>>;
};

template<typename T>
concept HasScaledDifference = requires(const GpuEngine& engine, const Tensor<T>& x) {
    { engine.scaled_difference(x, x, 1.f) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename T>
concept HasSoftmax = requires(const GpuEngine& engine, const Tensor<T>& x) {
    { engine.normalized_exp_columns(x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename T>
concept HasSoftmaxBackward = requires(const GpuEngine& engine, const Tensor<T>& x) {
    { engine.normalized_exp_columns_backward(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename T>
concept HasActivationOrLossOp = HasWherePositive<T> || HasSquaredDistance<T> || HasScaledDifference<T> ||
    HasSoftmax<T> || HasSoftmaxBackward<T>;

static_assert(std::derived_from<GpuEngine, neuralforge::detail::EngineBase<GpuEngine, neuralforge::detail::GpuContext>>);
static_assert(std::is_final_v<GpuEngine> && !std::is_polymorphic_v<GpuEngine>);
static_assert(std::copyable<GpuEngine> && !std::default_initializable<GpuEngine>);
static_assert(Engine<GpuEngine, float> && Engine<GpuEngine, neuralforge::f16> && Engine<GpuEngine, int>);
static_assert(!Engine<GpuEngine, bool> && !Engine<GpuEngine, float*>);
static_assert(CanCopy<GpuEngine, CpuEngine, float> && CanCopy<CpuEngine, GpuEngine, float>);
static_assert(CanCopy<GpuEngine, GpuEngine, neuralforge::f16>);
static_assert(!CanCopy<GpuEngine, CpuEngine, bool> && !CanCopy<CpuEngine, GpuEngine, bool>);
static_assert(CanCopy<CpuEngine, CpuEngine, bool> && !CanCopy<GpuEngine, GpuEngine, bool>);
static_assert(HasMatmul<CpuEngine, float> && HasMatmul<GpuEngine, float>);
static_assert(!HasMatmul<GpuEngine, neuralforge::f16> && !HasMatmul<GpuEngine, double> && !HasMatmul<GpuEngine, int>);
static_assert(HasColumnBias<CpuEngine, double> && HasColumnSum<CpuEngine, neuralforge::f16>);
static_assert(HasColumnBias<GpuEngine, float> && HasColumnSum<GpuEngine, float>);
static_assert(!HasColumnBias<GpuEngine, neuralforge::f16> && !HasColumnBias<GpuEngine, double> && !HasColumnBias<GpuEngine, int>);
static_assert(!HasColumnSum<GpuEngine, neuralforge::f16> && !HasColumnSum<GpuEngine, double> && !HasColumnSum<GpuEngine, int>);
static_assert(CanGenerate<float, int()> && CanGenerate<neuralforge::f16, neuralforge::f16()>);
static_assert(!CanGenerate<bool, bool()> && !CanGenerate<float, void()> && !CanGenerate<float, int(int)>);
static_assert(HasAdd<float> && HasScaledAdd<float>);
static_assert(!HasAdd<int> && !HasAdd<double> && !HasAdd<neuralforge::f16>);
static_assert(!HasScaledAdd<int> && !HasScaledAdd<double> && !HasScaledAdd<neuralforge::f16>);
static_assert(HasWherePositive<float> && HasSquaredDistance<float> && HasScaledDifference<float>);
static_assert(HasSoftmax<float> && HasSoftmaxBackward<float>);
static_assert(!HasActivationOrLossOp<int> && !HasActivationOrLossOp<double> && !HasActivationOrLossOp<neuralforge::f16>);

void check_rejected(neuralforge::DeviceInfo device, EngineErrorCode code) {
    const auto engine = GpuEngine::create(device);
    if (engine || engine.error().code != code) {
        std::fprintf(stderr, "Unexpected GPU creation result for backend %d, ordinal %zu\n",
                     static_cast<int>(device.backend), device.ordinal);
        std::exit(EXIT_FAILURE);
    }
    const auto scalar = gpu_engine_test::make_scalar(device);
    if (scalar || scalar.error().code != code) {
        std::fputs("GPU factory result differs across translation units\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

} // namespace

int main() {
#ifdef NEURALFORGE_WITH_METAL
    constexpr bool expect_metal = true;
#else
    constexpr bool expect_metal = false;
#endif
    if (neuralforge::detail::GpuContext::metal_linked() != expect_metal || gpu_engine_test::metal_linked() != expect_metal) {
        std::fputs("GPU consumers disagree on the linked Metal adapter\n", stderr);
        return EXIT_FAILURE;
    }
    check_rejected({}, EngineErrorCode::invalid_device);
    check_rejected({static_cast<BackendKind>(-1), 0}, EngineErrorCode::invalid_device);
    check_rejected({BackendKind::metal, 1}, EngineErrorCode::invalid_device);
    check_rejected({BackendKind::cuda, 0}, EngineErrorCode::backend_unavailable);
#ifndef NEURALFORGE_WITH_METAL
    check_rejected({BackendKind::metal, 0}, EngineErrorCode::backend_unavailable);
#else
    if (const auto engine = GpuEngine::create({BackendKind::metal, 0})) {
        const auto scalar = gpu_engine_test::make_scalar({BackendKind::metal, 0});
        if (!scalar || scalar->device() != engine->device()) {
            std::fputs("The core-only consumer could not allocate a Metal scalar\n", stderr);
            return EXIT_FAILURE;
        }
    }
#endif
    std::puts("GPU engine contract checks passed");
}
