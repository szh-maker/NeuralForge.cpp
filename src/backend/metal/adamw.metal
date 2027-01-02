#include "metal_common.h"

struct AdamWCoefficients {
    float beta1;
    float beta2;
    float correction1;
    float sqrt_correction2;
    float learning_rate;
    float epsilon;
    float decay_factor;
};

enum class AdamWFormula { standard, precomputed, memory };

template<AdamWFormula Formula, typename T>
inline void adamw_update(
    device T& value, T g, device T& first, device T& second, constant AdamWCoefficients& params, float decay
) {
    if (Formula == AdamWFormula::memory) {
        // Keep the same four loads and three stores, with a dependency across successive steps.
        const T old_value = value;
        const T old_first = first;
        const T old_second = second;
        value = old_first;
        first = old_second;
        second = old_value + g;
        return;
    }
    const T mean = params.beta1 * first + (1.0f - params.beta1) * g;
    const T variance = params.beta2 * second + ((1.0f - params.beta2) * g) * g;
    first = mean;
    second = variance;
    if (Formula == AdamWFormula::precomputed) {
        // The host supplies alpha and scaled epsilon in the existing coefficient slots.
        value = value * decay - params.learning_rate * (mean / (sqrt(variance) + params.epsilon));
        return;
    }
    // Taking roots separately avoids overflow in the corrected second moment.
    const T denominator = sqrt(variance) / params.sqrt_correction2 + params.epsilon;
    value = value * decay - params.learning_rate * ((mean / params.correction1) / denominator);
}

#if defined(NEURALFORGE_ADAMW_MULTI)
// Tier 2 argument buffers contain GPU addresses of the first element of each slice.
struct AdamWStateBinding {
    device float* value;
    device float* first;
    device float* second;
    uint count;
    uint decay;
};

struct AdamWGradientBinding {
    device const float* gradient;
};

static_assert(sizeof(AdamWStateBinding) == 32 && sizeof(AdamWGradientBinding) == 8, "AdamW argument buffer layout");

kernel void adamw_multi_f32(
    device const AdamWStateBinding* states [[buffer(0)]],
    device const AdamWGradientBinding* gradients [[buffer(1)]],
    device const uint2* blocks [[buffer(2)]],
    constant AdamWCoefficients& params [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint2 block = blocks[group];
    device const AdamWStateBinding& state = states[block.x];
    const uint index = block.y + lane;
    if (index < state.count) {
        adamw_update<AdamWFormula::standard>(state.value[index], gradients[block.x].gradient[index],
                                            state.first[index], state.second[index], params,
                                            state.decay ? params.decay_factor : 1.0f);
    }
}
#else
struct AdamWParams {
    ulong value_offset;
    ulong gradient_offset;
    ulong first_offset;
    ulong second_offset;
    uint count;
    uint slots[3];
    AdamWCoefficients coefficients;
};

template<AdamWFormula Formula = AdamWFormula::standard>
inline void adamw_element(
    device float* value, device const float* gradient, device float* first, device float* second,
    constant AdamWParams& params, uint index
) {
    if (index < params.count) {
        adamw_update<Formula>(value[params.value_offset + index], gradient[params.gradient_offset + index],
                              first[params.first_offset + index], second[params.second_offset + index],
                              params.coefficients, params.coefficients.decay_factor);
    }
}

// All four slices start at a multiple of four floats. Never load a partial vector.
template<AdamWFormula Formula = AdamWFormula::standard>
[[clang::always_inline]] inline void adamw_float4_element(
    device float* value, device const float* gradient, device float* first, device float* second,
    constant AdamWParams& params, uint index
) {
    const ulong start = ulong(index) * 4;
    if (start >= params.count) {
        return;
    }
    if (params.count - start < 4) {
        for (uint i = uint(start); i < params.count; ++i) {
            adamw_element<Formula>(value, gradient, first, second, params, i);
        }
        return;
    }
    adamw_update<Formula>(*reinterpret_cast<device float4*>(value + params.value_offset + start),
                          *reinterpret_cast<device const float4*>(gradient + params.gradient_offset + start),
                          *reinterpret_cast<device float4*>(first + params.first_offset + start),
                          *reinterpret_cast<device float4*>(second + params.second_offset + start),
                          params.coefficients, params.coefficients.decay_factor);
}

kernel void adamw_f32(
    device const float* gradient [[buffer(0)]],
    device float* first [[buffer(1)]],
    device float* value [[buffer(2)]],
    constant AdamWParams& params [[buffer(3)]],
    device float* second [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    adamw_element(value, gradient, first, second, params, index);
}

kernel void adamw_float4_f32(
    device const float* gradient [[buffer(0)]],
    device float* first [[buffer(1)]],
    device float* value [[buffer(2)]],
    constant AdamWParams& params [[buffer(3)]],
    device float* second [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    adamw_float4_element(value, gradient, first, second, params, index);
}

#if defined(NEURALFORGE_ADAMW_BENCHMARK)
kernel void adamw_precomputed_f32(
    device const float* gradient [[buffer(0)]],
    device float* first [[buffer(1)]],
    device float* value [[buffer(2)]],
    constant AdamWParams& params [[buffer(3)]],
    device float* second [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    adamw_element<AdamWFormula::precomputed>(value, gradient, first, second, params, index);
}

kernel void adamw_precomputed_float4_f32(
    device const float* gradient [[buffer(0)]],
    device float* first [[buffer(1)]],
    device float* value [[buffer(2)]],
    constant AdamWParams& params [[buffer(3)]],
    device float* second [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    adamw_float4_element<AdamWFormula::precomputed>(value, gradient, first, second, params, index);
}

kernel void adamw_memory_f32(
    device const float* gradient [[buffer(0)]],
    device float* first [[buffer(1)]],
    device float* value [[buffer(2)]],
    constant AdamWParams& params [[buffer(3)]],
    device float* second [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    adamw_element<AdamWFormula::memory>(value, gradient, first, second, params, index);
}

kernel void adamw_memory_float4_f32(
    device const float* gradient [[buffer(0)]],
    device float* first [[buffer(1)]],
    device float* value [[buffer(2)]],
    constant AdamWParams& params [[buffer(3)]],
    device float* second [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    adamw_float4_element<AdamWFormula::memory>(value, gradient, first, second, params, index);
}
#endif

// Disjoint slices may share an allocation. Bind each allocation only once at the kernel boundary.
inline void adamw_shared_element(
    device float* value, device float* a, device float* b, constant AdamWParams& params, uint index
) {
    device float* buffers[3] = {value, a, b};
    adamw_element(value, buffers[params.slots[0]], buffers[params.slots[1]], buffers[params.slots[2]], params, index);
}

kernel void adamw_three_f32(
    device float* a [[buffer(0)]], device float* b [[buffer(1)]],
    device float* value [[buffer(2)]],
    constant AdamWParams& params [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    adamw_shared_element(value, a, b, params, index);
}

kernel void adamw_two_f32(device float* a [[buffer(0)]], device float* value [[buffer(2)]], constant AdamWParams& params [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    adamw_shared_element(value, a, value, params, index);
}

kernel void adamw_one_f32(device float* value [[buffer(2)]], constant AdamWParams& params [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    adamw_element(value, value, value, value, params, index);
}
#endif
