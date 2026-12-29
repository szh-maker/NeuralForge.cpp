#include "metal_common.h"

struct HeadLayoutParams {
    uint heads;
    uint tokens;
    uint width;
    uint rows;
    uint q_offset;
    uint k_offset;
    uint v_offset;
};

// Consecutive output rows enumerate (batch, token, head). Inputs store (batch, head, token).
inline uint head_source_index(constant HeadLayoutParams& params, uint2 position) {
    const uint token = position.y / params.heads;
    const uint head = position.y % params.heads;
    const uint batch = token / params.tokens;
    return ((batch * params.heads + head) * params.tokens + token % params.tokens) * params.width + position.x;
}

kernel void merge_heads_f32(device const float* input [[buffer(0)]], device float* output [[buffer(2)]], constant HeadLayoutParams& params [[buffer(3)]], uint2 position [[thread_position_in_grid]]) {
    if (position.x < params.width && position.y < params.rows) {
        output[position.y * params.width + position.x] = input[params.q_offset + head_source_index(params, position)];
    }
}

kernel void pack_qkv_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant HeadLayoutParams& params [[buffer(3)]],
    device const float* v [[buffer(4)]],
    uint2 position [[thread_position_in_grid]]
) {
    if (position.x < params.width && position.y < params.rows) {
        const uint src = head_source_index(params, position);
        const uint dst = position.y * 3 * params.width + position.x;
        output[dst] = q[params.q_offset + src];
        output[dst + params.width] = k[params.k_offset + src];
        output[dst + 2 * params.width] = v[params.v_offset + src];
    }
}
