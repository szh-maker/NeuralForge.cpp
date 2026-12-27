#include "metal_common.h"

struct GatherParams {
    MatrixLayout input;
    int columns;
    uint element_bytes;
};

// Copy the stored bits, including signed zero, NaN payloads and wide integer labels.
template<typename Bits>
inline void copy_element(device const uchar* input, device uchar* output, int src, int dst) {
    reinterpret_cast<device Bits*>(output)[dst] = reinterpret_cast<device const Bits*>(input)[src];
}

kernel void gather_columns(
    device const uchar* input [[buffer(0)]],
    device const ulong* indices [[buffer(1)]],
    device uchar* output [[buffer(2)]],
    constant GatherParams& params [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]
) {
    if (position.x >= uint(params.columns) || position.y >= uint(params.input.rows)) {
        return;
    }
    // The host checked every index against input.cols before allocating the output.
    const int row = int(position.y);
    const int src = matrix_index(params.input, row, int(indices[position.x]));
    const int dst = row * params.columns + int(position.x);
    switch (params.element_bytes) {
    case 1:
        output[dst] = input[src];
        break;
    case 2:
        copy_element<ushort>(input, output, src, dst);
        break;
    case 4:
        copy_element<uint>(input, output, src, dst);
        break;
    case 8:
        copy_element<ulong>(input, output, src, dst);
        break;
    default:
        // Byte offsets can exceed the 32-bit element addressing limit.
        for (uint i = 0; i < params.element_bytes; ++i) {
            output[ulong(dst) * params.element_bytes + i] = input[ulong(src) * params.element_bytes + i];
        }
    }
}
