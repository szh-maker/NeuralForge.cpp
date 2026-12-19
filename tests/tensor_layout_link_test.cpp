#include <neuralforge/core/tensor_layout.h>

#include <neuralforge/core/shape.h>

namespace tensor_layout_test {

// A second translation unit catches missing inline definitions during linking.
neuralforge::TensorLayout::Result from_other_translation_unit() {
    auto scalar = neuralforge::TensorLayout::contiguous(neuralforge::Shape{}, 2);
    if (!scalar) {
        return scalar;
    }
    auto permuted = scalar->permute({});
    if (!permuted) {
        return permuted;
    }
    auto broadcast = permuted->broadcast_to(neuralforge::Shape{});
    if (!broadcast) {
        return broadcast;
    }
    return broadcast->reshape_view(neuralforge::Shape{});
}

} // namespace tensor_layout_test
