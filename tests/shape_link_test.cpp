#include <neuralforge/core/shape.h>

#include <cstdlib>
#include <utility>

namespace shape_test {

// Link a second translation unit using the public definitions to catch ODR regressions.
neuralforge::Shape from_other_translation_unit() {
    auto result = neuralforge::Shape::create({2, 3});
    if (!result) {
        std::abort();
    }
    neuralforge::Shape output;
    swap(output, *result);
    return output;
}

} // namespace shape_test
