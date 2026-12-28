#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <source_location>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace attention_test_support {

using neuralforge::EngineErrorCode;
using neuralforge::Shape;
using neuralforge::Tensor;

inline void check(bool ok, const char* message, std::source_location where = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s:%u %s\n", where.file_name(), where.line(), message);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result, std::source_location where = std::source_location::current()) {
    check(result.has_value(), "unexpected operation failure", where);
    return std::move(*result);
}

inline Shape shape(std::initializer_list<std::size_t> dims) {
    return take(Shape::create(dims));
}

template<typename Engine, typename T>
std::vector<T> read(const Engine& engine, const Tensor<T>& tensor) {
    std::vector<T> values(tensor.layout().shape().numel());
    check(engine.read(tensor, values).has_value(), "read tensor");
    return values;
}

} // namespace attention_test_support
