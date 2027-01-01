#include <neuralforge/nn/lm_head.h>

#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include <neuralforge/core/f16.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/nn/initializer.h>

#include "lm_head_checks.h"

namespace {

using namespace lm_head_test;
using neuralforge::CpuEngine;

void test_initialization(const CpuEngine& cpu) {
    using Head = LMHead<double>;
    std::mt19937_64 rng{42}, reference{42};
    reject(Head::create(cpu, 0, 3, rng), EngineErrorCode::invalid_argument);
    reject(Head::create(cpu, 5, 0, rng), EngineErrorCode::invalid_argument);
    reject(Head::create(cpu, std::numeric_limits<std::size_t>::max(), 3, rng), EngineErrorCode::size_overflow);
    check(rng == reference, "invalid dimensions leave RNG untouched");
    const auto head = take(Head::create(cpu, 5, 3, rng));
    const auto expected = take(neuralforge::initialize<double>(cpu, shape({5, 3}), neuralforge::Normal{0., 0.02}, reference));
    const auto params = take(head.make_parameters(cpu));
    static_assert(params.size() == 1);
    check(head.vocab_size() == 5 && head.embed_dim() == 3 && rng == reference &&
          read(cpu, head.weight()) == read(cpu, expected), "LMHead normal initialization");
    reject(cpu.check_disjoint(head.weight(), params[0].value()), EngineErrorCode::overlapping_write);
    check(read(cpu, params[0].grad()) == std::vector<double>(15), "untied head has one zeroed weight gradient");
}

} // namespace

int main() {
    const auto cpu = take(CpuEngine::create(4));
    test_projection<double>(cpu);
    test_projection<float>(cpu);
    test_projection<neuralforge::f16>(cpu);
    test_tied_update(cpu);
    test_validation(cpu, take(CpuEngine::create()));
    test_initialization(cpu);
}
