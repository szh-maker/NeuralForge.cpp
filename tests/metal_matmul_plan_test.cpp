#include <backend/metal/matmul_plan.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <optional>

namespace {

using neuralforge::detail::metal::MatmulCapabilities;
using neuralforge::detail::metal::MatmulEpilogue;
using neuralforge::detail::metal::MatmulKernel;
using neuralforge::detail::metal::MatrixLayout;
using neuralforge::detail::metal::MatrixPair;
using neuralforge::detail::metal::select_matmul_plan;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

constexpr MatrixPair inputs(std::int32_t m, std::int32_t k, std::int32_t n) {
    return {{m, k, 0, k, 1}, {k, n, 0, n, 1}};
}

void test_selection() {
    std::size_t calls = 0;
    const auto query = [&](MatmulKernel, MatmulEpilogue) -> std::optional<MatmulCapabilities> {
        ++calls;
        return MatmulCapabilities{32, 256};
    };
    auto mismatch = inputs(16, 16, 16);
    mismatch.right.rows = 15;
    for (const auto& pair : {inputs(0, 16, 16), inputs(16, 0, 16), inputs(16, 16, 0), mismatch}) {
        check(!select_matmul_plan(pair, query, MatmulEpilogue::none, false), "empty or incompatible matrices have no launch");
    }
    check(calls == 0, "empty or incompatible matrices never request a pipeline");
    for (const auto& pair : {inputs(15, 256, 1024), inputs(256, 15, 256), inputs(1024, 256, 15)}) {
        const auto plan = select_matmul_plan(pair, query, MatmulEpilogue::none, false);
        check(plan && plan->kernel == MatmulKernel::naive, "each axis must cover a full tile");
    }
    const auto exact = select_matmul_plan(inputs(16, 16, 16), query, MatmulEpilogue::bias, false);
    check(exact && exact->kernel == MatmulKernel::tiled && exact->epilogue == MatmulEpilogue::bias
          && exact->threads_x == 16 && exact->threads_y == 16 && exact->groups_x == 1 && exact->groups_y == 1 && exact->groups_z == 1,
          "one full tile at the dimension and thread limits");
    const MatrixPair views{{17, 65, 64, 65, -1}, {65, 35, 0, 0, 1}};
    const auto tail = select_matmul_plan(views, query, MatmulEpilogue::bias_relu, false);
    check(tail && tail->kernel == MatmulKernel::tiled && tail->epilogue == MatmulEpilogue::bias_relu
          && tail->tile_cols == 16 && tail->tile_rows == 16 && tail->groups_x == 3 && tail->groups_y == 2,
          "negative strides and broadcast retain tiled execution with partial tiles on all axes");
    const auto shared = select_matmul_plan(inputs(256, 256, 256), query, MatmulEpilogue::none, true);
    check(shared && shared->kernel == MatmulKernel::shared, "shared inputs use a single binding");
    check(!select_matmul_plan(views, query, MatmulEpilogue::bias, true), "reject aliased fusion before querying a pipeline");
    check(calls == 6, "query only the selected pipeline when no fallback is needed");
}

// 按顺序查询候选管线，只有最后一条满足设备要求。
void check_automatic(const MatrixPair& pair, std::initializer_list<MatmulKernel> order, MatmulEpilogue operation = MatmulEpilogue::none, std::optional<MatmulCapabilities> unavailable = std::nullopt) {
    auto next = order.begin();
    std::optional<MatmulKernel> supported;
    const auto query = [&](MatmulKernel kernel, MatmulEpilogue epilogue) -> std::optional<MatmulCapabilities> {
        check(next != order.end() && kernel == *next && epilogue == operation, "automatic pipeline order and epilogue");
        if (++next == order.end()) {
            supported = kernel;
            return MatmulCapabilities{32, 256};
        }
        return unavailable;
    };
    const auto plan = select_matmul_plan(pair, query, operation, false);
    check(plan && plan->kernel == supported && plan->epilogue == operation, "select the first supported pipeline");
}

void check_linear(const MatrixPair& forward, MatmulKernel bias, MatmulKernel plain_or_relu, MatmulKernel dx_kernel = MatmulKernel::simdgroup) {
    const auto m = forward.left.rows;
    const auto k = forward.left.cols;
    const auto n = forward.right.cols;
    // dX = Wᵀ × dY，dW = dY × Xᵀ。两侧均可带存储偏移。
    const MatrixPair dx{{k, m, 3, 1, k}, {m, n, 5, n, 1}};
    const MatrixPair dw{{m, n, 3, n, 1}, {n, k, 5, 1, n}};
    check_automatic(forward, {plain_or_relu});
    check_automatic(forward, {bias}, MatmulEpilogue::bias);
    check_automatic(forward, {plain_or_relu}, MatmulEpilogue::bias_relu);
    check_automatic(dx, {dx_kernel});
    check_automatic(dw, {MatmulKernel::simdgroup});
}

void test_automatic_selection() {
    using enum MatmulKernel;
    using enum MatmulEpilogue;
    // 只有单独加偏置时，恰好 8 个输出块就启用寄存器分块。
    for (const auto operation : {none, bias, bias_relu}) {
        check_automatic(inputs(256, 15, 256), {naive}, operation);
        check_automatic(inputs(32, 16, 224), {tiled}, operation);
        check_automatic(inputs(32, 16, 225), {operation == bias ? register_tiled : tiled}, operation);
        check_automatic(inputs(65, 16, 65), {register_tiled}, operation);
        check_automatic(inputs(32, 16, 992), {register_tiled}, operation);
        check_automatic(inputs(32, 16, 993), {simdgroup}, operation);
    }
    check_linear(inputs(128, 784, 32), tiled, tiled, tiled);
    check_linear(inputs(128, 784, 64), register_tiled, tiled);
    check_linear(inputs(128, 784, 128), register_tiled, register_tiled);
    check_linear(inputs(128, 784, 256), simdgroup, simdgroup);
    check_linear(inputs(128, 784, 512), simdgroup, simdgroup);
    check_linear(inputs(512, 768, 3072), simdgroup, simdgroup);
    check_automatic(inputs(64, 64, 64), {tiled});
    check_automatic(inputs(128, 128, 128), {register_tiled});
    check_automatic(inputs(192, 192, 192), {simdgroup});
    for (const auto side : {256, 512, 1024, 2048}) {
        check_linear(inputs(side, side, side), simdgroup, simdgroup);
    }
}

void test_batched_selection() {
    using enum MatmulKernel;
    constexpr auto operation = MatmulEpilogue::none;
    const auto query = [](MatmulKernel, MatmulEpilogue) { return std::optional{MatmulCapabilities{32, 256}}; };
    const auto plan = [&](const MatrixPair& pair, std::size_t matrices) {
        return select_matmul_plan(pair, query, operation, false, std::nullopt, matrices);
    };

    // Q × Kᵀ 每个头 16 块，P × V 每个头 8 块。线程组的 X、Y 仍对应单个矩阵。
    constexpr MatrixPair scores{{128, 64, 0, 64, 1}, {64, 128, 0, 1, 64}};
    constexpr auto values = inputs(128, 128, 64);
    check(!plan(scores, 0), "empty batches have no launch");
    const auto single = plan(scores, 1);
    check(single && single->kernel == tiled && single->groups_z == 1, "one head matches the 2D transpose policy");
    const auto boundary = plan(scores, 2);
    check(boundary && boundary->kernel == simdgroup, "two heads reach the 32-block transpose threshold");
    const auto medium = plan(values, 3);
    check(medium && medium->kernel == register_tiled, "24 contiguous blocks use register tiling");
    const auto qk = plan(scores, 8);
    const auto pv = plan(values, 8);
    check(qk && qk->kernel == simdgroup && qk->groups_x == 4 && qk->groups_y == 4 && qk->groups_z == 8, "batched scores grid");
    check(pv && pv->kernel == simdgroup && pv->groups_x == 2 && pv->groups_y == 4 && pv->groups_z == 8, "batched values grid");

    const auto forced = select_matmul_plan(values, query, operation, false, tiled, 8);
    check(forced && forced->kernel == tiled && forced->groups_x == 4 && forced->groups_y == 8 && forced->groups_z == 8,
          "explicit kernel keeps all heads and uses its own tile dimensions");
    const auto alias = select_matmul_plan(scores, query, operation, true, std::nullopt, 8);
    check(alias && alias->kernel == shared_simdgroup && alias->groups_x == 4 && alias->groups_y == 4 && alias->groups_z == 8
          && alias->threads_x == 128 && alias->threads_y == 1, "shared storage retains a single binding and the SIMD grid");
    const auto unsupported = [](MatmulKernel, MatmulEpilogue) { return std::optional{MatmulCapabilities{16, 256}}; };
    const auto fallback = select_matmul_plan(scores, unsupported, operation, false, std::nullopt, 8);
    check(fallback && fallback->kernel == register_tiled && fallback->groups_z == 8, "narrow SIMD fallback preserves all heads");
}

void test_packed_attention() {
    using enum MatmulKernel;
    const auto query = [](MatmulKernel, MatmulEpilogue) { return std::optional{MatmulCapabilities{32, 256}}; };
    const auto expect = [&](const MatrixPair& pair, bool aliased, std::size_t matrices, MatmulKernel expected) {
        const auto plan = select_matmul_plan(pair, query, MatmulEpilogue::none, aliased, std::nullopt, matrices);
        check(plan && plan->kernel == expected && plan->groups_z == matrices, "batched kernel for pitched or irregular views");
    };

    // [B,T,H,3D] 取 B=2、H=4、D=64，每个头相邻两个位置间隔 768 个元素。
    for (const auto length : {128, 512}) {
        const MatrixPair scores{{length, 64, 0, 768, 1}, {64, length, 0, 1, 768}};
        expect(scores, true, 8, shared_simdgroup);  // Q × Kᵀ
        expect({{length, 64, 0, 64, 1}, scores.right}, false, 8, simdgroup);  // dY × Vᵀ
        expect({{length, length, 0, length, 1}, scores.left}, false, 8, simdgroup);  // P × V、dS × K
        expect({{length, length, 0, 1, length}, scores.left}, false, 8, simdgroup);  // dSᵀ × Q
    }

    constexpr MatrixPair pitched{{32, 64, 0, 768, 1}, {64, 32, 0, 1, 768}};
    expect(pitched, true, 31, shared_tiled);
    expect(pitched, true, 32, shared_simdgroup);
    expect(pitched, false, 31, tiled);
    expect(pitched, false, 32, simdgroup);
    expect({pitched.left, {64, 32, 0, 768, 1}}, false, 31, tiled);
    expect(inputs(256, 256, 256), true, 1, shared_simdgroup);
    expect(inputs(128, 15, 128), true, 8, shared);
    // 负步长、广播、跨列切片、重叠行和双侧转置保留通用路径。
    for (const auto left : {MatrixLayout{32, 64, 1984, -64, 1}, MatrixLayout{32, 64, 0, 0, 1},
                            MatrixLayout{32, 64, 0, 128, 2}, MatrixLayout{32, 64, 0, 63, 1}, MatrixLayout{32, 64, 0, 1, 32}}) {
        expect({left, pitched.right}, true, 32, shared);
        expect({left, pitched.right}, false, 32, tiled);
    }
}

void test_shared_fallback() {
    using enum MatmulKernel;
    constexpr auto operation = MatmulEpilogue::none;
    constexpr MatrixPair pair{{128, 64, 0, 768, 1}, {64, 128, 0, 1, 768}};
    const auto unsupported = [](MatmulKernel kernel, MatmulEpilogue) -> std::optional<MatmulCapabilities> {
        if (kernel == shared_simdgroup) {
            return std::nullopt;
        }
        return MatmulCapabilities{32, 256};
    };
    const auto fallback = select_matmul_plan(pair, unsupported, operation, true, std::nullopt, 8);
    check(fallback && fallback->kernel == shared_tiled && fallback->groups_x == 8 && fallback->groups_y == 8
          && fallback->groups_z == 8 && fallback->threads_x == 16 && fallback->threads_y == 16,
          "missing shared SIMD pipeline falls back to single-binding tiles");
    const auto missing = [](MatmulKernel kernel, MatmulEpilogue) -> std::optional<MatmulCapabilities> {
        check(kernel == shared_simdgroup || kernel == shared_tiled, "stop at a missing shared tiled pipeline");
        return std::nullopt;
    };
    check(!select_matmul_plan(pair, missing, operation, true, std::nullopt, 8), "report missing base pipeline");
    const auto limited = [](MatmulKernel, MatmulEpilogue) { return std::optional{MatmulCapabilities{16, 128}}; };
    const auto last = select_matmul_plan(pair, limited, operation, true, std::nullopt, 8);
    check(last && last->kernel == shared && last->groups_x == 8 && last->groups_y == 16 && last->groups_z == 8,
          "narrow SIMD and insufficient tile capacity fall back to the shared scalar kernel");
    const auto supported = [](MatmulKernel, MatmulEpilogue) { return std::optional{MatmulCapabilities{32, 256}}; };
    for (const auto kernel : {shared_simdgroup, shared_tiled}) {
        const auto forced = select_matmul_plan(pair, supported, operation, true, kernel, 8);
        check(forced && forced->kernel == kernel, "explicit single-binding batch kernel");
        check(!select_matmul_plan(pair, limited, operation, true, kernel, 8), "forced shared kernels never fall back");
        check(!select_matmul_plan(pair, supported, operation, false, kernel, 8), "shared kernels require aliasing");
        check(!select_matmul_plan(pair, supported, operation, true, kernel), "shared batch kernels require batch parameters");
        check(!select_matmul_plan(pair, supported, MatmulEpilogue::bias, true, kernel, 8), "shared kernels reject fusion");
    }
    for (const auto kernel : {simdgroup, tiled}) {
        check(!select_matmul_plan(pair, supported, operation, true, kernel, 8), "shared buffers reject two-input kernels");
    }
}

void test_automatic_layouts() {
    using enum MatmulKernel;
    for (const auto cols : {992, 993}) {
        const MatrixPair left{{32, 16, 3, 1, 32}, {16, cols, 5, cols, 1}};
        const MatrixPair right{{32, 16, 3, 16, 1}, {16, cols, 5, 1, 16}};
        for (const auto& pair : {left, right}) {
            check_automatic(pair, {cols == 992 ? tiled : simdgroup});
            check_automatic(pair, {tiled}, MatmulEpilogue::bias);
            check_automatic(pair, {tiled}, MatmulEpilogue::bias_relu);
        }
        check_automatic({left.left, right.right}, {tiled});
    }
    check_automatic({{32, 16, 0, 1, 33}, {16, 993, 0, 993, 1}}, {tiled});
    check_automatic({{32, 16, 0, 16, 1}, {16, 993, 15, -1, 16}}, {tiled});
    auto padded = inputs(256, 256, 256);
    ++padded.left.row_stride;
    check_automatic(padded, {tiled});
    auto broadcast = inputs(256, 256, 256);
    broadcast.right.row_stride = 0;
    check_automatic(broadcast, {tiled});
}

void test_automatic_fallback() {
    using enum MatmulKernel;
    using enum MatmulEpilogue;
    const auto large = inputs(256, 256, 256);
    check_automatic(inputs(128, 784, 512), {simdgroup, register_tiled});
    check_automatic({{784, 128, 0, 1, 784}, {128, 64, 0, 64, 1}}, {simdgroup, register_tiled});
    check_automatic(inputs(255, 256, 256), {simdgroup, register_tiled}, none, MatmulCapabilities{16, 256});
    check_automatic(inputs(256, 256, 255), {simdgroup, register_tiled}, none, MatmulCapabilities{32, 127});
    check_automatic(large, {simdgroup, register_tiled_4x4});
    check_automatic(large, {simdgroup, register_tiled_4x4, register_tiled}, none, MatmulCapabilities{16, 255});
    for (const auto operation : {none, bias, bias_relu}) {
        check_automatic(large, {simdgroup, register_tiled_4x4, register_tiled, tiled}, operation);
        check_automatic(large, {simdgroup, register_tiled_4x4, register_tiled, tiled, naive}, operation, MatmulCapabilities{32, 127});
        check_automatic(inputs(65, 16, 65), {register_tiled, tiled}, operation, MatmulCapabilities{32, 255});
    }
}

void test_fallback() {
    for (const auto operation : {MatmulEpilogue::none, MatmulEpilogue::bias, MatmulEpilogue::bias_relu}) {
        std::size_t calls = 0;
        const auto query = [&](MatmulKernel kernel, MatmulEpilogue epilogue) -> std::optional<MatmulCapabilities> {
            check(epilogue == operation, "fallback preserves the requested epilogue");
            check(kernel == (calls == 0 ? MatmulKernel::tiled : MatmulKernel::naive), "query tiled then naive");
            ++calls;
            return calls == 1 ? MatmulCapabilities{32, 255} : MatmulCapabilities{8, 60};
        };
        const auto plan = select_matmul_plan(inputs(17, 65, 35), query, operation, false);
        check(calls == 2 && plan && plan->kernel == MatmulKernel::naive && plan->epilogue == operation
              && plan->threads_x == 8 && plan->threads_y == 7 && plan->tile_cols == 8 && plan->tile_rows == 7
              && plan->groups_x == 5 && plan->groups_y == 3, "recompute geometry from the fallback pipeline");
    }
}

void test_requested_kernel() {
    std::size_t calls = 0;
    const auto query = [&](MatmulKernel, MatmulEpilogue) -> std::optional<MatmulCapabilities> {
        ++calls;
        return MatmulCapabilities{32, 256};
    };
    const auto large = inputs(32, 32, 32);
    const auto naive = select_matmul_plan(large, query, MatmulEpilogue::bias_relu, false, MatmulKernel::naive);
    check(naive && naive->kernel == MatmulKernel::naive && naive->epilogue == MatmulEpilogue::bias_relu
          && naive->groups_x == 1 && naive->groups_y == 4 && calls == 1, "forced naive skips the tiled pipeline");
    for (const auto& pair : {inputs(1, 1, 1), inputs(15, 16, 16), inputs(16, 15, 16), inputs(16, 16, 15)}) {
        const auto tiled = select_matmul_plan(pair, query, MatmulEpilogue::bias, false, MatmulKernel::tiled);
        check(tiled && tiled->kernel == MatmulKernel::tiled && tiled->epilogue == MatmulEpilogue::bias
              && tiled->threads_x == 16 && tiled->threads_y == 16 && tiled->groups_x == 1 && tiled->groups_y == 1,
              "forced tiled permits partial tiles on every axis");
    }
    const auto shared = select_matmul_plan(large, query, MatmulEpilogue::none, true, MatmulKernel::shared);
    check(shared && shared->kernel == MatmulKernel::shared && calls == 6, "forced shared accepts aliased inputs");
    check(!select_matmul_plan(large, query, MatmulEpilogue::none, false, MatmulKernel::shared), "shared requires aliasing");
    for (const auto operation : {MatmulEpilogue::bias, MatmulEpilogue::bias_relu}) {
        check(!select_matmul_plan(large, query, operation, true, MatmulKernel::shared), "shared disallows fusion");
    }
    for (const auto kernel : {MatmulKernel::naive, MatmulKernel::tiled}) {
        check(!select_matmul_plan(large, query, MatmulEpilogue::none, true, kernel), "two bindings disallow aliasing");
    }
    check(calls == 6, "reject incompatible bindings before querying pipelines");
    for (const auto kernel : {MatmulKernel::naive, MatmulKernel::tiled, MatmulKernel::register_tiled, MatmulKernel::register_tiled_4x4}) {
        const auto forced = select_matmul_plan(inputs(256, 256, 256), query, MatmulEpilogue::none, false, kernel);
        check(forced && forced->kernel == kernel, "explicit kernel overrides automatic simdgroup selection");
    }
    check(calls == 10, "skip automatic candidates for explicit kernels");
}

void test_requested_pipeline_failure(MatmulKernel requested, MatmulEpilogue operation, std::size_t minimum_threads) {
    std::size_t calls = 0;
    const auto query = [&](MatmulKernel kernel, MatmulEpilogue epilogue) -> std::optional<MatmulCapabilities> {
        check(kernel == requested && epilogue == operation, "never query a fallback for a forced pipeline");
        ++calls;
        if (calls == 1) {
            return MatmulCapabilities{32, minimum_threads - 1};
        }
        return std::nullopt;
    };
    const auto pair = inputs(17, 1, 35);
    check(!select_matmul_plan(pair, query, operation, false, requested) && calls == 1, "reject undersized forced pipeline");
    check(!select_matmul_plan(pair, query, operation, false, requested) && calls == 2, "reject missing forced pipeline");
}

void test_forced_kernel(MatmulKernel requested, std::size_t tile, std::size_t threads_x, std::size_t threads_y) {
    const auto side = static_cast<std::int32_t>(tile);
    const auto exact = inputs(side, side, side);
    const auto partial = inputs(side + 1, 17, 2 * side + 1);
    for (const auto operation : {MatmulEpilogue::none, MatmulEpilogue::bias, MatmulEpilogue::bias_relu}) {
        std::size_t calls = 0;
        const auto query = [&](MatmulKernel kernel, MatmulEpilogue epilogue) -> std::optional<MatmulCapabilities> {
            check(kernel == requested && epilogue == operation, "query only the requested kernel and epilogue");
            ++calls;
            return MatmulCapabilities{32, threads_x * threads_y};
        };
        check(!select_matmul_plan(exact, query, operation, true, requested) && calls == 0, "reject aliasing before pipeline lookup");
        for (const auto& pair : {inputs(1, 1, 1), exact}) {
            const auto plan = select_matmul_plan(pair, query, operation, false, requested);
            check(plan && plan->kernel == requested && plan->epilogue == operation && plan->tile_rows == tile && plan->tile_cols == tile
                  && plan->threads_x == threads_x && plan->threads_y == threads_y && plan->groups_x == 1 && plan->groups_y == 1,
                  "one group covers a partial or exact tile at the thread limit");
        }
        const auto tail = select_matmul_plan(partial, query, operation, false, requested);
        check(tail && tail->kernel == requested && tail->epilogue == operation && tail->groups_x == 3 && tail->groups_y == 2 && calls == 3,
              "round up partial tiles by output coverage");
        test_requested_pipeline_failure(requested, operation, threads_x * threads_y);
    }
}

void test_simdgroup_width() {
    for (const auto caps : {MatmulCapabilities{0, 256}, MatmulCapabilities{16, 256}, MatmulCapabilities{64, 256}}) {
        const auto query = [caps](MatmulKernel, MatmulEpilogue) { return std::optional{caps}; };
        for (const auto operation : {MatmulEpilogue::none, MatmulEpilogue::bias, MatmulEpilogue::bias_relu}) {
            check(!select_matmul_plan(inputs(32, 32, 32), query, operation, false, MatmulKernel::simdgroup),
                  "simdgroup requires an execution width of exactly 32");
        }
    }
}

void test_invalid_pipeline() {
    std::size_t calls = 0;
    const auto missing = [&](MatmulKernel, MatmulEpilogue) -> std::optional<MatmulCapabilities> {
        ++calls;
        return std::nullopt;
    };
    check(!select_matmul_plan(inputs(16, 16, 16), missing, MatmulEpilogue::none, false) && calls == 1,
          "do not hide tiled pipeline creation failure");
    calls = 0;
    check(!select_matmul_plan(inputs(256, 256, 256), missing, MatmulEpilogue::none, false) && calls == 4,
          "missing optional pipelines stop at a missing tiled pipeline");
    const auto missing_fallback = [](MatmulKernel kernel, MatmulEpilogue) -> std::optional<MatmulCapabilities> {
        if (kernel == MatmulKernel::tiled) {
            return MatmulCapabilities{32, 255};
        }
        return std::nullopt;
    };
    check(!select_matmul_plan(inputs(16, 16, 16), missing_fallback, MatmulEpilogue::bias_relu, false),
          "do not launch the undersized tiled pipeline when the fallback is missing");
    for (const auto caps : {MatmulCapabilities{0, 256}, MatmulCapabilities{32, 31}}) {
        const auto query = [caps](MatmulKernel, MatmulEpilogue) { return std::optional{caps}; };
        check(!select_matmul_plan(inputs(1, 4, 8), query, MatmulEpilogue::none, false), "reject invalid execution geometry");
    }
}

} // namespace

int main() {
    test_selection();
    test_automatic_selection();
    test_batched_selection();
    test_packed_attention();
    test_shared_fallback();
    test_automatic_layouts();
    test_automatic_fallback();
    test_fallback();
    test_requested_kernel();
    test_forced_kernel(MatmulKernel::tiled, 16, 16, 16);
    test_forced_kernel(MatmulKernel::register_tiled, 32, 16, 16);
    test_forced_kernel(MatmulKernel::register_tiled_4x4, 64, 16, 16);
    test_forced_kernel(MatmulKernel::simdgroup, 32, 128, 1);
    test_simdgroup_width();
    test_invalid_pipeline();
}
