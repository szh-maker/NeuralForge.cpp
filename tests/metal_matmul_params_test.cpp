#include <backend/metal/matrix_params.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include <neuralforge/core/shape.h>
#include <neuralforge/core/tensor_layout.h>

namespace {

using neuralforge::Shape;
using neuralforge::TensorLayout;
using neuralforge::detail::metal::batched_matmul_params;
using neuralforge::detail::metal::causal_softmax_params;
using neuralforge::detail::metal::embedding_params;
using neuralforge::detail::metal::gather_params;
using neuralforge::detail::metal::inplace_params;
using neuralforge::detail::metal::layer_norm_params;
using neuralforge::detail::metal::matmul_bias_params;
using neuralforge::detail::metal::matmul_params;
using neuralforge::detail::metal::matrix_layout;
using neuralforge::detail::metal::matrix_pair;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_layouts() {
    const auto a = Shape::create({2, 3});
    const auto b = Shape::create({3, 1});
    check(a && b, "create matrix shapes");
    const auto left = TensorLayout::strided(*a, {1, -2}, 4);
    const auto right = TensorLayout::strided(*b, {0, std::numeric_limits<std::ptrdiff_t>::min()}, 7);
    check(left && right, "create strided layouts");
    const auto params = matmul_params(*left, *right);
    check(params && params->left.rows == 2 && params->left.cols == 3 && params->right.cols == 1, "encode dimensions");
    check(params->left.offset == 4 && params->left.row_stride == 1 && params->left.col_stride == -2,
          "preserve offset and negative strides");
    check(params->right.offset == 7 && params->right.row_stride == 0 && params->right.col_stride == 0,
          "preserve broadcast and normalize an unused stride");
    const auto gather = gather_params(*left, 5, sizeof(double));
    check(gather && gather->columns == 5 && gather->element_bytes == sizeof(double) &&
          gather->input.cols == 3 && gather->input.col_stride == -2 && gather->input.offset == 4,
          "preserve source layout and independent gather output width");
    const auto transposed = left->transpose();
    check(transposed.has_value(), "transpose the input to match the bias");
    const auto bias = matrix_pair(*transposed, *right);
    check(bias && bias->left.rows == 3 && bias->left.cols == 2 && bias->left.row_stride == -2
          && bias->right.offset == 7 && bias->right.row_stride == 0, "encode transposed input and broadcast bias");
    const auto fused = matmul_bias_params(*transposed, *left, *right, true);
    check(fused && fused->inputs.left.row_stride == -2 && fused->inputs.right.col_stride == -2 &&
          fused->bias.offset == 7 && fused->bias.row_stride == 0 && fused->bias.col_stride == 0 && fused->positive == 1,
          "encode a transposed product with broadcast bias and positive selection");
}

void test_embedding_params() {
    const auto table = Shape::create({5, 7});
    const auto batch = Shape::create({2, 3});
    const auto sequence = Shape::create({2, 3, 7});
    check(table && batch && sequence, "create embedding shapes");
    const auto weight = TensorLayout::strided(*table, {7, 1}, 4);
    const auto ids = TensorLayout::strided(*batch, {3, 1}, 9);
    const auto dy = TensorLayout::strided(*sequence, {21, 7, 1}, 11);
    check(weight && ids && dy, "create contiguous views with offsets");
    const auto lookup = embedding_params(*weight, *ids, 5);
    const auto gradient = embedding_params(*dy, *ids, 5);
    check(lookup && lookup->tokens == 6 && lookup->width == 7 && lookup->vocab_size == 5 &&
          lookup->ids_offset == 9 && lookup->values_offset == 4, "encode lookup with element offsets");
    check(gradient && gradient->values_offset == 11 && gradient->width == 7 && gradient->vocab_size == 5,
          "encode upstream gradient with independent vocabulary size");
    constexpr auto limit = std::numeric_limits<std::int32_t>::max();
    check(!embedding_params(*dy, *ids, limit / 7 + 1), "reject oversized embedding gradient");
    if constexpr (std::numeric_limits<std::ptrdiff_t>::max() > limit) {
        const auto beyond = TensorLayout::strided(*batch, {3, 1}, limit - 4);
        const auto end = TensorLayout::strided(*table, {7, 1}, limit - 34);
        const auto past = TensorLayout::strided(*table, {7, 1}, limit - 33);
        check(beyond && end && past && embedding_params(*end, *ids, 5) && !embedding_params(*past, *ids, 5) &&
              !embedding_params(*weight, *beyond, 5), "check both last addresses before narrowing");
    }
}

void test_batched_params() {
    const auto a = Shape::create({2, 3, 5, 7});
    const auto b = Shape::create({2, 3, 7, 4});
    check(a && b, "create multi-head shapes");
    const auto left = TensorLayout::strided(*a, {-105, 7, 21, -1}, 111);
    const auto right = TensorLayout::strided(*b, {0, -28, 1, 7}, 58);
    check(left && right, "create interleaved and broadcast views");
    const auto p = batched_matmul_params(*left, *right);
    check(p && p->matrices == 6 && p->heads == 3, "one grid slice per batch and head");
    const auto weighted = batched_matmul_params(*left, *right, true);
    check(p->weighted == 0 && weighted && weighted->weighted == 1, "bound only probability-weighted products");
    check(p->left.offset == 111 && p->left.batch_stride == -105 && p->left.head_stride == 7
          && p->right.offset == 58 && p->right.batch_stride == 0 && p->right.head_stride == -28,
          "encode separate signed batch and head strides");
    check(p->inputs.left.offset == 0 && p->inputs.right.offset == 0 && p->inputs.left.rows == 5
          && p->inputs.left.cols == 7 && p->inputs.left.row_stride == 21 && p->inputs.left.col_stride == -1
          && p->inputs.right.rows == 7 && p->inputs.right.cols == 4 && p->inputs.right.row_stride == 1
          && p->inputs.right.col_stride == 7, "matrix strides are relative to each slice origin");

    constexpr auto limit = std::numeric_limits<std::int32_t>::max();
    const auto single = Shape::create({1, 1, 1});
    const auto batch = Shape::create({2, 1, 1});
    const auto huge = Shape::create({2, 32768, 32768});
    check(single && batch && huge, "create batch boundary shapes");
    const auto unused = TensorLayout::strided(*single, {std::numeric_limits<std::ptrdiff_t>::min(), 0, 0});
    check(unused.has_value(), "create a batch with an unused stride");
    const auto one = batched_matmul_params(*unused, *unused);
    check(one && one->matrices == 1 && one->heads == 1 && one->left.batch_stride == 0 && one->right.head_stride == 0,
          "normalize singleton and absent axes before narrowing");
    const auto repeated = TensorLayout::strided(*huge, {0, 0, 0});
    check(repeated && !batched_matmul_params(*repeated, *repeated), "check total output across all batches");
    if constexpr (std::numeric_limits<std::ptrdiff_t>::max() > limit) {
        const auto valid = TensorLayout::strided(*batch, {1, 0, 0}, limit - 1);
        const auto beyond = TensorLayout::strided(*batch, {1, 0, 0}, limit);
        check(valid && beyond && batched_matmul_params(*valid, *valid) && !batched_matmul_params(*valid, *beyond)
              && !batched_matmul_params(*beyond, *valid), "check the last batch address of each input");
    }
}

void test_causal_softmax_params() {
    const auto shape = Shape::create({2, 3, 5, 5});
    check(shape.has_value(), "create attention shape");
    const auto scores = TensorLayout::strided(*shape, {-75, 5, 15, -1}, 79);
    const auto dy = TensorLayout::strided(*shape, {0, -25, 1, 5}, 52);
    check(scores && dy, "create separate attention views");
    const auto p = causal_softmax_params(*scores, *dy, 0.125f);
    check(p && p->heads == 3 && p->scale == 0.125f && p->scores.offset == 79 && p->scores.batch_stride == -75
          && p->scores.head_stride == 5 && p->dy.offset == 52 && p->dy.batch_stride == 0 && p->dy.head_stride == -25,
          "preserve scale and independent batch and head offsets");
    check(p->inputs.left.offset == 0 && p->inputs.right.offset == 0 && p->inputs.left.row_stride == 15
          && p->inputs.left.col_stride == -1 && p->inputs.right.row_stride == 1 && p->inputs.right.col_stride == 5,
          "encode relative query and key strides");
    const auto huge = Shape::create({2, 1, 32768, 32768});
    check(huge.has_value(), "create oversized attention shape");
    const auto repeated = TensorLayout::strided(*huge, {0, 0, 0, 0});
    check(repeated && !causal_softmax_params(*repeated, *repeated, 1.f), "reject oversized broadcast attention output");
}

void test_layer_norm_params() {
    using neuralforge::detail::metal::prefer_layer_norm_simdgroup;
    using neuralforge::detail::metal::prefer_layer_norm_tiled;
    static_assert(!prefer_layer_norm_simdgroup(31) && prefer_layer_norm_simdgroup(32));
    static_assert(prefer_layer_norm_simdgroup(1024) && !prefer_layer_norm_simdgroup(1025));
    static_assert(!prefer_layer_norm_tiled(63, 32) && !prefer_layer_norm_tiled(64, 31));
    static_assert(prefer_layer_norm_tiled(64, 32) && prefer_layer_norm_tiled(65, 33));

    const auto tokens = Shape::create({2, 3, 5});
    const auto params = Shape::create({1, 5});
    const auto saved = Shape::create({2, 3, 6});
    check(tokens && params && saved, "create LayerNorm shapes");
    const auto x = TensorLayout::contiguous(*tokens, 7);
    const auto gamma = TensorLayout::contiguous(*params, 3);
    const auto beta = TensorLayout::contiguous(*params, 5);
    const auto cache = TensorLayout::contiguous(*saved, 11);
    check(x && gamma && beta && cache, "create continuous LayerNorm views");
    const auto forward = layer_norm_params(*x, *gamma, *beta, 0.25f);
    const auto backward = layer_norm_params(*x, *gamma, *cache, 0.f);
    check(forward && forward->rows == 6 && forward->cols == 5 && forward->epsilon == 0.25f &&
          forward->input_offset == 7 && forward->gamma_offset == 3 && forward->aux_offset == 5,
          "flatten token axes and preserve input and parameter offsets");
    check(backward && backward->aux_offset == 11 && backward->cols == 5, "use cache offset and original feature count");
    const auto gradients = layer_norm_params(*x, *cache);
    check(gradients && gradients->rows == 6 && gradients->cols == 5 && gradients->input_offset == 7 &&
          gradients->aux_offset == 11 && gradients->gamma_offset == 0, "parameter gradients only bind dy and cache");
    constexpr auto limit = std::numeric_limits<std::int32_t>::max();
    if constexpr (std::numeric_limits<std::ptrdiff_t>::max() > limit) {
        const auto beyond = TensorLayout::contiguous(*saved, limit);
        check(beyond && !layer_norm_params(*x, *gamma, *beyond, 0.f) && !layer_norm_params(*x, *beyond),
              "reject cache crossing the Metal index limit");
    }
}

void test_inplace_params() {
    const auto shape = Shape::create({2, 1, 3});
    check(shape.has_value(), "create rank-three update shape");
    const auto dst = TensorLayout::contiguous(*shape, 19);
    const auto src = TensorLayout::contiguous(*shape, 2);
    check(dst && src, "create continuous offset layouts");
    const auto params = inplace_params(*dst, *src, -0.25f);
    check(params && params->count == 6 && params->dst_offset == 19 && params->src_offset == 2
          && params->alpha == -0.25f && params->row_width == 0, "flat update preserves offsets and signed scale");
    const auto matrix = Shape::create({2, 3});
    check(matrix.has_value(), "create row broadcast shape");
    const auto rows = TensorLayout::contiguous(*matrix, 5);
    const auto bias = TensorLayout::strided(*matrix, {0, 1}, 7);
    const auto gapped = TensorLayout::strided(*matrix, {0, 2}, 7);
    check(rows && bias && gapped, "create row broadcast layouts");
    const auto repeated = inplace_params(*rows, *bias, 0.5f);
    check(repeated && repeated->count == 6 && repeated->row_width == 3 && repeated->src_offset == 7
          && repeated->dst_offset == 5 && repeated->alpha == 0.5f, "encode a repeated row with offsets");
    check(!inplace_params(*rows, *gapped, 1.f), "strided rows need a contiguous copy");
    constexpr std::ptrdiff_t limit = std::numeric_limits<std::int32_t>::max();
    if constexpr (std::numeric_limits<std::ptrdiff_t>::max() > limit) {
        const auto last = TensorLayout::contiguous(*shape, limit - 5);
        const auto beyond = TensorLayout::contiguous(*shape, limit - 4);
        check(last && beyond && inplace_params(*last, *src, 1.f), "allow the last valid destination index");
        check(!inplace_params(*beyond, *src, 1.f) && !inplace_params(*dst, *beyond, 1.f),
              "check the entire range of each update operand");
    }
}

void test_index_limits() {
    constexpr std::size_t limit = std::numeric_limits<std::int32_t>::max();
    const auto row = Shape::create({1, limit + 1});
    const auto column = Shape::create({limit + 1, 1});
    const auto tall = Shape::create({65536, 1});
    const auto wide = Shape::create({1, 32768});
    check(row && column && tall && wide, "create large logical shapes");
    const auto a = TensorLayout::strided(*row, {0, 0});
    const auto b = TensorLayout::strided(*column, {0, 0});
    const auto c = TensorLayout::strided(*tall, {0, 0});
    const auto d = TensorLayout::strided(*wide, {0, 0});
    check(a && b && c && d, "create broadcast layouts");
    check(!matmul_params(*a, *b), "reject an oversized inner dimension");
    check(!matmul_params(*c, *d), "reject an oversized output before narrowing");
    check(!matmul_bias_params(*c, *d, *c, true), "reject an oversized fused output before narrowing");
    check(!matrix_layout(*a) && !matrix_layout(*b), "reject oversized dimensions even on broadcast axes");
    const auto large = Shape::create({65536, 32768});
    check(large.has_value(), "create large broadcast shape");
    const auto repeated = TensorLayout::strided(*large, {0, 0});
    check(repeated && matrix_layout(*repeated) && !matrix_pair(*repeated, *c) && !matrix_pair(*repeated, *repeated),
          "a column sum can index each axis separately but matrix pairs need a flat index");
    check(gather_params(*repeated, 1, 4) && !gather_params(*repeated, 32768, 4) && !gather_params(*a, 1, 4),
          "gather needs a flat output and addressable input axes, not a flat input");

    if constexpr (std::numeric_limits<std::ptrdiff_t>::max() > limit) {
        const auto last = TensorLayout::strided(*tall, {-1, 0}, limit);
        const auto beyond = TensorLayout::strided(*tall, {1, 0}, limit);
        const auto unit = Shape::create({1, 1});
        check(last && beyond && unit, "create boundary layouts");
        const auto scalar = TensorLayout::contiguous(*unit);
        check(scalar && matmul_params(*last, *scalar), "allow the largest signed index");
        check(!matmul_params(*beyond, *scalar), "reject physical addresses beyond the index range");
        const auto fused = matmul_bias_params(*c, *scalar, *last, false);
        check(fused && fused->bias.offset == limit && fused->bias.row_stride == -1 && fused->positive == 0,
              "preserve a reversed bias at the largest signed index without activation");
        check(!matmul_bias_params(*c, *scalar, *beyond, false), "check the entire bias address range");
        check(gather_params(*last, 1, 8) && !gather_params(*beyond, 1, 8),
              "validate the gather source address before narrowing");
        check(matrix_pair(*last, *last) && !matrix_pair(*last, *beyond) && !matrix_pair(*beyond, *last),
              "check the address range of both elementwise operands");
    }
}

} // namespace

int main() {
    test_layouts();
    test_embedding_params();
    test_batched_params();
    test_causal_softmax_params();
    test_layer_norm_params();
    test_inplace_params();
    test_index_limits();
    std::puts("Metal matrix parameter checks passed");
}
