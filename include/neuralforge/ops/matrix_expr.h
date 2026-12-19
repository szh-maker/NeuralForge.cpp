#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

#include <neuralforge/core/matrix.h>

namespace neuralforge {

namespace expr_detail {

// ---------- 类型工具 -------- 
struct MatrixExpressionTag {};

// Matrix 和 表达式节点统一提供 value_type
template<typename E>
using value_t = typename std::remove_cvref_t<E>::value_type;

// 用于决定操作数的保存方式。
template<typename E>
inline constexpr bool is_matrix = false;

template<typename T>
inline constexpr bool is_matrix<Matrix<T>> = true;

// ------------ 表达式约束 ---------------
template<typename E>
concept MatrixExpression = requires(
    const std::remove_cvref_t<E>& expression, 
    const Matrix<typename std::remove_cvref_t<E>::value_type>& output, 
    std::size_t r,
    std::size_t c) {
    typename std::remove_cvref_t<E>::value_type;
    
    requires std::same_as<typename std::remove_cvref_t<E>::expression_tag, MatrixExpressionTag>;

    { expression.rows() } -> std::same_as<std::size_t>;
    { expression.cols() } -> std::same_as<std::size_t>;
    { expression(r, c) } -> std::convertible_to<typename std::remove_cvref_t<E>::value_type>;
    { expression.validate() } -> std::same_as<std::expected<void, MatrixError>>;
    { expression.aliases(output) } -> std::same_as<bool>;
    { expression.inplace_safe(output) } -> std::same_as<bool>;
};

template<typename E>
concept MatrixOperand = !std::is_volatile_v<std::remove_reference_t<E>> 
                        && (expr_detail::is_matrix<std::remove_cvref_t<E>> || MatrixExpression<E>);

template<typename L, typename R, typename Op>
concept CompatibleBinary = MatrixOperand<L> && MatrixOperand<R> && std::same_as<value_t<L>, value_t<R>>
                            && requires(const value_t<L>& a, const value_t<R>& b) {
                                { Op{}(a, b) } -> std::convertible_to<value_t<L>>;
                            };

// ----------- 矩阵叶子节点 ----------
template<typename Storage>
class MatrixLeaf {
public:
    using expression_tag = MatrixExpressionTag;
    using value_type = value_t<Storage>;

    explicit MatrixLeaf(Storage matrix) : matrix_(std::forward<Storage>(matrix)) {}
    std::size_t rows() const { return matrix_.rows(); }
    std::size_t cols() const { return matrix_.cols(); }
    const value_type& operator()(std::size_t r, std::size_t c) const { return matrix_(r, c); }
    std::expected<void, MatrixError> validate() const { return {}; }    // Matrix 自身维护存储与形状的一致性
    bool aliases(const Matrix<value_type>& output) const { return std::addressof(matrix_) == std::addressof(output); }  // 适用于当前独占存储的 Matrix
    bool inplace_safe(const Matrix<value_type>&) const { return true; } // 只读取相同坐标，允许逐元素原地赋值

private:
    // const Matrix<T>& 借用矩阵 Matrix<T> 持有矩阵
    Storage matrix_;
};

// ----------- 操作数管理 ----------------
template<MatrixOperand E>
auto capture(E&& expression) {
    using Raw = std::remove_cvref_t<E>;

    if constexpr (is_matrix<Raw>) {
        if constexpr (std::is_lvalue_reference_v<E>) {  // 左值矩阵：保存只读索引
            return MatrixLeaf<const Raw&>(expression);
        } else {    // 临时矩阵：按值持有
            return MatrixLeaf<Raw>(std::forward<E>(expression));
        }
    } else {    // 表达式节点：按值复制或者移动
        return Raw(std::forward<E>(expression));
    }
}

// 求值期间读取输入，不复制已有的表达式树
template<MatrixOperand E>
decltype(auto) read(const E& expression) {
    if constexpr (is_matrix<E>) {
        return MatrixLeaf<const E&>(expression);
    } else {
        return (expression);
    }
}

// --------- 二元逐元素运算 -----------
template<MatrixExpression L, MatrixExpression R, typename Op>
class BinaryExpr {
public:
    using expression_tag = MatrixExpressionTag;
    using value_type = typename L::value_type;

    BinaryExpr(L lhs, R rhs) : lhs_(std::move(lhs)), rhs_(std::move(rhs)) {}

    std::size_t rows() const { return lhs_.rows(); }
    std::size_t cols() const { return lhs_.cols(); }

    // 前置条件：表达式已经验证，坐标有效
    value_type operator()(std::size_t r, std::size_t c) const { return Op{}(lhs_(r, c), rhs_(r, c)); }
    std::expected<void, MatrixError> validate() const {
        if(auto status = lhs_.validate(); !status) { return status; }
        if(auto status = rhs_.validate(); !status) { return status; }
        if(lhs_.rows() != rhs_.rows() || lhs_.cols() != rhs_.cols()) { return std::unexpected(MatrixError::shape_mismatch); }
        return {};
    }

    bool aliases(const Matrix<value_type>& output) const { return lhs_.aliases(output) || rhs_.aliases(output); }
    bool inplace_safe(const Matrix<value_type>& output) const { return lhs_.inplace_safe(output) &&rhs_.inplace_safe(output); }

private:
    L lhs_;
    R rhs_;
};

template<typename Op, MatrixOperand L, MatrixOperand R>
requires CompatibleBinary<L, R, Op>
auto make_binary(L&& lhs, R&& rhs) {
    auto left = capture(std::forward<L>(lhs));
    auto right = capture(std::forward<R>(rhs));
    return BinaryExpr<decltype(left), decltype(right), Op>(std::move(left), std::move(right));
}

// 前置条件：表达式有效、输出形状匹配、输出别名安全
template<typename T, MatrixExpression E>
void evaluate_unchecked(Matrix<T>& output, const E& expression) {
    if(output.empty()) return;
    for(std::size_t r = 0; r < output.rows(); ++r) {
        for(std::size_t c = 0; c < output.cols(); ++c) {
            output(r, c) = expression(r, c);
        }
    }
}

} // namespace expr_detail

// -------- 对外运算接口 -----------
template<expr_detail::MatrixOperand L, expr_detail::MatrixOperand R>
requires expr_detail::CompatibleBinary<L, R, std::plus<>>
[[nodiscard]] auto operator+(L&& lhs, R&& rhs) {
    return expr_detail::make_binary<std::plus<>>(std::forward<L>(lhs), std::forward<R>(rhs));
}

template<expr_detail::MatrixOperand L, expr_detail::MatrixOperand R>
requires expr_detail::CompatibleBinary<L, R, std::minus<>>
[[nodiscard]] auto operator-(L&& lhs, R&& rhs) {
    return expr_detail::make_binary<std::minus<>>(std::forward<L>(lhs), std::forward<R>(rhs));
}

template<expr_detail::MatrixOperand L, expr_detail::MatrixOperand R>
requires expr_detail::CompatibleBinary<L, R, std::multiplies<>>
[[nodiscard]] auto operator*(L&& lhs, R&& rhs) {
    return expr_detail::make_binary<std::multiplies<>>(std::forward<L>(lhs), std::forward<R>(rhs));
}

// ------ 对外求值接口 ------------
// 创建结果矩阵并求值
template<expr_detail::MatrixOperand E>
[[nodiscard]] std::expected<Matrix<expr_detail::value_t<E>>, MatrixError> eval(const E& input) {
    using T = expr_detail::value_t<E>;

    decltype(auto) expression = expr_detail::read(input);

    if(auto status = expression.validate(); !status) {
        return std::unexpected(status.error());
    }

    if (auto status = detail::check_matrix_output_size<T>(expression.rows(), expression.cols()); !status) {
        return std::unexpected(status.error());
    }

    Matrix<T> result(expression.rows(), expression.cols());
    expr_detail::evaluate_unchecked(result, expression);

    return result;
}

// 写入已有矩阵，不自动调整形状
template<typename T, expr_detail::MatrixOperand E>
requires std::same_as<T, expr_detail::value_t<E>>
[[nodiscard]] std::expected<void, MatrixError> assign(Matrix<T>& output, const E& input) {
    decltype(auto) expression = expr_detail::read(input);

    if (auto status = expression.validate(); !status) {
        return status;
    }

    if (output.rows() != expression.rows() || output.cols() != expression.cols()) {
        return std::unexpected(MatrixError::shape_mismatch);
    }

    if (expression.inplace_safe(output)) {
        expr_detail::evaluate_unchecked(output, expression);
    } else {
        // 为后续存在跨坐标读取的节点保留安全求值路径。
        Matrix<T> temporary(output.rows(), output.cols());

        expr_detail::evaluate_unchecked(temporary, expression);

        output.swap(temporary);
    }

    return {};
}

}
