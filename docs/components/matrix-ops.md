# 矩阵算子

当前算子属于 L1，处理拥有独立 CPU 存储的 `Matrix<T>`。即时算子位于 [matrix_ops.h](../../include/neuralforge/ops/matrix_ops.h)，表达式位于 [matrix_expr.h](../../include/neuralforge/ops/matrix_expr.h)。这些接口不保存梯度，也不代表已经实现网络层。

## 即时算子

以下函数位于 `neuralforge::ops`。输入不被修改，结果拥有独立存储；同一 Matrix 可同时用作多个输入。

| 接口 | 输入 → 输出 | 校验与语义 |
| --- | --- | --- |
| `transpose(a)` | `(M, N)` → `(N, M)` | 空矩阵交换形状后直接返回，无需遍历空行 |
| `add(a, b)`、`subtract(a, b)` | 相同 `(M, N)` → `(M, N)` | 不隐式广播 |
| `matmul(a, b)` | `(M, K)` × `(K, N)` → `(M, N)` | 点积；K 为零时结果全零 |
| `add_column_bias(input, bias)` | `(M, N)` + `(M, 1)` → `(M, N)` | 每一列加同一偏置向量；N 为零也要求 bias 为 `(M, 1)` |
| `sum_columns(input)` | `(M, N)` → `(M, 1)` | 沿 axis=1 求和，保留维度，不平均 |
| `sum_rows(input)` | `(M, N)` → `(1, N)` | 沿 axis=0 求和，保留维度，不平均 |

除 transpose 外均返回 `std::expected<Matrix<T>, MatrixError>`。形状不兼容返回 `shape_mismatch`；矩阵乘法和归约独立检查输出元素数与字节数，溢出返回 `size_overflow`。分配和自定义元素操作仍可能抛异常，expected 不表示完全无异常。

归约中的空和为零：`sum_columns(M×0)` 返回全零的 `M×1`，`sum_rows(0×N)` 返回全零的 `1×N`。对 `0×0` 分别得到 `0×1` 和 `1×0`。零元素输入允许很大的另一维，因此不能跳过输出尺寸校验。

乘法和归约使用 `accumulator_t<T>`：F16 对应 float，其他类型默认保持 T。矩阵乘法先提升操作数再乘；归约逐项提升后相加；完整结果只转换回 T 一次。整数累加不自动扩宽，调用者须保证算术结果可表示。

`f16` 与 `float`、`double` 或 `long double` 混合比较时，先把 `f16` 精确转换为 `float`，再按 C++ 的浮点转换规则比较。两种操作数顺序都保留较高精度，例如 `f16::one() < 1.0001f` 和 `1.0001f > f16::one()` 都成立。正负零相等，NaN 与任何值比较均无序。

## 逐元素表达式

`neuralforge` 命名空间中的 `+`、`-`、`*` 构造延迟表达式，`*` 表示逐元素乘法。`eval(expression)` 分配结果；`assign(output, expression)` 写入已有相同形状矩阵。嵌套表达式在求值时递归校验形状，错误通过 expected 返回；校验失败不修改输出。

左值 Matrix 被只读借用，必须存活至求值结束；临时 Matrix 与表达式节点按值持有。借用输入在求值前的修改会被观察到。当前逐元素节点允许输出与输入是同一 Matrix，可直接复用输出缓冲。广播、转置和归约目前只提供即时函数，不参与表达式融合。

## 仿射计算的组合

按每列一个样本的布局，现有算子可表达以下公式：

```text
Y  = add_column_bias(matmul(W, X), b)
dX = matmul(transpose(W), G)
dW = matmul(G, transpose(X))
db = sum_columns(G)
```

以上公式是伪代码，C++ 中须检查并解包每一步 expected。W 为 `(out, in)`、X 为 `(in, batch)`、b 为 `(out, 1)`、G 为 `(out, batch)`。测试使用四个样本，逐元素扰动 W、X、b，对标量目标 `sum(Y * G)` 检查三个梯度。

[Linear](../../include/neuralforge/nn/linear.h) 在 [CpuEngine](tensor.md) 上组合这些算子，在 Metal 上可用[融合原语](storage.md#metal-矩阵运算)计算前向。用 `Linear<T>::create(engine, w.value(), b.value())` 创建层，检查返回的 `EngineResult` 后再使用。工厂要求两个张量都属于当前引擎上下文，形状分别为 `(out, in)` 和 `(out, 1)`。新层与参数共享存储。

`forward(engine, x)` 返回输出。`backward(engine, x, dy)` 在创建转置视图和分配梯度前检查 `x` 与 `dy` 的形状，要求特征数匹配且批次大小相同，成功后返回 `dx`、`dw` 和 `db`。调用方保留对应前向的输入，并在反向完成前保持输入和权重的值不变。[全连接层测试](../../tests/linear_test.cpp) 覆盖非方阵权重、反向切片、空批次、形状错误和有限差分梯度。

## 参数与梯度累加

[Parameter](../../include/neuralforge/nn/parameter.h) 与 Linear 共用 [TrainingValue](../../include/neuralforge/core/precision.h) 约束，支持无 cv 限定的浮点类型和 `f16`。`Parameter<T>::from_host(engine, shape, data)` 复制参数值，并分配同形、初值为零的独立梯度。复制 Parameter 会共享这两块存储。

每次反向传播后，分别调用 `w.accumulate_grad(engine, grad.dw)` 和 `b.accumulate_grad(engine, grad.db)`。每次累加结果按 `T` 存储，使用 `f16` 时每次写回都会舍入。开始下一轮累加前，对两个参数分别调用 `zero_grad(engine)`。已有的梯度视图可以观察到累加和清零。[参数测试](../../tests/parameter_test.cpp) 覆盖完整流程。

反向传播完成后，`p.apply_update(engine, direction, scale)` 原地执行 `value += scale * direction`。更新方向可以是 `p.grad()` 或同形的其他张量。更新保留已累加的梯度，共享参数值的 Linear 在下次前向计算时直接读取新值。

复制赋值时，Parameter、Linear 和 LinearGradients 先复制整组张量句柄，再交换成员。如果复制布局时分配失败，异常会传给调用方，目标对象保持原值。

## SGD 更新

`SGD<T>::create(learning_rate)` 接受有限正数。`step(engine, p)` 执行 `value -= learning_rate * grad`，不按批次再次平均，也不清零梯度。[SGD 测试](../../tests/sgd_test.cpp) 覆盖参数共享、梯度累加、学习率和上下文错误。对 `f16` 参数，学习率和乘加使用 `float`，结果写回 `f16` 时仍可能舍去很小的更新。
