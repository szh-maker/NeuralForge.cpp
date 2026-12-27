# 交叉熵与三分类训练

[`CrossEntropyLoss<T>`](../../include/neuralforge/nn/cross_entropy_loss.h) 直接接收模型的**原始得分（logits）**。训练时将最后一层 Linear 的输出交给损失函数。如果先调用 Softmax，损失函数会把概率当作得分再次归一化。预测时需要概率，再对原始得分调用 [Softmax](softmax.md)。

## 运行示例

按[快速开始](../../README.md#快速开始)构建后运行以下命令。

```sh
./build/multiclass_training
```

[示例](../../examples/multiclass_training.cpp) 使用 `LinearSpec{2, 3}` 将二维坐标映射为三个类别的得分。九个样本每轮分为六个和三个两批。固定随机种子 42，使用学习率 0.2 的 SGD 训练 40 轮。本机参考输出如下。

```text
train cross entropy 2.323313 -> 0.025675
train accuracy 100.0%  correct 9/9
(-2, -1)  p [0.987, 0.005, 0.008]  class 0
( 2, -1)  p [0.005, 0.982, 0.013]  class 1
( 0,  2)  p [0.019, 0.015, 0.966]  class 2
test accuracy 100.0%  correct 6/6
test confusion matrix (rows true, columns predicted)
2 0 0
0 2 0
0 0 2
```

训练集包含九个点。另有六个手工构造的测试点，每类两个，均未参与训练。示例用原始得分计算[准确率和混淆矩阵](classification-metrics.md)，仅在展示概率时调用 Softmax。使用自己的数据时，可以在训练前[划分训练集和测试集](../architecture/data-layout.md#训练集与测试集划分)。

## 输入和标签

得分形状为 `[C, B]`，其中 C 为类别数，B 为本批样本数。每列代表一个样本。标签由元素类型区分。

| 标签 | 类型 | 形状 | 约定 |
| --- | --- | --- | --- |
| 类别索引 | 除 `bool` 外的整数 | `[1, B]` | 取值从 0 到 C − 1，无需展开成独热矩阵 |
| 独热或软标签 | 与得分相同的 `T` | `[C, B]` | 每个元素在 [0, 1] 内，每列和接近 1 |

例如两个三分类样本的类别编号为 `{2, 0}`，对应独热矩阵的三行依次为 `{0, 1}`、`{0, 0}`、`{1, 0}`。`TensorDataset<float, int>` 保留整数类别，`TensorDataset<float>` 可保存浮点概率标签。

在 Metal 上使用 `CrossEntropyLoss<float>`。得分和标签须属于同一 `GpuEngine` 上下文。类别索引支持 8、16、32、64 位有符号或无符号整数，独热和软标签使用 `float`。若标签来自 CPU，先用 [`gpu.copy_from(cpu, labels)`](storage.md#gpu-张量传输) 上传。

## 批次训练接口

`loss.forward_backward(engine, logits, target)` 返回 `EngineResult<ClassificationBatch<T>>`。[批次结果](../../include/neuralforge/engine/engine.h) 包含三个字段。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `loss` | `accumulator_t<T>` | 本批平均交叉熵 |
| `correct` | `std::size_t` | 预测正确的样本数，未除以 B |
| `gradient` | `Tensor<T>` | 平均损失对得分的梯度，已除以 B，形状为 `[C, B]`，存储独立且连续 |

正确数遵循 [`count_correct`](classification-metrics.md) 的规则。预测取每列最高分的类别，整数标签直接给出真实类别，概率标签取最大权重的类别。得分或权重并列时取最小逻辑行号。损失和梯度始终使用完整的目标分布。

[MNIST 训练](mnist.md#训练和评估) 在 CPU 上将结果传给 [`accuracy.update(batch)`](classification-metrics.md#跨批次计算准确率)，再用 `batch.gradient` 做反向传播。CPU 分步计算梯度、正确数和损失。引擎提供 [`log_softmax_batch`](storage.md#metal-激活函数与损失) 时优先调用，失败直接返回错误。

Metal 训练可在 [`gpu.with_deferred_metrics(fn)`](storage.md#metal-延迟汇总) 的回调中调用 `loss.backward_deferred(gpu, logits, target)`。它返回 `EngineResult<Tensor<float>>`，梯度仍按本批样本数缩放，可直接用于后续反向传播。损失和正确数由引擎分组汇总。当前线程和引擎上下文未启用延迟汇总时，传入合法张量也会返回 `invalid_argument`。

只需损失或梯度时，仍可独立调用 `forward` 或 `backward`。下面的函数只计算模型梯度。

```cpp
#include <expected>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/cross_entropy_loss.h>

using namespace neuralforge;

EngineResult<Sequential<float>::Gradients> gradients(const CpuEngine& cpu, const Sequential<float>& model, const Tensor<float>& x, const Tensor<int>& labels) {
    const CrossEntropyLoss<float> loss;
    auto pass = model.forward_train(cpu, x);
    if (!pass) {
        return std::unexpected(pass.error());
    }
    auto dy = loss.backward(cpu, pass->output, labels);
    if (!dy) {
        return std::unexpected(dy.error());
    }
    return model.backward(cpu, *pass, *dy);
}
```

## 归约和精度

对单列得分 `x` 和目标分布 `y`，取 `m = max(x)`，选一个最大项下标 `k`。整数标签等价于对应的独热分布。

```text
tail = sum_{i != k} exp(x[i] - m)
loss_column = sum_i y[i] * ((m - x[i]) + log1p(tail))
loss = sum_columns(loss_column) / B
dx[i] = (softmax(x)[i] * sum(y) - y[i]) / B
```

分母是**当前批次的样本数**。示例的尾批使用 3 作为分母。模型与优化器直接使用所得梯度。多个批次的平均损失合并时，应按各批样本数加权。

CPU 使用至少 `double` 的精度归约，通过 `log1p` 和单独计算最大项的梯度保留接近饱和时的小量。前向返回 `EngineResult<accumulator_t<T>>`，所以 `f16` 输入的损失为 `float`。反向返回与得分同形、同类型且拥有独立存储的连续张量。支持非连续输入和标签视图。

[Metal 内核](../../src/backend/metal/cross_entropy.metal) 使用单精度，逐列校验标签。单独调用 `forward` 时读回校验标记和损失，`backward` 只读回校验标记。`forward_backward` 在一次并行归约中计算损失与正确数，同时写出梯度。梯度留在设备上，可直接传给 `model.backward`。

概率标签的列和与 1 的绝对误差容限分别为 `f16` 的 `1/1024`、`float` 的 `1e-6` 和其他浮点类型的 `1e-12`。Metal 单独保留每列最大的标签权重，按行累加其余权重，保证校验结果与模型的预测类别无关。通过校验后保留原始权重，因此梯度公式中使用实际列和。

对软标签，CPU 先用标签权重乘得分差，再判断是否需要缩放累加。若两个有限得分直接相减会溢出，就先分别乘以权重再相减，保留极小权重对应的有限损失。

Metal 处理极大损失项时，先把得分乘以 2⁻⁶⁴，再计算加权差值并保留舍入误差。求出批次均值后再恢复量级，避免中间求和溢出导致可表示的均值变成无穷大。

## 异常输入

- 空类别或空批次返回 `empty_reduction`。维数错误返回 `layout_error` 并保留 `rank_mismatch`，标签形状不符返回 `shape_mismatch`。
- CPU 反向计算在读取标签值前检查梯度张量和单列工作区的字节数，超出 `std::size_t` 范围时返回 `size_overflow`。Metal 在得分的逻辑元素数超过 `INT32_MAX` 时返回 `size_overflow`，广播视图也受此限制。
- 类别编号越界、概率非有限、超出范围或列和超出容限时，返回 `invalid_argument`。
- 某列得分含 NaN、正无穷或全为负无穷时，`forward_backward` 与 `count_correct` 一样返回 `invalid_argument`。单独调用 `forward` 时平均损失为 NaN，单独调用 `backward` 时该列梯度为 NaN。
- 同列允许有限得分与负无穷共存。负无穷对应的目标权重为零时跳过该项，为正时损失为正无穷。
- 延迟模式沿用 `forward_backward` 的得分和标签校验，并额外拒绝非有限的平均损失。即使 `backward_deferred` 成功返回梯度，`with_deferred_metrics` 仍可能在同步时报告 `invalid_argument`。

[单元测试](../../tests/cross_entropy_loss_test.cpp) 覆盖手算结果、中心差分、大类别数、极端得分和标签校验。[Metal 测试](../../tests/metal_cross_entropy_test.cpp) 的 `train_step` 演示同一段三分类训练代码如何在 CPU 和 GPU 上运行。
