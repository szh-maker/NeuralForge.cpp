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

下面的函数计算模型参数梯度。需要记录损失时可在训练前向后调用 `loss.forward(cpu, pass->output, labels)`。损失层无状态，可以单独调用 `backward`。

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

概率标签的列和与 1 的绝对误差容限分别为 `f16` 的 `1/1024`、`float` 的 `1e-6` 和其他浮点类型的 `1e-12`。通过校验后保留原始权重，因此梯度公式中使用实际列和。

对软标签，CPU 先用标签权重乘得分差，再判断是否需要缩放累加。若两个有限得分直接相减会溢出，就先分别乘以权重再相减，保留极小权重对应的有限损失。

## 异常输入

- 空类别或空批次返回 `empty_reduction`。维数错误返回 `layout_error` 并保留 `rank_mismatch`，标签形状不符返回 `shape_mismatch`。
- 反向传播在读取标签值之前检查梯度张量和单列工作区的字节数。如果任一字节数超出 `std::size_t` 的范围，立即返回 `size_overflow`。
- 类别编号越界、概率非有限、超出范围或列和超出容限时，前向与反向都返回 `invalid_argument`。
- 得分含 NaN、正无穷或整列为负无穷时，平均损失和该列梯度为 NaN。有限得分与负无穷共存时，负无穷位置对应的目标权重为零则跳过该项，为正则损失为正无穷。

[单元测试](../../tests/cross_entropy_loss_test.cpp) 覆盖手算结果、中心差分、大类别数、极端得分和标签校验。
