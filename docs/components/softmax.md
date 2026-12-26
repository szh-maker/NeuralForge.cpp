# Softmax 前向与反向

[`Softmax<T>`](../../include/neuralforge/nn/softmax.h) 把每个样本的原始分类得分（logits）转换为类别概率。输入和输出都是 `[classes, batch_size]` 的矩阵，每列独立归一化。该层没有参数或内部缓存。

## 三分类示例

下面的模型接收四个特征，输出三个类别的概率。输入有两个样本时，形状依次为 `[4, 2] → [3, 2] → [3, 2]`。每列的三个概率之和约为 1。

如果使用 [CrossEntropyLoss](cross-entropy-loss.md) 训练，请把模型末层保留为 Linear，直接将原始得分传给损失函数。下面这个带 Softmax 的模型适用于需要概率输出的推理场景。

```cpp
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/softmax.h>

using namespace neuralforge;

EngineResult<Sequential<float>> make_classifier(const CpuEngine& cpu) {
    return Sequential<float>::create(cpu, LinearSpec{4, 3}, Softmax<float>{});
}
```

分类层的输出宽度应等于类别数。若只给出一个有限得分，Softmax 总是输出 1，输入梯度为零。[XOR 示例](sequential.md) 使用单个线性输出和 MSE，保留原有的阈值判断。

## 单独使用

| 调用 | 含义 |
| --- | --- |
| `Softmax<T>{}.forward(cpu, logits)` | 返回概率矩阵 `P` |
| `Softmax<T>{}.backward(cpu, logits, dy)` | 从原始得分和损失对概率的梯度 `dy` 计算损失对得分的梯度 `dx` |

两个调用都返回 `EngineResult<Tensor<T>>`。反向传播时要保留**前向使用的原始得分**。`Sequential::forward_train` 会保存对该输入的引用，反向结束前须保持底层数据不变。

对任意一列，令 `m = max(x)`，计算

```text
p[i]  = exp(x[i] - m) / sum_j exp(x[j] - m)
dx[i] = p[i] * (dy[i] - sum_j p[j] * dy[j])
```

减去最大值可避免大正数的指数溢出。CPU 使用至少 `double` 精度的单列工作区，在写回结果时转换到存储类型。给整列 `dy` 加减同一常数不影响梯度，因此实现先减去最大得分对应的 `dy`，减少概率接近 1 时的精度损失。无需构造雅可比矩阵，额外空间为 `O(classes)`。

[CPU](../../include/neuralforge/engine/detail/normalized_exp.h) 和 [Metal](../../src/backend/metal/softmax.metal) 的反向计算都从原始得分计算 `exp((x[i] - m) / 2)`，归一化后得到 `sqrt(p[i])`。按 `sqrt(p) * (sqrt(p) * dy)` 的顺序相乘，即使 `p` 小到无法单独表示，仍有机会保留可表示的梯度。上游梯度接近计算类型上限时，先按比例缩小整列，计算完成后恢复尺度。Metal 支持 `float`，每个线程处理一列，复用输出缓冲区存放概率的平方根。

## 边界情况

- 类别数为零时返回 `empty_reduction`。类别数为正、批次为空时返回同形空矩阵。
- `dy` 须与输入同形。两个输入都支持转置、反向切片和广播视图，返回值拥有独立的连续存储。
- 某列含 NaN、正无穷或全部为负无穷时，该列的概率与梯度为 NaN。若一列只含有限值和负无穷，负无穷对应的概率为零。

[单层测试](../../tests/softmax_test.cpp) 用中心差分核对梯度。[组合测试](../../tests/sequential_test.cpp) 检查激活层前后的参数梯度和输入梯度。
