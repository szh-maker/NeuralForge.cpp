# 分类评估

每列是一个样本。给定形状为 `[C, B]` 的得分矩阵，C 为类别数，B 为样本数。可直接传入模型最后一层的原始得分（logits），也可传入概率。只需要类别编号或准确率时，直接用 logits 可以省去 Softmax，并避免概率舍入造成新的并列。

| 调用 | 成功时的值 |
| --- | --- |
| `cpu.argmax_columns(scores)` | `[1, B]` 的 `Tensor<std::size_t>`，每列最大得分对应的类别编号 |
| `cpu.count_correct(scores, target)` | 本批预测正确的样本数，类型为 `std::size_t` |
| `Accuracy<float>{}.forward(cpu, scores, target)` | 单批准确率，范围为 0 到 1，类型为 `double` |
| `cpu.confusion_matrix(scores, target)` | `[C, C]` 的 `Tensor<std::size_t>`，行对应真实类别，列对应预测类别 |

上表调用均返回 `EngineResult`。标签沿用[交叉熵的输入规则](cross-entropy-loss.md#输入和标签)。整数标签形状为 `[1, B]`，编号从零开始。独热或软标签与得分同形同类型，评估时将目标概率最大的类别作为真实类别。得分和标签出现并列最大值时都选最小的逻辑行号。

## 跨批次计算准确率

[`Accuracy<T>`](../../include/neuralforge/metrics/accuracy.h) 的 `update` 累加正确数和样本数，`compute` 用两者的比值计算准确率。例如第一批三例全对，尾批两例全错，最终准确率是 `3 / 5 = 60%`。直接平均两个批次的百分比会得到错误的 50%。

```cpp
#include <cstddef>
#include <expected>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/metrics/accuracy.h>
#include <neuralforge/model/sequential.h>

using namespace neuralforge;

EngineResult<double> evaluate(const CpuEngine& cpu, const Sequential<float>& model, const TensorDataset<float, int>& data, std::size_t batch_size) {
    Accuracy<float> accuracy;
    auto batch = [&](const auto& x, const auto& labels) -> EngineResult<void> {
        const auto scores = model.forward(cpu, x);
        if (!scores) {
            return std::unexpected(scores.error());
        }
        return accuracy.update(cpu, *scores, labels);
    };
    if (auto status = for_each_batch(cpu, data, batch_size, batch); !status) {
        return std::unexpected(status.error());
    }
    return accuracy.compute();
}
```

`correct()` 和 `total()` 返回当前累计计数。单独调用 `forward` 不影响计数。在训练集和测试集之间切换时调用 `reset()` 清空计数。累计期间类别数必须一致，更新失败时之前的计数保持不变。

## 读取混淆矩阵

假设真实类别为 `[0, 0, 0, 1, 2]`，预测类别为 `[0, 2, 2, 1, 2]`，得到以下计数。

| 真实类别 | 预测为 0 | 预测为 1 | 预测为 2 |
| --- | ---: | ---: | ---: |
| 0 | 1 | 0 | 2 |
| 1 | 0 | 1 | 0 |
| 2 | 0 | 0 | 1 |

右上角的 2 表示两个真实类别为 0 的样本被预测成了 2。对角线之和为 3，全部元素之和为 5。即使某个类别在批次中没有出现，矩阵仍保留对应的行和列。

多批评估时，可将每批的矩阵通过 `cpu.add_inplace(total, batch_counts)` 加到同形的零矩阵中。混淆矩阵占用 `C × C` 个计数位置。只求准确率时，`Accuracy` 仅保存类别数与两个计数器。

引擎先检查输出矩阵的元素数和字节数。如果任一数值超出 `std::size_t` 的范围，立即返回 `size_overflow`，无需逐个读取广播视图中的标签。跨批次累加时，如果某个计数会溢出，`add_inplace` 返回 `arithmetic_overflow`，保留整张矩阵原有的计数。

## 输入边界

- 支持转置、广播、反向切片等非连续视图。预测编号和混淆矩阵均为新分配的连续张量。
- 类别数为零时返回 `empty_reduction`。类别数为正而样本数为零时，`argmax_columns` 返回 `[1, 0]`，正确数、准确率和混淆矩阵返回 `empty_reduction`。尚未累计样本时 `compute()` 也返回该错误。
- 某列含 NaN、正无穷或全为负无穷时，返回 `invalid_argument`。允许有限得分与负无穷共存。
- 单行得分只能给出类别 0。使用单个线性输出的 [XOR 示例](sequential.md) 仍按阈值判断二分类结果。

运行 `./build/multiclass_training` 可查看[完整示例](../../examples/multiclass_training.cpp)。[分类评估测试](../../tests/classification_metrics_test.cpp) 包含并列、误分类和尾批的检查。
