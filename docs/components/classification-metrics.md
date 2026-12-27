# 分类评估

每列是一个样本。给定形状为 `[C, B]` 的得分矩阵，C 为类别数，B 为样本数。可直接传入模型最后一层的原始得分（logits），也可传入概率。只需要类别编号或准确率时，直接用 logits 可以省去 Softmax，并避免概率舍入造成新的并列。

| 调用 | 成功时的值 |
| --- | --- |
| `engine.argmax_columns(scores)` | `[1, B]` 的 `Tensor<std::size_t>`，每列最大得分对应的类别编号 |
| `engine.count_correct(scores, target)` | 本批预测正确的样本数，类型为 `std::size_t` |
| `Accuracy<float>{}.forward(engine, scores, target)` | 单批准确率，范围为 0 到 1，类型为 `double` |
| `engine.confusion_matrix(scores, target)` | `[C, C]` 的 `Tensor<std::size_t>`，行对应真实类别，列对应预测类别 |

上表调用均返回 `EngineResult`。标签沿用[交叉熵的输入规则](cross-entropy-loss.md#输入和标签)。整数标签形状为 `[1, B]`，编号从零开始。独热或软标签与得分同形同类型，评估时将目标概率最大的类别作为真实类别。得分和标签出现并列最大值时都选最小的逻辑行号。

`engine` 可以是 `CpuEngine` 或 `GpuEngine`。Metal 要求得分为 `float`，标签为 8、16、32、64 位有符号或无符号整数类别，或 `float` 概率。两个张量须属于同一上下文。

`gpu.argmax_columns(scores)` 的结果保留在设备上，需要在宿主端查看时用 `gpu.read` 读取。只求准确率时，直接调用 `Accuracy<float>{}.forward(gpu, scores, target)` 即可。它通过 `gpu.count_correct` 在设备上统计正确数，只读回计数和校验状态。

## 跨批次计算准确率

[`Accuracy<T>`](../../include/neuralforge/metrics/accuracy.h) 的 `update` 累加正确数和样本数，`compute` 用两者的比值计算准确率。例如第一批三例全对，尾批两例全错，最终准确率是 `3 / 5 = 60%`。直接平均两个批次的百分比会得到错误的 50%。

训练时，若已通过 [`loss.forward_backward`](cross-entropy-loss.md#批次训练接口) 取得 `ClassificationBatch<T>`，调用 `accuracy.update(batch)` 即可复用 `batch.correct`。它从 `batch.gradient` 的形状取得类别数和样本数，无需读取梯度数据或重新计算预测。正确数超过本批样本数时返回 `invalid_argument`。

单独评估时，可直接将得分和标签传入 `update`。

```cpp
#include <cstddef>
#include <expected>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/gpu_engine.h>
#include <neuralforge/metrics/accuracy.h>
#include <neuralforge/model/sequential.h>

using namespace neuralforge;

template<typename Engine>
EngineResult<double> evaluate(const Engine& engine, const Sequential<float>& model, const TensorDataset<float, int>& data, std::size_t batch_size) {
    Accuracy<float> accuracy;
    auto batch = [&](const auto& x, const auto& labels) -> EngineResult<void> {
        const auto scores = model.forward(engine, x);
        if (!scores) {
            return std::unexpected(scores.error());
        }
        return accuracy.update(engine, *scores, labels);
    };
    if (auto status = for_each_batch(engine, data, batch_size, batch); !status) {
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

多批评估时，CPU 可以用 `cpu.add_inplace(total, batch_counts)` 将各批矩阵加到同形的零矩阵中。如果某个计数会溢出，操作返回 `arithmetic_overflow`，整张矩阵保持原值。

`gpu.confusion_matrix(scores, target)` 返回设备上的独立连续张量，标签规则与 `gpu.count_correct` 一致。Metal 的 `add_inplace` 只支持 `float`。[MNIST 示例](mnist.md#训练和评估) 用 `gpu.read` 读回每批的整数计数，在宿主端累计。只求准确率时可用 `Accuracy`，无需分配 `C × C` 的混淆矩阵。

Metal 在计数前直接清零本次独占的输出缓冲区，包括从缓存中取回的空闲缓冲区。在 `with_command_batch` 中，前向计算和混淆矩阵统计可以一起提交，无需为清零单独等待前向计算。读回计数时仍会等待 GPU 完成。

## 输入边界

- 支持转置、广播、反向切片等非连续视图。预测编号和混淆矩阵均为新分配的连续张量。
- 混淆矩阵的元素数或字节数超出 `std::size_t` 范围时返回 `size_overflow`。Metal 还要求得分矩阵的逻辑元素数不超过 `INT32_MAX`，广播视图也受此限制。生成混淆矩阵时，`C × C` 也须在此范围内。
- 类别数为零时返回 `empty_reduction`。类别数为正而样本数为零时，`argmax_columns` 返回 `[1, 0]`，正确数、准确率和混淆矩阵返回 `empty_reduction`。尚未累计样本时 `compute()` 也返回该错误。
- 某列含 NaN、正无穷或全为负无穷时，返回 `invalid_argument`。允许有限得分与负无穷共存。
- 单行得分只能给出类别 0。使用单个线性输出的 [XOR 示例](sequential.md) 仍按阈值判断二分类结果。

运行 `./build/multiclass_training` 可查看[完整示例](../../examples/multiclass_training.cpp)。[CPU 测试](../../tests/classification_metrics_test.cpp)和 [Metal 测试](../../tests/metal_classification_test.cpp)覆盖并列、误分类和跨批准确率。
