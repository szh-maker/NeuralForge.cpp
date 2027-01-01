# LMHead

[`LMHead<T>`](../../include/neuralforge/nn/lm_head.h) 把每个位置的隐藏状态投影到词表。它通常接在最后一个 [TransformerBlock](transformer-block.md) 和 [LayerNorm](layer-norm.md) 之后。输出是无偏置的原始得分，可以直接交给[交叉熵](cross-entropy-loss.md)。

| 数据 | 形状 | 用途 |
| --- | --- | --- |
| `input`、`dx` | `[B,T,C]` | 隐藏状态及其梯度 |
| `weight`、`dw` | `[V,C]` | 每个词的投影向量及投影分支的梯度 |
| `output`、`dy` | `[B,T,V]` | 每个位置的词表得分及其梯度 |
| `logits_view` | `[V,B*T]` | 与输出共享存储的交叉熵输入 |
| 整数标签 | `[1,B*T]` | 第 `b*T+t` 列对应样本 b 在位置 t 的预测目标 |

## 选择权重来源

- `LMHead<float>::create(engine, vocab_size, embed_dim, rng)` 初始化独立权重，使用 `Normal{0., 0.02}`。V 和 C 均须为正。
- `LMHead<float>::create(engine, weight)` 复用已有非空连续矩阵的存储。对这两种独立头调用 `make_parameters(engine)` 得到一个参数。
- `LMHead<float>::tie(engine, words)` 与 [Embedding](embedding.md) 共享词表。调用 `words.make_parameters(engine)` 注册一次参数。此时 `head.tied()` 返回真，`head.make_parameters(engine)` 返回 `invalid_argument`。直接将 `words.weight()` 传给 `create` 仍允许独立注册参数，共享训练应使用 `tie`。

## 计算交叉熵和反向梯度

先将输入按批次、位置顺序展平为矩阵 X。设 N 为 B × T，W 为权重，Y 和 G 分别为展平的输出和上游梯度。

```text
Y  = X Wᵀ    [N,V]
dX = G W     [N,C]
dW = Gᵀ X    [V,C]
```

`forward` 和 `forward_train` 都输出连续的三维得分。`forward_train` 的训练记录保留输入视图，允许移走 `output`。反向结束前保持输入和权重不变。层的副本可使用同一份记录，单独创建的实例不能交换记录。

对于下一词预测，输入为 `[a,b,c]` 时，对应的目标为 `[b,c,d]`。调用方先对每个样本做错位，再将目标按行展平。下面的函数接收已经排成 `[1,B*T]` 的标签，返回平均损失和两项梯度。

```cpp
#include <cstddef>
#include <expected>
#include <utility>

#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/nn/lm_head.h>

using namespace neuralforge;

template<typename Engine>
EngineResult<std::pair<float, LMHead<float>::Gradients>> train_head(const Engine& engine, const LMHead<float>& head, const Tensor<float>& hidden, const Tensor<std::size_t>& labels) {
    auto pass = head.forward_train(engine, hidden);
    if (!pass) {
        return std::unexpected(pass.error());
    }
    auto scores = head.logits_view(engine, pass->output);
    if (!scores) {
        return std::unexpected(scores.error());
    }
    auto batch = CrossEntropyLoss<float>{}.forward_backward(engine, *scores, labels);
    if (!batch) {
        return std::unexpected(batch.error());
    }
    auto grads = head.backward_columns(engine, *pass, batch->gradient);
    if (!grads) {
        return std::unexpected(grads.error());
    }
    return std::pair{batch->loss, std::move(*grads)};
}
```

`logits_view` 只做 reshape 和转置视图。`backward_columns` 直接读取交叉熵返回的 `[V,N]` 梯度，损失函数已按 N 取平均。若调用方提供连续三维梯度，则使用 `backward(engine, pass, dy)`，该入口分别校验 B、T 和 V。

## 共享词表的一次更新

将投影返回的 `dx` 依次传回最后的归一化层、各个 Transformer 块和词嵌入层。在同一个 [Parameter](../../include/neuralforge/nn/parameter.h) 上用 `accumulate_grad` 分别累加投影的 `dw` 和词嵌入的查表梯度。两条路径都完成后调用一次 `SGD::step`。开始下一轮梯度累积前调用 `zero_grad`。位置嵌入单独更新。

[完整训练测试](../../tests/lm_head_training_test.cpp) 将两个样本的词嵌入和位置嵌入相加，通过因果块和最终归一化计算下一词损失，再用中心差分校验共享词表的每一个梯度。

## 后端与边界

CPU 支持 `f16`、`float` 和 `double`，Metal 支持 `float`。三维输入和权重要求连续，允许非零偏移。空批次或空序列会保留输出的空维度并产生全零权重梯度。对空输入计算交叉熵返回 `empty_reduction`。可运行 [LMHead 基准](../development/testing-and-performance.md#lmhead-基准) 对比投影前向与反向。
