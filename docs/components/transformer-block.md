# TransformerBlock

[`TransformerBlock<T>`](../../include/neuralforge/model/transformer_block.h) 是一个 Pre-LN 因果 Transformer 块。它接收连续的 `[B,T,C]` 张量，每个位置可见自身和之前的 token。输出和输入梯度保持相同形状，可以直接连接下一个块。

## 前向与反向

```text
h = x + Attention(LN₁(x))
y = h + FeedForward(LN₂(h))

dh = dy + LN₂.backward(FeedForward.backward(dy).dx).dx
dx = dh + LN₁.backward(Attention.backward(dh).dx).dx
```

上式省略了引擎、训练记录和参数梯度。[LayerNorm](layer-norm.md) 沿最后一维分别计算每个 token 的统计量，两次归一化使用独立的参数，默认 `epsilon = 1e-5`。[多头自注意力](multi-head-attention.md) 使用因果掩码。[前馈网络](feed-forward.md) 在两次线性投影之间使用 GELU 的 tanh 近似。

每次加法都在分支新生成的张量上执行。前向保留输入，反向保留上游梯度。第一条残差的结果 `h` 在第二条残差相加后即可释放。训练记录保留四个子层反向所需的缓存。

## 构造与训练

`create(engine, C, heads, rng)` 默认选择 `4C` 作为前馈隐藏宽度。可以通过 `create(engine, C, heads, hidden_dim, rng)` 显式指定。特征数、头数和隐藏宽度均须为正，`C` 必须能被头数整除。两次注意力投影和两次前馈投影按前向顺序消耗同一随机数生成器。构建多层时，连续调用 `create` 可得到独立的参数。直接复制已有块会共享参数。

下面用固定种子构建一个块。推理只需要调用 `forward`，训练使用 `forward_train` 和 `backward`。

```cpp
#include <expected>
#include <random>
#include <neuralforge/model/transformer_block.h>

using namespace neuralforge;

template<typename Engine>
EngineResult<TransformerBlock<float>::Gradients> block_example(const Engine& engine, const Tensor<float>& x, const Tensor<float>& dy) {
    std::mt19937_64 rng{5489};
    auto block = TransformerBlock<float>::create(engine, 256, 4, rng);
    if (!block) {
        return std::unexpected(block.error());
    }
    auto pass = block->forward_train(engine, x);
    if (!pass) {
        return std::unexpected(pass.error());
    }
    return block->backward(engine, *pass, dy);
}
```

实际训练时将块和 `make_parameters(engine)` 返回的参数保存在训练循环外。每次训练前向都返回独立记录。可以将 `pass.output` 移交下一层，再用原块或其共享副本反向。完成所有依赖这些记录的反向计算后，才可更新参数。

## 参数顺序

`make_parameters` 与 `Gradients::dparams` 采用相同的索引。下表中的 `F` 是前馈隐藏宽度。训练时可以逐项调用 `optimizer.step(engine, params[i], gradients.dparams[i])` 并检查返回值。

| 索引 | 参数 | 形状 |
| --- | --- | --- |
| 0, 1 | LN₁ 的 gamma、beta | `[1,C]`、`[1,C]` |
| 2, 3 | QKV 权重、偏置 | `[3C,C]`、`[3C,1]` |
| 4, 5 | 注意力输出权重、偏置 | `[C,C]`、`[C,1]` |
| 6, 7 | LN₂ 的 gamma、beta | `[1,C]`、`[1,C]` |
| 8, 9 | 前馈升维权重、偏置 | `[F,C]`、`[F,1]` |
| 10, 11 | 前馈降维权重、偏置 | `[C,F]`、`[C,1]` |

## 边界与验证

- 输入和上游梯度须与块在同一引擎上下文，连续视图允许非零偏移。批次为空时保留空形状，12 组参数梯度均为零。序列长度为零时返回 `empty_reduction`。
- CPU 支持 `float`、`double`、`f16`，Metal 支持 `float`。块通过公开引擎接口执行残差加法，可由调用方使用 [Metal 命令批处理](storage.md#metal-命令批处理)。
- [共享数值测试](../../tests/transformer_block_checks.h) 单独组合四个双精度子层，使用中心差分检查输入和全部参数的梯度。[CPU 测试](../../tests/transformer_block_test.cpp) 还覆盖因果性、零分支时的残差恒等映射、记录归属和 SGD 更新。
- 可用 [TransformerBlock 基准](../development/testing-and-performance.md#transformerblock-基准) 比较两个后端。当前块不包含 Dropout、词嵌入或输出词表投影。
