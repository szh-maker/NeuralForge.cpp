# GELU 与 FeedForward

[`FeedForward<T>`](../../include/neuralforge/nn/feed_forward.h) 在每个 token 上应用相同的两次线性投影，中间使用 [GELU](../../include/neuralforge/nn/gelu.h)。它保持输入的批次、序列长度和特征数。不同位置共享权重，计算过程中不会混合位置。

## 创建和训练

`create(engine, C)` 选择隐藏宽度 `H = 4C`，也可显式传入正整数 `H`。两次投影都使用 Xavier 均匀初始化和零偏置。传入同一个随机数生成器可按构建顺序初始化多层。若已有两个 [Linear](../../include/neuralforge/nn/linear.h)，用 `create(engine, up, down)` 共享其参数。

```cpp
#include <expected>
#include <random>
#include <neuralforge/nn/feed_forward.h>

using namespace neuralforge;

template<typename Engine>
EngineResult<FeedForward<float>::Gradients> gradients(const Engine& engine, const FeedForward<float>& ffn, const Tensor<float>& x, const Tensor<float>& dy) {
    auto pass = ffn.forward_train(engine, x);
    if (!pass) {
        return std::unexpected(pass.error());
    }
    return ffn.backward(engine, *pass, dy);
}
```

推理使用 `forward(engine, x)`。训练记录保存输入视图、激活前的值和激活结果。可以移出 `pass.output`，其余缓存依然可用于反向。记录属于创建它的层及其共享副本，反向结束前须保持输入和参数不变。

| 参数和梯度索引 | 参数 | 形状 |
| --- | --- | --- |
| 0 | `up.weight` | `[H,C]` |
| 1 | `up.bias` | `[H,1]` |
| 2 | `down.weight` | `[C,H]` |
| 3 | `down.bias` | `[C,1]` |

训练前调用一次 `make_parameters(engine)`。四个参数须连续且互不重叠。将同一索引的参数及 `gradients.dparams[i]` 交给 [SGD](../../include/neuralforge/optim/sgd.h)。`gradients.dx` 与输入同形。

## 数据布局

连续的 `[B,T,C]` 输入通过视图展平为 `[B*T,C]`，允许非零偏移。两个投影分别使用 `Linear::forward_rows` 和 `Linear::backward_rows`。最后将输出和输入梯度恢复为 `[B,T,C]`。反向时会分别核对批次和序列长度，`[2,3,C]` 和 `[3,2,C]` 不能互换。批次或序列长度为零时，输出和输入梯度为空，参数梯度为零。

```text
Z = X W_upᵀ + b_upᵀ
A = GELU(Z)
Y = A W_downᵀ + b_downᵀ

dA = dY W_down
dZ = dA ⊙ GELU′(Z)
dX = dZ W_up
```

归一化和残差连接由上层组合。一个 Pre-LN 结构可以先计算 `h = x + Attention(LayerNorm₁(x))`，再计算 `y = h + FeedForward(LayerNorm₂(h))`。[组合测试](../../tests/feed_forward_test.cpp) 用中心差分核对这两个残差分支合并后的输入梯度。

## GELU

独立使用 `GELU<T>{}.forward(engine, x)` 与 `backward(engine, x, dy)` 时，输入和上游梯度为同形二维矩阵。支持转置、切片和广播视图。反向需要激活前的输入。当前版本采用 tanh 近似。

```text
u = sqrt(2/π) × (x + 0.044715 x³)
GELU(x) = x × (1 + tanh(u)) / 2
p = sigmoid(2u)
GELU′(x) = p + 2x × sqrt(2/π) × (1 + 3 × 0.044715 x²) × p × (1 − p)
```

[CPU](../../include/neuralforge/engine/detail/gelu.h) 和 [Metal](../../src/backend/metal/activation.metal) 都用 `exp(-2|u|)` 计算两个互补概率，保留负值尾部的小梯度。零点导数为 0.5。输入为 NaN 时传播 NaN，零导数会屏蔽非有限的上游梯度。CPU 支持 `float`、`double` 和以 `float` 计算的 `f16`。Metal 支持 `float`。

[数值测试](../../tests/feed_forward_checks.h) 对照独立的双精度公式，检查输入和四个参数的梯度。[性能基准](../development/testing-and-performance.md#feedforward-基准) 分别测量推理前向和完整反向。
