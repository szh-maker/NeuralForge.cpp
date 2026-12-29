# 因果多头自注意力

[`MultiHeadAttention<T>`](../../include/neuralforge/nn/multi_head_attention.h) 接收连续张量 `[B,T,C]`，返回同形的连续张量。`B` 为批次大小，`T` 为序列长度，`C` 为特征数，`H` 为头数。每头宽度 `D = C / H`。每个位置只能读取当前及之前的位置。

## 调用

`create(engine, C, H)` 按顺序初始化 QKV 投影和输出投影。两次投影都使用 Xavier 均匀分布和零偏置。可传入第四个参数 `std::mt19937_64&` 复现实验。推理直接调用 `layer.forward(engine, x)`。训练时，参数只需绑定一次。

```cpp
#include <cstddef>
#include <expected>
#include <neuralforge/nn/multi_head_attention.h>
#include <neuralforge/optim/sgd.h>

using namespace neuralforge;

template<typename Engine>
EngineResult<void> attention_step(
    const Engine& engine, const MultiHeadAttention<float>& layer,
    MultiHeadAttention<float>::Parameters& params, const Tensor<float>& x,
    const Tensor<float>& dy, const SGD<float>& optimizer
) {
    auto pass = layer.forward_train(engine, x);
    if (!pass) {
        return std::unexpected(pass.error());
    }
    auto g = layer.backward(engine, *pass, dy);
    if (!g) {
        return std::unexpected(g.error());
    }
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (auto status = optimizer.step(engine, params[i], g->dparams[i]); !status) {
            return status;
        }
    }
    return {};
}
```

示例假定调用方已通过 `layer.make_parameters(engine)` 取得 `params`，并提供与输出同形的上游梯度 `dy`。连接其他层时，用 `pass->output` 继续前向，把 `g->dx` 传回上一层。Metal 可将整个步骤放进 [`with_command_batch`](storage.md#metal-命令批处理)，在回调结束时统一等待。

## 参数与布局

`make_parameters` 和 `backward` 的 `dparams` 顺序相同。每组参数值与层共享存储，各自有独立的梯度缓冲区。

| 索引 | 参数 | 形状 |
| --- | --- | --- |
| 0 | QKV 权重 | `[3C,C]` |
| 1 | QKV 偏置 | `[3C,1]` |
| 2 | 输出权重 | `[C,C]` |
| 3 | 输出偏置 | `[C,1]` |

使用已有权重时，调用 `create(engine, qkv, output, H)` 共享两个 `Linear<T>` 的参数。训练参数须连续且彼此不重叠。QKV 权重和偏置的行按头交错排列。例如两个头的顺序为 `Q₀ K₀ V₀ Q₁ K₁ V₁`，每段各占 `D` 行。导入按 `Q₀ Q₁ K₀ K₁ V₀ V₁` 排列的数据时，需要先对权重和偏置做相同的行重排。

1. 将 `[B,T,C]` 视为 `[B*T,C]`，用 `Linear::forward_rows` 一次生成 `[B*T,3C]`。
2. 将投影结果视为 `[B,T,H,3D]`，置换中间两轴，再沿末轴切出三个共享存储的 `[B,H,T,D]` 视图。
3. [缩放点积注意力](attention.md) 对每个头独立计算因果注意力。`merge_heads` 将结果重排到连续的 `[B,T,C]`，最后执行输出投影。
4. 反向先对输出投影求导，将输入梯度按头切分为视图。注意力反向返回 `dQ`、`dK`、`dV`，`pack_qkv` 按原来每头的行序将它们写入同一个张量，再对 QKV 投影求导。

训练记录保存输入视图、打包的 QKV、注意力概率和合头结果。概率占 `B × H × T²` 个累加类型元素。记录可移动，移出 `output` 后仍可用于反向。只有原层或共享副本能使用这份记录。所有依赖同一组参数的反向完成前，输入和参数须保持不变。

## 边界与验证

- `C`、`H` 必须为正，且 `C` 能被 `H` 整除。`T = 0` 返回 `empty_reduction`。`B = 0` 返回空输出和空输入梯度，四项参数梯度均为零。
- 输入和 `dy` 必须属于当前引擎，支持带偏移的连续视图。非连续布局返回 `unsupported_layout`。其他数值约束见[注意力输入边界](attention.md#输入边界)。
- CPU 支持 `f16`、`float`、`double`，Metal 使用 `float`。该层可独立调用，当前 `Sequential` 仍接收二维列样本。

[共享测试](../../tests/multi_head_attention_checks.h) 用两位置的独立解析公式计算前向，再逐项检查输入和四组参数的数值梯度。[CPU 测试](../../tests/multi_head_attention_test.cpp) 还检查因果隔离、参数更新和输入边界。[Metal 测试](../../tests/metal_multi_head_attention_test.cpp) 在同一批命令中执行训练前向和反向。性能测量见[多头注意力基准](../development/testing-and-performance.md#多头注意力基准)。
