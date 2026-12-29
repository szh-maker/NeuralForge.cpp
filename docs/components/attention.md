# 因果缩放点积注意力

[`ScaledDotProductAttention<T>`](../../include/neuralforge/nn/scaled_dot_product_attention.h) 接收已分头的查询 Q、键 K 和值 V。每个查询只能访问同一批次、同一头中当前位置及之前的键。该组件没有可训练参数，Q、K、V 的线性投影和各头的合并由调用方负责。

| 张量 | 形状 | 用途 |
| --- | --- | --- |
| `q`、`k` | `[B,H,T,D]` | 每个位置的查询和键 |
| `v` | `[B,H,T,Dv]` | 参与加权求和的值，`Dv` 可以不同于 `D` |
| `scores`、`P` | `[B,H,T,T]` | 原始得分与归一化概率，最后一轴为键 |
| `output`、`dy` | `[B,H,T,Dv]` | 输出与上游梯度 |
| `dq`、`dk`、`dv` | 分别与 `q`、`k`、`v` 同形 | 每个输入的梯度 |

这里 `B` 为批次大小，`H` 为头数，`T` 为序列长度。已有 `[B,T,H,D]` 数据可以用 `engine.permute_view(x, {0, 2, 1, 3})` 交换中间两轴。支持同一分配中的交错切片、负步长和显式广播，详见[多头矩阵布局](../architecture/data-layout.md#多头矩阵布局)。

输入为尚未投影的 `[B,T,C]` 序列时，可以直接使用[因果多头自注意力](multi-head-attention.md) 完成投影、分头、注意力计算和合头。

## 调用

只做推理时调用 `attention.forward(engine, q, k, v)`，得到 `EngineResult<Tensor<float>>`。训练时调用 `forward_train`，保留返回的训练记录，使用 `pass->output` 计算后续结果。下面的示例给定上游梯度，演示如何取回三个输入梯度。

```cpp
#include <expected>
#include <neuralforge/nn/scaled_dot_product_attention.h>

using namespace neuralforge;

template<typename Engine>
EngineResult<ScaledDotProductAttention<float>::Gradients> attention_gradients(
    const Engine& engine, const Tensor<float>& q, const Tensor<float>& k,
    const Tensor<float>& v, const Tensor<float>& dy
) {
    const ScaledDotProductAttention<float> attention;
    auto pass = attention.forward_train(engine, q, k, v);
    if (!pass) {
        return std::unexpected(pass.error());
    }
    return attention.backward(engine, *pass, dy);
}
```

训练记录只支持移动。它保存 Q、K、V 的共享视图和前向概率，输入张量对象可以销毁，但反向结束前不能通过其他别名修改输入数据。移出 `pass.output` 后仍可反向。模型可以让多个训练记录同时存活，也可以对同一记录传入不同的 `dy`。每次返回独立的连续梯度。若输入是广播视图，调用方还需沿广播轴归约，才能得到原始张量的梯度。

## 计算和存储

前向由两次[批量矩阵乘法](tensor.md#批量矩阵乘法)和一次[因果 Softmax](softmax.md#因果-softmax) 组成。下式中的转置仅交换最后两轴。

```text
scale = 1 / sqrt(D)
S     = Q × Kᵀ
P     = causal_softmax(S, scale)
Y     = P × V

dP    = dY × Vᵀ
dS    = causal_softmax_backward(P, dP, scale)
dQ    = dS × K
dK    = dSᵀ × Q
dV    = Pᵀ × dY
```

缩放系数按 Q 的末轴计算，已包含在 `dS` 中。转置使用视图。原始得分 `S` 和 `dP` 各自在对应的 Softmax 操作后结束使用。训练记录保留的概率占 `B × H × T²` 个元素，长序列需要预留这部分存储。

CPU 支持浮点类型和 `f16`，Metal 支持 `float`。CPU 使用 `f16` 时，Q、K、V 和上游梯度仍按原始视图读取。`S`、`P`、`dP` 和 `dS` 使用 `float` 存储，避免大点积在缩放前溢出或小概率过早舍入为零。训练记录中的每个概率占 4 字节。输出和三个输入梯度在写回时才转换为 `f16`。

前向的 `P × V` 使用 `batched_weighted_sum`。每行概率对有限值做加权平均，结果在 V 的取值范围内。如果概率和与累加的舍入误差导致结果溢出，写回时按符号取该类型的有限极值。`Pᵀ` 的行和未必为 1，因此 `dV` 和其余梯度仍使用普通乘积。

在 Metal 上，可以把一次前向、反向或整个训练步骤放入调用方的 [`with_command_batch`](storage.md#metal-命令批处理) 回调中，连续编码设备运算，退出时统一等待。组件本身不创建嵌套批次。

## 输入边界

- 输入和梯度应为有限值。原始点积须在累加类型的可表示范围内。普通矩阵乘法仍会执行零权重与对应值的乘法，未来位置的 NaN 也可能经 `0 × NaN` 影响结果。
- 输入须属于同一引擎上下文。秩错误返回 `layout_error` 和 `rank_mismatch`，形状不兼容返回 `shape_mismatch`，跨上下文返回 `device_mismatch`。
- `T = 0` 返回 `empty_reduction`。`D` 或 `Dv` 为零返回 `invalid_argument`。其余维度有效时，空批次或零头数返回相应形状的空张量。
- 引擎按完整逻辑形状校验输入与输出。即使使用广播视图，Metal 的元素数也不能超过 `INT32_MAX`。无法表示的得分尺寸在分配前返回 `size_overflow`。

[CPU 测试](../../tests/attention_test.cpp) 对三个输入逐元素做中心差分。[共享测试](../../tests/attention_checks.h) 以两个位置的解析结果检查多头布局和梯度。[Metal 测试](../../tests/metal_attention_test.cpp) 还覆盖同一批命令中的前向和反向。可使用 `--layout all` 对照独立张量和打包 QKV 视图，运行命令见[注意力基准](../development/testing-and-performance.md#注意力基准)。
