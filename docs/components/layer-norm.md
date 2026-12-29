# LayerNorm

[`LayerNorm<T>`](../../include/neuralforge/nn/layer_norm.h) 沿连续张量 `[...,C]` 的最后一维归一化，返回同形张量。在 `[B,T,C]` 上，每个 token 单独计算均值和总体方差。不同位置共享缩放参数 `gamma` 和平移参数 `beta`，不会共享统计量。

## 与注意力组合

`create(engine, C)` 创建两个 `[1,C]` 参数，初值分别为 1 和 0。第三个参数 `epsilon` 默认为 `1e-5`，必须为正且有限。推理时调用 `forward`。训练时可将标准化后的输出直接传给[多头自注意力](multi-head-attention.md)。

```cpp
#include <expected>
#include <neuralforge/nn/layer_norm.h>
#include <neuralforge/nn/multi_head_attention.h>

using namespace neuralforge;

template<typename Engine>
EngineResult<LayerNorm<float>::Gradients> pre_norm_gradients(
    const Engine& engine, const LayerNorm<float>& norm, const MultiHeadAttention<float>& attention,
    const Tensor<float>& x, const Tensor<float>& dy
) {
    auto normalized = norm.forward_train(engine, x);
    if (!normalized) {
        return std::unexpected(normalized.error());
    }
    auto pass = attention.forward_train(engine, normalized->output);
    if (!pass) {
        return std::unexpected(pass.error());
    }
    auto gradients = attention.backward(engine, *pass, dy);
    if (!gradients) {
        return std::unexpected(gradients.error());
    }
    return norm.backward(engine, *normalized, gradients->dx);
}
```

上例只返回归一化层的梯度。训练两个层时也要保留注意力层的 `gradients->dparams`。每层调用一次 `make_parameters(engine)`，将同索引的参数和梯度传给 [SGD](../../include/neuralforge/optim/sgd.h)。归一化层的索引 0 对应 `gamma`，索引 1 对应 `beta`。

## 前向和反向

对每行计算以下各式。`mean` 沿特征轴取平均，`sum_rows` 沿所有前导轴求和。

```text
centered = x - mean(x)
r        = 1 / sqrt(mean(centered²) + epsilon)
z        = centered * r
y        = z * gamma + beta

g        = dy * gamma
dx       = r * (g - mean(g) - z * mean(g * z))
dgamma   = sum_rows(dy * z)
dbeta    = sum_rows(dy)
```

训练记录为每行保存 `C` 个标准化特征 `z` 和一个标准差倒数 `r`。反向可在移出 `output` 后执行，也能处理 `gamma = 0`。每次前向都有独立的记录，只能交给原层或共享参数的层副本。使用这些记录的反向全部完成后再更新参数。推理不分配训练缓存。

若只需要更新归一化层的参数，可用 `engine.layer_norm_train(x, gamma, beta, epsilon)` 获取引擎级缓存，再调用 `engine.layer_norm_parameter_gradients(pass.cache, dy)`。返回的两个梯度与完整反向的 `dparams` 顺序相同，此路径跳过 `dx` 的分配和计算。

反向计算时，即使最终梯度在类型的表示范围内，`dy * gamma` 或参数梯度的部分和也可能溢出。CPU 和 Metal 会对受影响的行或列按 2 的幂缩放后重算，再还原梯度的量级。最终梯度本身超出表示范围时，结果仍可能溢出。

## 输入约束和后端

- `C > 0`，至少有一个轴。前导维可为零，此时输出和 `dx` 为空，两组参数梯度为零。非连续视图返回 `unsupported_layout`。连续视图可以有非零偏移。
- `create(engine, gamma, beta, epsilon)` 共享两个连续、同形、互不重叠的 `[1,C]` 参数。Metal 要求参数独立分配，每次非空计算的各输入也需使用独立缓冲区。
- [CPU](../../include/neuralforge/engine/detail/layer_norm.h) 支持训练浮点类型，`f16` 使用 `float` 缓存。多线程按行计算输出和输入梯度，按特征块计算参数梯度。
- [Metal](../../src/backend/metal/layer_norm.metal) 支持 `float`。前向派发一次，反向分别按行计算 `dx`、按特征计算两组参数梯度。两类归约[独立选择内核](storage.md#metal-层归一化)。可用[命令批处理](storage.md#metal-命令批处理)合并等待。

[共享测试](../../tests/layer_norm_checks.h) 用中心差分检查三项梯度。[CPU 测试](../../tests/layer_norm_test.cpp) 覆盖与注意力的组合和 SGD 更新，[Metal 测试](../../tests/metal_layer_norm_test.cpp) 覆盖缓存偏移和共享缓冲区校验。性能测量见 [LayerNorm 基准](../development/testing-and-performance.md#layernorm-基准)。
