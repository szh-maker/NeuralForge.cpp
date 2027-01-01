# GPT

[`GPT<T>`](../../include/neuralforge/model/gpt.h) 把一批词 ID 转成每个位置的下一词得分。每个样本的注意力只看当前位置和之前的词。CPU 支持 `f16`、`float` 和 `double`，Metal 支持 `float`。

```text
词 ID [B,T] → 词嵌入   [B,T,C] ─┐
                                + → L 个因果块 → LayerNorm → LMHead → 原始得分 [B,T,V]
位置 0…T-1 → 位置嵌入 [B,T,C] ─┘
```

## 配置与初始化

[`GPTConfig`](../../include/neuralforge/model/gpt_config.h) 只包含模型结构。调用 `GPT<float>::create(engine, config, rng)` 时，模型先校验配置，再依次初始化两张嵌入表、各个 [TransformerBlock](transformer-block.md)、最后的 [LayerNorm](layer-norm.md) 和 [LMHead](lm-head.md)。每个块独立初始化。复制模型会共享已有参数。

| 字段 | 含义与约束 |
| --- | --- |
| `vocab_size` | 词表行数 V，词 ID 范围为 `[0,V)` |
| `block_size` | 可学习位置表的行数 S，输入长度满足 `1 ≤ T ≤ S` |
| `num_layers` | 因果块数量 L |
| `num_heads` | 注意力头数 H |
| `embed_dim` | 特征宽度 C，必须能被 H 整除 |
| `hidden_dim` | 前馈隐藏宽度 D，默认值 0 会展开成 `4C` |
| `tie_weights` | 默认为 `true`，词嵌入和输出投影共享一张 `[V,C]` 表 |

前五项均须为正。创建后可通过 `config()` 读取实际配置。`parameter_count()` 返回独立的可训练标量数。共享词表时，参数总数为 `(V + S) × C + L × (4C² + 2CD + 9C + D) + 2C`。使用独立投影时再加 `V × C`。

## 下一词训练

先将每个样本的输入和目标错开一个位置，再按样本顺序展平目标。比如两个样本分别为 `[0,1,2,4]` 和 `[2,1,3,0]`，输入为 `[[0,1,2],[2,1,3]]`，目标为 `[[1,2,4,1,3,0]]`。每个样本的位置都从 0 开始。

下面的 CPU 示例在同一小批数据上训练 10 步。每步将交叉熵返回的梯度直接送入模型，按顺序更新一次全部参数。

```cpp
#include <array>
#include <cstddef>
#include <cstdio>
#include <random>

#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/optim/sgd.h>

int main() {
    using namespace neuralforge;
    auto cpu = CpuEngine::create();
    auto input_shape = Shape::create({2, 3});
    auto target_shape = Shape::create({1, 6});
    auto optimizer = SGD<float>::create(0.01f);
    if (!cpu || !input_shape || !target_shape || !optimizer) {
        return 1;
    }
    std::mt19937_64 rng{19};
    GPTConfig config{.vocab_size = 5, .block_size = 4, .num_layers = 2, .num_heads = 2, .embed_dim = 16};
    auto model = GPT<float>::create(*cpu, config, rng);
    auto ids = cpu->from_host<std::size_t>(*input_shape, std::array<std::size_t, 6>{0, 1, 2, 2, 1, 3});
    auto labels = cpu->from_host<std::size_t>(*target_shape, std::array<std::size_t, 6>{1, 2, 4, 1, 3, 0});
    if (!model || !ids || !labels) {
        return 1;
    }
    auto params = model->make_parameters(*cpu);
    if (!params) {
        return 1;
    }
    const CrossEntropyLoss<float> loss;
    for (int step = 1; step <= 10; ++step) {
        auto pass = model->forward_train(*cpu, *ids);
        if (!pass) {
            return 1;
        }
        auto scores = model->logits_view(*cpu, pass->output);
        if (!scores) {
            return 1;
        }
        auto batch = loss.forward_backward(*cpu, *scores, *labels);
        if (!batch) {
            return 1;
        }
        auto grads = model->backward_columns(*cpu, *pass, batch->gradient);
        if (!grads) {
            return 1;
        }
        for (std::size_t i = 0; i < params->size(); ++i) {
            if (!optimizer->step(*cpu, (*params)[i], (*grads)[i])) {
                return 1;
            }
        }
        std::printf("step %d  loss %.6f\n", step, batch->loss);
    }
}
```

## 前向和反向约定

- `forward(engine, ids)` 只返回连续的 `[B,T,V]` 得分。`forward_train` 还保存每层的训练记录和 ID 快照。调用方可以复用原始 ID 存储或移走 `pass.output`。需要同一份记录的所有反向计算都应在参数更新前完成。
- `logits_view` 将得分转成与原输出共享存储的 `[V,B*T]` 视图。[交叉熵](cross-entropy-loss.md) 对全部位置取平均，`backward_columns` 直接接受它的列布局梯度。已有连续的 `[B,T,V]` 上游梯度时调用 `backward`。
- 两种反向入口只返回参数梯度。顺序为词嵌入、位置嵌入、从第一层到最后一层各 12 项、最后归一化的缩放和平移、可选的独立投影权重。与 `make_parameters` 一一对应。共享模式共 `12L + 4` 项，第一项已合并查表和投影梯度。独立模式共 `12L + 5` 项。
- 输入须为同一引擎上下文的连续 `Tensor<std::size_t>`，允许非零偏移。无效词 ID 返回 `invalid_argument`，空序列返回 `empty_reduction`，超过位置表长度返回 `shape_mismatch`。空批次保留空输出并产生零参数梯度，计算平均交叉熵需要非空批次。

[模型测试](../../tests/gpt_checks.h) 对照手动组合的两层双精度网络，逐个参数进行中心差分。可运行 [GPT 基准](../development/testing-and-performance.md#gpt-基准) 比较 CPU 和 Metal 的前向、反向耗时与误差。
