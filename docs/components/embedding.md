# Embedding

[`Embedding<T>`](../../include/neuralforge/nn/embedding.h) 将连续的整数 ID 张量映射为向量序列。词嵌入和可学习的绝对位置嵌入各建一张表。两张表的特征宽度相同，行数分别由词表大小和最大位置数决定。

| 数据 | 形状 | 含义 |
| --- | --- | --- |
| `weight` | `[V,C]` | 每行一个可训练向量 |
| `ids` | `[B,T]` | `Tensor<std::size_t>`，每个值小于 V |
| `output`、`dy` | `[B,T,C]` | 每个位置的向量和上游梯度 |
| `dweight` | `[V,C]` | 与参数同形的稠密梯度 |

前向将 `weight[ids[b,t],:]` 复制到 `output[b,t,:]`。反向将所有引用同一行的位置梯度相加。比如 ID 为 `[2,0,2]` 时，第 2 行收到第 0 和第 2 个位置的梯度之和，第 1 行为零。离散 ID 没有梯度。

## 组合词向量和位置向量

下面将形状一致的两组 ID 转成 [TransformerBlock](transformer-block.md) 的输入。每条序列的绝对位置可以从 0 排到 T−1。批次内相同位置使用相同的 ID，因此位置表的梯度会跨样本累加。

```cpp
#include <cstddef>
#include <expected>
#include <utility>
#include <neuralforge/nn/embedding.h>

using namespace neuralforge;

template<typename Engine>
EngineResult<Tensor<float>> embed_input(
    const Engine& engine, const Embedding<float>& words, const Embedding<float>& positions,
    const Tensor<std::size_t>& token_ids, const Tensor<std::size_t>& position_ids
) {
    auto x = words.forward(engine, token_ids);
    if (!x) {
        return std::unexpected(x.error());
    }
    auto p = positions.forward(engine, position_ids);
    if (!p) {
        return std::unexpected(p.error());
    }
    if (auto status = engine.add_inplace(*x, *p); !status) {
        return std::unexpected(status.error());
    }
    return x;
}
```

- `Embedding<float>::create(engine, V, C, rng)` 按 `Normal{0., 0.02}` 初始化。可以传入同一个随机数生成器依次创建两张表。也可以用 `create(engine, weight)` 共享已有连续矩阵。
- `make_parameters(engine)` 返回单元素数组，参数值与层共享，梯度缓冲独立。复制层共享同一张表。创建词表和位置表时分别调用 `create`。
- 训练时两张表分别调用 `forward_train`。训练记录持有 ID 快照，因此可复用输入缓冲、移走输出并原地相加。两张表的 `backward` 接收各自的记录和同一个块输入梯度 `dx`，返回各自的权重梯度。完整用例见[联合测试](../../tests/embedding_checks.h)。

## 复用已校验的 ID

`forward(engine, ids)` 和 `engine.embedding_backward(weight, ids, dy)` 每次检查原始 ID。训练时，`forward_train(engine, ids)` 自动准备一次独立的 [EmbeddingIds](../../include/neuralforge/engine/engine.h) 快照，前向和反向共用它。原始张量后续被改写也不会影响训练记录。

位置 ID 等固定输入可以在循环外准备一次，再将快照传给 `forward` 或 `forward_train`。使用新 ID 时需要重新准备。快照的副本共享只读数据，同一引擎上下文内行数相同的表可以复用它，列数可以不同。跨上下文返回 `device_mismatch`，词表行数不匹配返回 `invalid_argument`。

```cpp
auto prepared = engine.prepare_embedding_ids(positions.weight(), position_ids);
if (!prepared) {
    return std::unexpected(prepared.error());
}
auto p = positions.forward(engine, *prepared);
```

## 边界与后端

V 和 C 必须为正。B 或 T 为零时保留输出的空形状，权重梯度全部为零。各张量须来自同一个引擎上下文，连续视图允许非零偏移。ID 越界返回 `invalid_argument`，非连续布局返回 `unsupported_layout`。

[CPU 引擎](../../include/neuralforge/engine/cpu_engine.h) 按 ID 将位置分组，不同任务负责不同的权重行。同一行按输入顺序累加。`f16` 使用 `float` 累加，写回时转换一次。

[Metal 内核](../../src/backend/metal/embedding.metal) 支持 `float`。原始 ID 路径在设备端检查 64 位 ID 并同步读取越界标志。准备快照会在宿主端访问共享存储并检查复制后的值，可能等待当前批次此前的命令。把准备步骤放在 `with_command_batch` 外，批次中的快照调用即可合并提交。单独调用仍遵守引擎的同步语义。

Metal 反向先在同一命令缓冲区内清零整张梯度表，再根据 ID 的使用方式选择内核。

- `atomic` 通过比较并交换累加每个位置的梯度。原始 ID 始终走这条路径。快照未分组时也使用它，省去重复校验。
- `grouped` 使用快照中的分组索引。每个线程组独占一个 ID 的最多 32 个相邻特征，按位置分摊求和后，每个特征只写回一次。索引与特征宽度无关，随快照一起复用和释放。

[自动选择](../../src/backend/metal/embedding_plan.h) 在同一 ID 出现至少 128 次且占全部位置的比例 **达到或超过 50%** 时分组。例如 128 次出现在 256 个位置中会分组，出现在 257 个位置中则采用原子累加。这个阈值依据当前机器的热点基准设定，其他设备和形状的性能分界可能不同。

宿主端先用投票筛选候选 ID，再核实出现次数。低重复率输入无需分配索引。启用分组时，热点位置按输入顺序直接写入首段，其余位置按 ID 和原位置排序。所有 ID 相同时直接生成连续位置。设位置数为 N，不同 ID 数为 G，混合输入使用 `8 × N` 字节的临时排序数组，快照额外保留 `4 × (1 + 3G + N)` 字节的设备索引。索引过大、额外内存不足或分组管线不可用时自动回退到原子累加。

两种算法的浮点加法顺序可能不同，结果末位可能有差异。可用 [Embedding 基准](../development/testing-and-performance.md#embedding-基准) 对比分组准备、反向执行和宿主等待的耗时。
