# AdamW 优化器

[`AdamW<T>`](../../include/neuralforge/optim/adamw.h) 绑定一组参数，为每个参数保留一阶矩和二阶矩。整个参数组共用一个步数。创建一次后，在各批次之间复用同一个优化器。

## 在训练循环中使用

根据训练循环是否需要跨批累积梯度选择绑定方式。共享词表的 GPT 已合并查表和投影的梯度，词表只应绑定一次。

- 每批更新一次时，使用 `model.parameter_values(engine)` 返回的权重列表调用 `AdamW<T>::create_direct(engine, values, config)`。优化器只绑定权重，省去一份与权重等大的累计梯度。[两层 GPT 示例](gpt.md#下一词训练) 使用这种方式。
- 跨批累积时，使用 `model.make_parameters(engine)` 返回的参数列表调用 `AdamW<T>::create(engine, params, config)`。优化器同时绑定权重和各个 `Parameter::grad()`。

| 调用方式 | 行为 |
| --- | --- |
| `optimizer.step(engine, gradients)` | 使用当前批次的反向结果，顺序与绑定时一致 |
| `optimizer.step(engine)` | 读取已绑定的累计梯度。只绑定权重时返回 `invalid_argument`，权重、矩和步数保持不变 |
| `optimizer.step_count()` | 初始值为 0，整组更新成功后加 1 |

两种更新方式都会保留梯度。跨批累积时，在窗口开始前调用每个参数的 `zero_grad(engine)`，每批用 `accumulate_grad(engine, delta)` 累加，窗口结束时调用一次 `step(engine)`。如果目标是整个窗口的平均梯度，需要按各批有效样本数对批平均梯度加权。

优化器可移动，禁止复制。它共享创建时绑定的存储，独立持有两份矩。销毁参数列表不影响更新。更换模型或重新分配参数存储后需要重新绑定。只加载模型权重无法恢复优化器的矩和步数。

## 保存和恢复状态

`optimizer.state(engine, values)` 校验参数数量、形状、存储和绑定顺序，返回独立的宿主快照 `AdamWState<T>`。对 GPT，传入 `model.parameter_values(engine)` 成功返回的张量列表。快照保留原始配置、已完成步数、升序免衰减下标和两份矩。数组按绑定顺序先放全部一阶矩，再放全部二阶矩，元素类型为 `accumulator_t<T>`。

恢复时可用 `AdamW<T>::from_state_direct(engine, values, state)` 只绑定权重，或用 `AdamW<T>::from_state(engine, params, state)` 同时绑定累计梯度。两者都要求按原顺序恢复参数，调用方负责核对各张量形状。优化器检查总元素数和配置，拒绝非有限矩、负二阶矩以及非法的免衰减下标，随后创建执行计划并将矩写入计划已绑定的存储。下一次更新使用 `state.step + 1` 做偏差修正。快照不含权重和累计梯度。使用[训练断点](serialization.md#gpt-训练断点)可以一起保存 GPT 权重和 AdamW 状态。

## 超参数和更新公式

`AdamWConfig` 的数值字段用 `double` 表示。创建时检查有限性和累加类型的表示范围。

| 字段 | 默认值 | 约束 |
| --- | ---: | --- |
| `learning_rate` | 0.001 | 正数 |
| `beta1` | 0.9 | 转换后位于 `[0,1)` |
| `beta2` | 0.999 | 转换后位于 `[0,1)` |
| `epsilon` | 1e-8 | 正数，加在开方结果之外 |
| `weight_decay` | 0.01 | 非负数，衰减乘数须有限 |
| `fuse_parameters` | `false` | 布尔值，控制是否请求多参数融合 |

第 `t` 步使用梯度 `g` 计算两个矩。初始的 `m` 和 `v` 均为零。权重衰减直接作用于更新前的 `w`，两份矩只由梯度和历史状态决定。

```text
m = beta1 * m + (1 - beta1) * g
v = beta2 * v + (1 - beta2) * g²
m_hat = m / (1 - beta1^t)
v_hat = v / (1 - beta2^t)
w = (1 - learning_rate * weight_decay) * w
    - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
```

默认对全部参数施加衰减。传入第四个参数 `no_decay` 可排除指定下标。比如当参数依次为一个 Linear 的权重和偏置时，以下配置仅对权重施加衰减，偏置仍会接受梯度更新。

```cpp
const std::array<std::size_t, 1> no_decay{1};
auto optimizer = neuralforge::AdamW<float>::create(engine, params, {.learning_rate = 3e-4}, no_decay);
```

## 多参数融合

默认逐个张量更新。模型有多个参数时，可以在创建优化器时启用整组更新。CPU 和 Metal 共用以下配置。只有一个参数时仍走原来的单张量路径。

```cpp
auto optimizer = neuralforge::AdamW<float>::create(engine, params, {.learning_rate = 3e-4, .fuse_parameters = true}, no_decay);
```

各个参数保留自己的形状、存储和衰减设置。绑定了累计梯度时，`step(engine)` 与 `step(engine, gradients)` 可以交替使用。用 [`--fusion both` 基准](../development/testing-and-performance.md#对比-adamw-多参数更新) 对比同一后端融合前后的每步耗时。

### CPU 多参数融合

引擎将整组参数按每块 2048 个元素划分任务，创建时缓存每块的起始参数和偏移。一个块可以跨越多个小张量，大张量也可以由多个线程分段更新。每步直接读写原有存储，无需拼接权重、梯度或矩。

整组至少有 16384 个元素且启用了多线程时，每步只调用一次 `CpuExecutor::parallel_for`。单线程、总量较小或执行器忙碌时按相同分块串行执行。

### Metal 多参数融合

支持 Tier 2 Argument Buffers 的 Metal 设备在 macOS 13 或更高版本上可将整组更新合并为一次派发。设备能力不足或超出融合索引范围时，仍可逐个张量更新。支持融合的设备如果编译管线失败，创建优化器会返回错误。

引擎在创建时缓存参数和两份矩的地址、每个参数的衰减设置和线程组分块表。只有绑定了累计梯度时才会缓存其地址。使用 `step(engine, gradients)` 时，每步单独记录梯度地址，因此同一命令批次内可以切换梯度。

## 参数与梯度的重叠检查

CPU 和 Metal 共用同一套检查，开启或关闭融合都生效。创建优化器时，引擎为 P 个参数建立[可写区间索引](../../include/neuralforge/engine/detail/tensor_interval.h)。每项记录底层分配的标识和布局覆盖的首尾元素。只有索引按分配和起点排序，参数顺序和 `no_decay` 下标保持不变。

相邻的可写区间不能重叠。确认这一点后，对每个梯度二分查找插入位置，只需检查左右两个相邻区间。只读梯度之间允许重叠。创建索引和校验绑定梯度共需 O(P log P) 时间，索引占用 O(P) 空间。

- `step(engine)` 复用创建时的检查结果，每步只需确认执行上下文。
- `step(engine, gradients)` 逐项检查上下文、布局和形状，并查询同一份索引。整组预检为 O(P log P)，查询期间不分配临时存储。

## 引擎与错误处理

- CPU 支持 `f16`、`float` 和 `double`。`f16` 用 `float` 计算并保存两份矩，写回权重时舍入。Metal 支持 `float`。两端都在一次遍历中更新一个参数及其两份矩。
- 参数列表和各个参数须非空。张量须连续且属于同一引擎上下文。允许同一分配中的互不重叠切片。直接传入的梯度须与对应参数同形，多个参数可以读取同一份梯度。
- `create`、`create_direct` 和 `step` 返回 `EngineResult`。整组梯度在写入前校验。数量、形状、布局、归属或写入重叠检查失败时，不改变权重、矩或步数。不会额外扫描梯度中的非有限值。
- Metal 上可以将反向和整组更新放进同一次 [`with_command_batch`](storage.md) 回调。组内的步数随命令编码推进，调用方还须检查外层返回值。使用 [`with_deferred_metrics`](storage.md#metal-延迟汇总) 时，首个参数更新前会收集待验证的统计。标签校验失败会阻止本步更新。设备执行失败时，已提交的写入无法回滚。

常规训练使用原公式，Metal 默认使用逐张量标量内核。[集成测试](../../tests/adamw_integration_checks.h) 通过下一词交叉熵验证优化器与 GPT 的配合。

[AdamW 基准](../development/testing-and-performance.md#adamw-基准) 单独测量更新耗时。CPU 和 Metal 均可用 `--formula all` [对比原公式、预计算和等量访存](../development/testing-and-performance.md#对比-adamw-公式和访存开销)。使用 `--backend metal --kernel all` 可以[对比标量和 float4 内核](../development/testing-and-performance.md#对比-adamw-的-metal-内核)。追加 `--threadgroup all` 可以[比较不同线程组尺寸](../development/testing-and-performance.md#对比-adamw-的线程组尺寸)。这些选项仅用于基准。
