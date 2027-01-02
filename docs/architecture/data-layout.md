# 数据布局

物理存储顺序与维度的业务含义分别约定。Matrix 只认识行和列，不认识 batch、特征或 token。

## Matrix 存储

当前 Matrix 采用连续行主序，位置公式为 `offset = row * cols + col`。形状为 `(rows, cols)`，元素数为二者乘积；尺寸乘法和对应字节数必须在分配前检查。

默认形状为 `(0, 0)`。任一维度为零即为空矩阵，允许 `(0, N)` 和 `(M, 0)`，并保留指定形状。

当前 reshape 只调整形状，不能改变元素数量或元素顺序。转置会交换二维坐标，不能用 reshape 代替。非连续视图引入时必须显式记录 stride，并由算法说明是否支持。

## 网络批次布局

`Sequential` 以列为样本，输入、输出和全连接层参数采用以下形状。

| 数据 | 形状 |
| --- | --- |
| 输入 X | `(in_features, batch_size)` |
| 权重 W | `(out_features, in_features)` |
| 偏置 b | `(out_features, 1)` |
| 输出 Y | `(out_features, batch_size)` |

Linear 前向为 `Y = W × X + b`。偏置沿 batch 维扩展，每个样本使用同一组偏置。这里的“列是样本”不代表列主序存储，底层仍是行主序。

反向形状约定如下，G 表示传入的输出梯度：

- 输入梯度：`dX = transpose(W) × G`。
- 权重梯度累加：`dW += G × transpose(X)`。
- 偏置梯度累加：`db += sum(G, axis=1, keepdims=true)`。

序列层使用 `[B,T,C]`。`Linear::forward_rows` 将展平后的 `[B*T,C]` 作为输入，每行一个 token，`row = batch_index * T + time_index`。它按 `Y = X × Wᵀ + bᵀ` 投影，权重和偏置的存储约定与列样本相同。`backward_rows` 计算 `dX = G × W`、`dW = Gᵀ × X`，并沿 token 轴求和得到列向量 `db`。

[Embedding](../components/embedding.md) 从 `[V,C]` 权重表中按 `[B,T]` 的整数 ID 取行，生成连续的 `[B,T,C]`。反向沿批次和时间轴累加同一 ID 的梯度，返回与表同形的稠密梯度。词表与位置表共享特征宽度，各自的行数可以不同。

[TransformerBlock](../components/transformer-block.md) 两个残差分支的输入、输出和梯度均为连续的 `[B,T,C]`。两条直连路径逐元素相加，反向时各自保留上游梯度。

[LMHead](../components/lm-head.md) 用 `[V,C]` 权重将连续的 `[B,T,C]` 投影为 `[B,T,V]`。对输出先展平位置轴再转置，即可按 `[V,B*T]` 读取原始得分。第 `b*T+t` 列对应样本 b 的位置 t，整数标签按相同顺序排成 `[1,B*T]`。

[GPT](../components/gpt.md) 接收连续的 `[B,T]` 词 ID。每行用 `0..T-1` 查询形状为 `[block_size,C]` 的位置表。两张表的查找结果逐元素相加，经过多层因果块和最终归一化后投影为 `[B,T,V]`。反向时两张表收到同一份 `[B,T,C]` 梯度。若投影与词嵌入共享权重，模型返回两条路径求和后的一个 `[V,C]` 梯度。

[FeedForward](../components/feed-forward.md) 以视图将连续的 `[B,T,C]` 展平为 `[B*T,C]`，在 `[B*T,H]` 上执行 GELU，再投影并恢复原形状。两个权重分别为 `[H,C]` 和 `[C,H]`。

[LayerNorm](../components/layer-norm.md) 将每个前导索引对应的 `C` 个特征视为一行，参数形状为 `[1,C]`。训练缓存形状为 `[...,C+1]`，末列是各行的标准差倒数。输出和输入梯度保持 `[...,C]` 的原始形状。

## 多头矩阵布局

[批量矩阵乘法](../components/tensor.md#批量矩阵乘法) 将批次 B 和可选的头 H 放在矩阵轴之前。输入 `[B,T,H,D]` 可通过 `permute_view` 变成 `[B,H,T,D]`，每个头的行步长仍为 `H × D`。矩阵首元素的位置为 `offset + b × batch_stride + h × head_stride`，不能假定相邻的头在存储中相隔一整张矩阵。输出使用新的连续存储。

[因果缩放点积注意力](../components/attention.md) 使用同一布局。Q 和 K 共享形状 `[B,H,T,D]`，V 与输出共享形状 `[B,H,T,Dv]`。概率矩阵的最后两轴依次表示查询位置和键位置。反向分别返回 Q、K、V 各自逻辑形状的梯度。

[因果多头自注意力](../components/multi-head-attention.md) 将投影结果视为 `[B,T,H,3D]`。其中 `D = C / H`，每个头内依次存放 Q、K、V。分头只改变布局，每个头的行步长为 `3C`。合头时按批次、位置、头、特征的顺序写入新的连续存储。

## 数据集与批次遍历

[`LanguageModelDataset`](../components/language-model-dataset.md) 按窗口组织序列样本。取 B 个长度为 T 的窗口时，输入 ID 为 `[B,T]`，目标 ID 为 `[1,B*T]`，与 GPT 投影得分的列顺序一致。训练集和验证集按原始 token 切分，窗口不能跨越两段的边界。

[`TensorDataset<T, Target = T>`](../../include/neuralforge/data/tensor_dataset.h) 把输入矩阵和标签矩阵的第 `i` 列配成一个样本。`create(engine, inputs, targets)` 检查两个矩阵是否属于当前引擎、列数是否相等。输入和标签的行数可以不同。`size()` 返回样本数，`empty()` 表示样本数为零。

`TensorDataset<float>` 的输入与标签都用 `float`。`TensorDataset<float, int>` 允许用形状为 `[1, N]` 的整数张量保存类别索引。子集、划分、顺序分批和随机分批均保留标签类型。类别范围由[交叉熵](../components/cross-entropy-loss.md)根据模型输出宽度校验。

`subset(engine, start, count)` 从当前数据集的第 `start` 列开始取 `count` 个样本，索引从零开始。例如在四个样本中取 `subset(cpu, 1, 3)` 会得到原来的第 1、2、3 列。`subset(cpu, 4, 0)` 返回空集，范围越界则返回带有 `slice_out_of_bounds` 的布局错误。

`gather(engine, indices)` 对输入和标签使用同一组索引，调用 [`gather_columns`](../components/tensor.md#按索引复制列) 生成独立连续的副本。索引相对于当前数据集。例如在上面的三列子集中按 `{2, 0, 2}` 取样，得到原数据集的第 3、1、3 列和对应标签。空索引返回空数据集。

`engine` 可以是 `CpuEngine` 或 `GpuEngine`。使用 Metal 时，`TensorDataset::gather`、`for_each_shuffled_batch` 和 `train_test_split` 都在设备上复制样本。随机排列由宿主生成，每次采样只上传所需的列索引，输入和标签留在设备上。

`subset` 和顺序分批产生的视图与当前数据集共享存储，其他别名的写入对它们可见。`inputs()` 和 `targets()` 返回数据集内的只读引用。需要延长视图的生命周期时按值复制 Tensor，需要单个张量的独立副本时使用 `engine.clone()`。

[`for_each_batch`](../../include/neuralforge/data/batch.h) 支持直接传入两个张量，也可以使用 `for_each_batch(cpu, dataset, batch_size, callback)`。回调按列顺序接收两个只读张量，返回 `EngineResult<void>`。批大小必须为正，最后一批保留剩余样本。空数据集不触发回调。回调失败时停止遍历并返回原错误，之前的参数更新仍然有效。

### 随机分批

[`make_shuffled_indices(N, rng)`](../../include/neuralforge/data/shuffle.h) 生成 `[0, N)` 的随机排列。样本数为 0 或 1 时不消耗随机数。调用方在训练循环外创建 `std::mt19937_64`，每轮复用同一个生成器。固定种子可以在相同的标准库实现下重放各轮顺序。

`for_each_shuffled_batch(engine, dataset, batch_size, rng, callback)` 每次调用生成一轮排列，按批切分索引并用 `gather` 同步复制输入和标签。每个样本恰好出现一次，原始数据顺序不变。遍历过程只需保存 N 个索引和当前批次的数据。尾批、空集和回调错误的处理与顺序分批相同。

批大小为零或引擎与数据集不匹配时，函数在打乱前返回错误。打乱后若复制样本或执行回调失败，函数立即返回原错误，随机数生成器保留已推进的状态。

### 训练集与测试集划分

[`train_test_split(engine, dataset, test_count, rng)`](../../include/neuralforge/data/split.h) 将当前数据集的 N 列随机排列一次。前 `N - test_count` 列用于训练，最后 `test_count` 列用于测试。每个原始列索引恰好出现一次，输入和标签始终配对。两个结果都由 `gather` 生成，各自拥有独立的连续存储，原始数据保持不变。

`test_count` 按样本数指定，须满足 `0 < test_count < N`，否则返回 `invalid_argument`。划分成功后，调用方的随机数生成器前进一次完整排列所需的步数。校验或复制失败时返回原错误，随机数状态保持不变。

训练前划分一次，另建随机数生成器用于每轮打乱训练样本。下面的片段假设当前函数返回 `EngineResult<void>`，并且已有 `train_batch` 和 `evaluate` 两个回调。

```cpp
std::mt19937_64 split_rng{42};
std::mt19937_64 shuffle_rng{17};
const auto split = train_test_split(engine, dataset, test_count, split_rng);
if (!split) {
    return std::unexpected(split.error());
}
const auto& [train_set, test_set] = *split;
for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
    if (auto status = for_each_shuffled_batch(engine, train_set, batch_size, shuffle_rng, train_batch); !status) {
        return status;
    }
}
return evaluate(test_set);
```

运行 `./build/mse_regression --split` 可查看[完整示例](../../examples/mse_regression.cpp)。它用 4 个样本拟合 `y = 2x + 1`，每批 2 个样本，100 轮共更新 200 次。随机保留的 1 个测试样本只在更新结束后参与评估。

## 算子契约

当前 `ops::add_column_bias` 显式支持 `(M, N) + (M, 1)`。不支持的形状返回错误，不做隐式截断或猜测；逐元素表达式及 `ops::add` 仍要求形状完全相同。

对 `(M, N)`，`ops::sum_columns` 沿列轴求和（axis=1）并保留维度得到 `(M, 1)`；`ops::sum_rows` 沿行轴求和（axis=0）得到 `(1, N)`。空和为零，两者均不执行平均。

矩阵乘法明确区分覆盖输出与累加输出：`C = A × B` 和 `C += A × B` 不能共用含糊的契约。覆盖模式下，若归约维 K 为零而输出非空，输出应全零，不能保留旧缓冲内容。

每个写入接口还须说明是否允许输出与输入共享存储。未实现别名保护时，明确要求输出与输入不重叠。

## 数值与梯度

存储类型和累加类型通过 `numeric_traits` 分开。当前矩阵乘法与求和中，`double` 保持 double，F16 在 float 中计算，完整点积或求和结束后才转换回 F16（最近舍入、中点取偶数）。逐元素 F16 表达式仍在每个节点结果处转换回 F16。Matrix 可存整数，不代表所有神经网络算法都支持整数运算。

损失函数必须声明归约方式和平均的分母。`MSELoss` 按全部输出元素平均，`CrossEntropyLoss` 按当前批次的样本数平均。Layer 和 Optimizer 直接使用损失梯度，无需再次平均。

参数梯度默认累加，由训练循环显式清零。数值稳定性属于算法设计：softmax 处理大输入、交叉熵避免直接对极小概率取对数，这些规则不放进 Matrix 容器。
