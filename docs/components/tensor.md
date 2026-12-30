# Tensor 与 CPU 引擎原型

[公共 CpuEngine](../../include/neuralforge/engine/cpu_engine.h) 提供 `create()`、`zeros<T>()`、`generate<T>()`、`from_host<T>()`、`reshape_view()`、`transpose_view()`、`permute_view()`、`slice_view()`、`broadcast_view()`、`read()`、`write()`、`clone()`、`copy_from()`、`gather_columns()`、`matmul()`、`batched_matmul()`、`batched_matmul_as<Out>()`、`batched_weighted_sum()`、[`merge_heads()`、`pack_qkv()`](#合头与打包)、`add_column_bias()`、`sum_columns()`、`where_positive()`、`zero_inplace()`、`add_inplace()` 和 `add_scaled_inplace()`。

`generate<T>(shape, generator)` 先分配连续存储，再按行主序逐元素调用同一宿主生成器并完整写入。标量调用一次，空张量或分配失败时不调用。引擎不复制生成器，生成器和类型转换抛出的异常直接向上传播。[参数初始化器](initializer.md) 通过这个接口生成权重，无需额外的宿主数组。

调用 `CpuEngine::device()` 前须保证 `valid()` 为真。引擎和它创建的 Tensor 都报告 `DeviceInfo{BackendKind::cpu, 0}`。每次 `create()` 独立创建上下文，复制引擎则共享同一个上下文。详见[设备身份与资源生命周期](storage.md#设备身份与资源生命周期)。

### 公共引擎的宿主读写

`from_host<T>(shape, values)` 先检查元素数，再同步复制到新建的连续 Tensor。调用返回后，宿主数组可以修改或销毁。`reshape_view` 保留逻辑元素顺序，`transpose_view` 交换二维张量的两个轴。`slice_view(input, axis, start, count, step)` 沿指定轴选取 `count` 个元素，负步长表示反向读取。`broadcast_view(input, target)` 从右侧对齐各轴，扩展轴的步长为零。这些视图都共享原 Tensor 的存储，各自持有布局。

`read` 按逻辑行主序复制元素，连续布局整段复制，非连续布局按步长读取。`write` 要求连续布局，写入连续行切片只更新原 Tensor 的对应行。对非空广播视图写入时，若某个轴长度大于一且步长为零，多个逻辑位置会指向同一元素，`write` 返回 `EngineErrorCode::overlapping_write` 并保留原值。两个操作都要求缓冲区长度等于 `shape.numel()`。标量传一个元素，零元素形状传空 span。长度或上下文校验失败时，目标保留原值。相应的[公共接口测试](../../tests/cpu_engine_test.cpp) 随默认测试运行。

`check_write_layout(layout)` 只检查布局是否允许直接写入，便于调用方在分配缓冲前拒绝广播和非连续目标。CPU 和 Metal 的 `write_many<T>(outputs, values)` 都按目标顺序写入，要求 `values` 的总长度恰好等于所有目标的元素数之和。引擎在第一次写入前校验全部目标的上下文、布局、总长度和重叠区间。若多个目标共享存储，重叠部分的待写数据须逐位相同，否则返回 `overlapping_write`。失败时所有目标均保留原值。[加载权重](serialization.md) 使用这一接口一次写回整个模型。

### 原地清零与累加

`cpu.zero_inplace(dst)` 清零目标区间，`cpu.add_inplace(dst, src)` 将同形源张量逐元素加到目标上。`cpu.add_scaled_inplace(dst, src, alpha)` 对满足 `TrainingValue` 的类型执行 `dst += alpha * src`。缩放因子与乘加运算使用 `accumulator_t<T>`，因此 `f16` 在 `float` 中完成乘加后才写回，`double` 保持双精度。

所有张量须属于当前上下文，目标必须连续。两种加法都要求源和目标同形。连续区间完全重合或互不相交时可以直接累加。浮点源从独立存储的一行连续元素广播到多行时，可直接重复读取该行。对于其他非连续源和错位重叠的视图，引擎先按逻辑顺序复制源值。校验或复制失败时，目标保持原值。

对除 `bool` 外的整数，`cpu.add_inplace` 在写入前检查所有元素。只要有一个和超出元素类型的表示范围，就返回 `arithmetic_overflow`，整个目标张量保持原值。这也适用于用 `std::size_t` 累加混淆矩阵的场景。`gpu.add_inplace` 仅支持 `float`。

### 深拷贝与二维矩阵乘法

`cpu.check_matrix(input)` 检查张量是否有效、是否属于当前上下文、秩是否为二。它接受非连续视图，检查过程不分配张量。

`source.clone(input)` 在源 CPU 上下文创建独立副本。`target.copy_from(source, input)` 由源引擎读取输入，在目标 CPU 上下文分配副本。两者都保留输入形状，按逻辑行主序将元素复制到偏移为零的连续存储。复制后可以分别修改源张量和副本。

`cpu.matmul(left, right)` 接受当前上下文中形状为 `{M, K}` 和 `{K, N}` 的同类型二维张量，返回独立、连续的 `{M, N}` 张量。秩不为二时返回 `layout_error` 并保留 `LayoutError::rank_mismatch`，内维不匹配时返回 `shape_mismatch`。当 `K == 0` 时结果全零。当 `M == 0` 或 `N == 0` 时直接返回对应形状的空张量。

[CPU 乘法内核](../../include/neuralforge/engine/detail/matmul.h) 按视图的偏移和有符号步长读取输入，直接写入连续输出。对于 `float`，内核每次计算 4 行、16 列的结果，沿 K 轴每次取最多 64 项。右侧小块按行排好后可在多行之间复用，转置、反向切片与广播输入也无需整张复制。`double` 的列块宽度为 8。每个点积都按原有 K 顺序累加，不足整块的行列单独处理。`f16` 使用单精度完成整个点积后再写回。

对除 `bool` 外的整数，CPU 直接按张量布局读取输入。`matmul` 检查点积的每个乘积和中间和，`add_column_bias` 检查每次偏置加法，`sum_columns` 检查每次累加。任一步超出元素类型的表示范围都返回 `arithmetic_overflow`，输入保持原值，调用方不会收到部分结果。直接调用 [Matrix 算子](matrix-ops.md) 时仍由调用方保证整数运算可表示。

### 批量矩阵乘法

`engine.batched_matmul(left, right)` 对末两轴执行矩阵乘法，为每个批次和头独立计算结果。CPU 与 [Metal](storage.md#metal-矩阵运算) 共用以下形状规则。

| 左输入 | 右输入 | 连续输出 |
| --- | --- | --- |
| `[B,M,K]` | `[B,K,N]` | `[B,M,N]` |
| `[B,H,M,K]` | `[B,H,K,N]` | `[B,H,M,N]` |

输入必须来自同一引擎上下文。两侧秩不同或秩超出三维和四维时返回 `layout_error` 并保留 `rank_mismatch`。批次、头数或内维不匹配时返回 `shape_mismatch`。要让多个头共用一组键，可先用 `broadcast_view` 将 `[B,1,T,D]` 显式扩展为 `[B,H,T,D]`。空批次和空输出保留形状，空内积返回全零。

`engine.batched_matmul_as<Out>(left, right)` 显式指定结果类型，沿用上述形状和上下文检查。除同型乘积外，CPU 还支持两种组合，用于[因果缩放点积注意力](attention.md)。

| 左输入 | 右输入 | 结果 | 用途 |
| --- | --- | --- | --- |
| `f16` | `f16` | `float` | 保留原始得分和概率梯度 |
| `float` | `f16` | `f16` | 用单精度中间结果计算输入梯度，点积完成后再舍入 |

`engine.batched_weighted_sum(weights, values)` 要求权重的每行是概率分布。调用方保证这个前提，内核不逐行验证。值类型为 `T` 时，权重使用 `accumulator_t<T>`，输出为 `T`。有限值加权平均因舍入溢出时，结果限制到该类型的有限范围。普通批量乘法保持原有溢出行为。

`permute_view(input, axes)` 让输出的第 i 轴对应输入的第 `axes[i]` 轴。每个轴须出现一次，操作只改变形状和步长。下面的函数从 `[B,T,H,D]` 布局计算每个头的原始相关性得分 `[B,H,T,T]`，省去重排数据的拷贝。

```cpp
template<typename Engine>
neuralforge::EngineResult<neuralforge::Tensor<float>> attention_scores(const Engine& engine, const neuralforge::Tensor<float>& q, const neuralforge::Tensor<float>& k) {
    auto queries = engine.permute_view(q, {0, 2, 1, 3});
    if (!queries) {
        return std::unexpected(queries.error());
    }
    auto keys_t = engine.permute_view(k, {0, 2, 3, 1});
    if (!keys_t) {
        return std::unexpected(keys_t.error());
    }
    return engine.batched_matmul(*queries, *keys_t);
}
```

[CPU 测试](../../tests/batched_matmul_test.cpp) 和 [Metal 测试](../../tests/metal_batched_matmul_test.cpp) 还演示了从同一块存储切出 Q、K、V。将原始相关性得分交给[因果 Softmax](softmax.md#因果-softmax) 做缩放、掩码和沿键轴的归一化，再将概率与 `[B,H,T,D]` 的 V 相乘。[组合测试](../../tests/causal_softmax_checks.h) 用三个位置检查未来的高分键不会改变之前的输出。

### 合头与打包

`engine.merge_heads(x)` 将连续的 `[B,H,T,D]` 重排为独立连续的 `[B,T,H*D]`。`engine.pack_qkv(q, k, v)` 接受三个同形的连续张量，在每个头内按 Q、K、V 的顺序写入 `[B,T,3*H*D]`。两者均支持带偏移的连续视图和空批次，非连续输入返回 `unsupported_layout`。

CPU 支持训练浮点类型，Metal 支持 `float`。Metal 打包非空输入时要求三个缓冲区独立，共享分配时会在分配输出前返回 `invalid_argument`。[多头注意力](multi-head-attention.md) 的反向用此操作打包独立的 `dQ`、`dK`、`dV`。前向从一次投影结果切出三个视图，无需再次打包。

### 末轴归一化

`engine.layer_norm(x, gamma, beta, epsilon)` 对连续的 `[...,C]` 输入按行归一化。`layer_norm_train` 还返回 `[...,C+1]` 的缓存，供 `layer_norm_backward(cache, gamma, dy)` 计算输入梯度和两个参数梯度。布局与参数顺序见 [LayerNorm](layer-norm.md)。

`engine.layer_norm_parameter_gradients(cache, dy)` 只计算参数梯度，按顺序返回两个独立的 `[1,C]` 张量 `dgamma` 和 `dbeta`。无需传入 `gamma`，也不会分配 `dx`。前导轴为空时两组梯度均为零。

### CPU 并行矩阵乘法

使用 `CpuEngine::create(4)` 时，调用线程和 3 个常驻工作线程共同计算。无参 `create()` 与 `create(1)` 都走单线程路径，传 0 返回 `invalid_argument`。创建线程失败返回 `initialization_failure`，内存分配失败返回 `allocation_failure`。使用 CMake 目标 `neuralforge::neuralforge` 会自动传递系统线程库依赖。

二维乘法对累加类型与输出类型相同的浮点矩阵按列分工。至少有两个完整列块且 `M × K × N` 达到 4,194,304 次乘加时才尝试并行。每个列块独立完成所有行和完整 K 轴，最后一个块处理剩余列。整数、`f16`、单列向量和小矩阵沿用串行内核。

批量乘法按整批的乘加次数判断同一阈值。线程池可以同时计算不同矩阵和不同列块。单列乘法和 `f16` 可在矩阵之间并行，整数仍逐个检查溢出。

[执行器](../../include/neuralforge/backend/cpu/cpu_executor.h) 为每个参与的工作线程分派一个协程。协程在调用线程挂起，由工作线程恢复并连续领取可用列块。所有任务结束后 `matmul` 才返回。创建协程帧时内存不足，调用线程与已启动的任务继续处理剩余块。

引擎副本共享执行器。执行器忙碌时，另一次调用直接在自己的调用线程计算。允许并发读取同一输入，计算过程中不能通过其他别名写入。最后一个引擎副本销毁后工作线程退出。

### 按索引复制列

`engine.gather_columns(input, indices)` 接收形状为 `[M, N]` 的矩阵和长度为 `K` 的 `std::span<const std::size_t>`，返回独立连续的 `[M, K]` 张量。第 `j` 列取自输入的第 `indices[j]` 列，索引从零开始，可以乱序或重复。转置、反向切片和广播都以视图的逻辑列为准。

例如，按 `{2, 0, 2}` 取列后，输入的第 2 列会出现在输出的首列和末列。

```text
1 2 3 4       3 1 3
5 6 7 8   →   7 5 7
```

空索引返回 `[M, 0]`。CPU 和 GPU 共用 `EngineBase`，在宿主端检查所有索引后再分配输出。即使 `M = 0`，索引也必须小于 `N`。越界返回 `EngineErrorCode::layout_error`，并保留 `LayoutError::index_out_of_bounds`。

`gpu.gather_columns` 只上传索引，[Metal 内核](../../src/backend/metal/gather.metal) 在设备上按位复制元素。支持全部 `GpuStorageValue`，包括 `f16`、`float`、`double` 和除 `bool` 外的整数。

Metal 的非空采样要求输入行数、列数、最大物理元素索引和输出元素数均不超过 `INT32_MAX`，否则返回 `size_overflow`。广播输入的逻辑元素总数可以更大。例如把单个元素广播到 `[65536, 32768]`，仍可抽取两列得到 `[65536, 2]` 的输出。

### 列偏置加法

`cpu.add_column_bias(input, bias)` 接受当前上下文中的两个同类型二维张量，形状为 `{M, N} + {M, 1} → {M, N}`。每列代表一个样本，每一行的所有样本使用同一个偏置值，即 `output(r, c) = input(r, c) + bias(r, 0)`。计算按各自的逻辑布局读取输入和偏置，将结果写入独立的连续存储。空批次 `{M, 0}` 仍要求偏置形状为 `{M, 1}`，校验通过后返回形状为 `{M, 0}` 的结果。

### 沿列轴求和

`cpu.sum_columns(input)` 将二维张量 `{M, N}` 的每一行分别求和，返回独立、连续的 `{M, 1}` 张量。转置、切片和广播都按逻辑列读取。输入为 `{M, 0}` 时，每行结果为零。`f16` 输入用 `float` 累加，最后转回 `f16`。

## 从公共 Storage 开始实现 Tensor

[Tensor 公共头文件](../../include/neuralforge/engine/tensor.h) 定义了使用公共 Storage 的 Tensor。[绑定示例](../../examples/tensor_binding_example.cpp) 通过 `CpuEngine::create()` 创建引擎，使用公开接口验证共享存储和布局。启用 `BUILD_TESTING` 后，CTest 会运行这个例子。

1. 用 `neuralforge::Storage<T> storage_` 和 `TensorLayout layout_` 表示一个 Tensor。形状通过 `layout_.shape()` 查询，设备通过 `storage_.device()` 查询。保留私有构造函数，接受已经校验的一对存储和布局。
2. 实现复制、移动和交换。复制构造默认生成即可，布局会复制自己的元数据，Storage 会增加 allocation 的共享持有者。赋值采用按值传参再交换两个成员。这样即使复制布局时分配失败，目标仍持有原来那一对存储和布局。移动后的源对象用 `storage_.valid()` 判定为无效。
3. [EngineBase](../../include/neuralforge/engine/engine_base.h) 通过私有的 `make_tensor` 绑定存储和布局。新张量使用本引擎刚分配的存储，视图复用已经通过 `check_access` 的源张量存储。两条路径都在绑定时调用 `layout.validate_storage(storage.size())`，失败时保留原始布局错误。

例如，采用类外定义时，私有构造函数与赋值操作可以写成下面这样。

```cpp
template<typename T>
Tensor<T>::Tensor(Storage<T> storage, TensorLayout layout) noexcept
    : storage_(std::move(storage)), layout_(std::move(layout)) {}

template<typename T>
Tensor<T>& Tensor<T>::operator=(Tensor other) noexcept {
    storage_.swap(other.storage_);
    layout_.swap(other.layout_);
    return *this;
}
```

下面三种布局都使用同一份容量为 2 的 float 存储，步长和偏移以元素为单位。

| 布局 | shape | strides | offset | 实际访问的存储位置（逻辑行主序） | 绑定结果 |
| --- | --- | --- | --- | --- | --- |
| 原列向量 | `{2,1}` | `{1,1}` | 0 | `0,1` | 成功 |
| 沿列广播 | `{2,3}` | `{1,0}` | 0 | `0,0,0,1,1,1` | 成功，6 个逻辑元素共享 2 个存储位置 |
| 起点右移一位的列向量 | `{2,1}` | `{1,1}` | 1 | `1,2` | `LayoutError::storage_too_small` |

[组合例子](../../examples/tensor_binding_example.cpp) 通过 `from_host` 创建列向量，再创建广播视图并复制、移动该视图。用 `write` 将原列向量的第二个值从 20 改为 42 后，`read` 从广播视图读回两行。例子还通过 `validate_storage` 检查越界布局，并验证错误上下文、移动后的对象和零元素 Tensor。启用示例后运行 `./build/tensor_binding_example`。

```text
capacity=2, logical elements=6
10 10 10
42 42 42
shifted column: storage_too_small
```

## 对象与访问边界

`Tensor<T>` 只有两个成员：`Storage<T>` 和 `TensorLayout`。Storage 共享 allocation，布局独立持有形状、步长和偏移。Tensor 没有公开默认构造、元素指针、span 或可修改布局，只有 `valid()`、`device()` 和借用的只读 `layout()`。后两者要求 valid；不能从临时 Tensor 取得布局引用。

只有 `EngineBase` 可以调用 Tensor 的私有构造函数。`CpuEngine` 通过 `storage_of` 借用已验证的存储，通过 `layout()` 查询布局。普通复制复用已经合法的组合，复制赋值先构造完整副本再交换两个成员。移动后源 Tensor 为 invalid，自复制、自移动保留原资源。

`CpuAllocation::create` 保持元素值初始化。`create_for_overwrite` 供引擎在完整写入前分配内部缓冲区。`zeros` 清零，`from_host` 复制主机数据，`clone` 和非空矩阵乘法由后端写满输出。初始化失败时释放临时存储，调用者只能取得完整的结果。

CPU 数据访问路径为：

```text
EngineBase::read / write
    → 检查 Tensor 和引擎有效性
    → 检查 Storage 所属 CpuContext
    → 核对宿主缓冲区元素数，空传输在此返回
    → 写入时检查布局是否允许写入
    → CpuEngine::read_impl / write_impl 从 Storage 取得具体 CpuAllocation
    → 在引擎内部借用 span，按布局访问
```

`detail::CpuAllocation::span()` 是后端资源接口，资源销毁后借用失效。const allocation 只提供只读 span。Storage 和 Tensor 均不向上层转发该接口；Layer 等组件仍须通过引擎操作数据。

## 引擎身份与生命周期

`CpuEngine::create()` 返回 `EngineResult<CpuEngine>`，每次成功调用创建独立上下文。复制引擎共享上下文；移动后源引擎为 invalid，操作返回 `invalid_engine`。引擎没有公开默认构造或可重置的上下文句柄。

两个引擎均显示 CPU 0，不表示可以直接互用 Tensor。同一上下文的引擎副本可以读写原 Tensor；独立创建的引擎必须用 `target.copy_from(source, input)` 复制资源。复制引擎是共享执行身份，复制 Tensor 是共享数据；这两种复制均不创建新的元素数组。

allocation 持有上下文。Tensor 可以比创建它的引擎外观活得更久，并安全析构；继续计算仍需持有同上下文的引擎。当前未提供从 Tensor 重新创建引擎的接口。

## 原型已实现接口

接口均同步完成。`CpuValue` 接受无 const/volatile 修饰的 C++ 算术类型以及 `f16`，用于这些类型的存储和复制；这不承诺整数训练或任意 C++ 对象的后端支持。

| 操作 | 存储、布局与错误语义 |
| --- | --- |
| `zeros<T>(shape)` | 新建连续布局和 allocation，元素初始化为 `T{}`；先检查字节数及有符号地址范围 |
| `from_host<T>(shape, span)` | 宿主数量必须等于 numel；复制到独立连续存储，返回后不再借用宿主输入 |
| `transpose_view(input)` | 二维轴交换；非二维保留 `LayoutError::rank_mismatch` |
| `permute_view(input, axes)` | 任意秩轴置换，允许传入轴编号列表或 span，保留原始存储 |
| `batched_matmul(left, right)` | 三维或四维输入的末两轴相乘，批次前缀须相同，输出为独立连续张量 |
| `batched_matmul_as<Out>(left, right)` | 指定批量乘积的结果类型，支持的组合见[批量矩阵乘法](#批量矩阵乘法) |
| `batched_weighted_sum(weights, values)` | 对每一行使用概率权重计算加权平均 |
| `reshape_view(input, shape)` | 保持逻辑地址序列；不能表达时保留 `reshape_not_viewable` |
| `slice_view(input, axis, start, count, step)` | 与 TensorLayout 切片规则一致，支持反向和间隔读取 |
| `broadcast_view(input, shape)` | 右对齐广播，扩展轴步长为零，不新增元素缓冲 |
| `read(input, destination)` | 按逻辑行主序读取，支持任意维数、offset、负步长和零步长；数量须相等 |
| `write(output, values)` | 覆盖连续布局所指元素，可有非零 offset；保留 allocation 身份 |
| `clone(input)` | 要求当前上下文；新建独立 allocation，输出形状不变，offset 为零、布局连续 |
| `copy_from(source_engine, input)` | 源引擎校验及读取，目标引擎分配独立连续存储；同上下文也深拷贝 |
| `argmax_columns(scores)` | 按列取最大值的首个行号，返回形状为 `[1, batch]` 的连续 `Tensor<std::size_t>` |
| `count_correct(scores, target)` | 比较每列的预测类别和真实类别，返回 `std::size_t` 正确数。无需分配混淆矩阵 |
| `confusion_matrix(scores, target)` | 返回独立连续的 `[classes, classes]` 计数矩阵，行是真实类别，列是预测类别。标签与边界规则见[分类评估](classification-metrics.md) |
| `gelu(input)` | 对二维输入逐元素计算 [GELU](feed-forward.md#gelu) 的 tanh 近似，保留形状 |
| `gelu_backward(input, dy)` | 根据激活前的输入重算导数，逐元素乘以上游梯度。允许同形矩阵共享存储 |
| `where_positive(condition, values)` | 条件为正时保留对应值，非正时输出正零，条件为 NaN 时传播该 NaN。返回独立的同形连续张量 |
| `normalized_exp_columns(input)` | 逐列减去最大值后计算归一化指数。输入须为二维矩阵，零行返回 `empty_reduction`，零列保留形状 |
| `normalized_exp_columns_backward(input, dy)` | 使用原始输入和同形上游梯度计算 [Softmax 输入梯度](softmax.md)。两个算子均支持非连续视图，结果为独立的同形连续张量 |
| `negative_log_softmax_sum(input, target, divisor = 1)` | 直接从得分计算按目标概率加权的负对数概率之和，再除以 `divisor`。整数类别索引等价于独热标签 |
| `normalized_exp_difference(input, target, divisor = 1)` | 逐列计算 `(sum(target) * softmax(input) - target) / divisor`，返回与输入同形的独立连续张量 |
| `squared_distance(a, b, divisor = 1)` | 计算平方差之和除以 `divisor`，返回 `accumulator_t<T>`。空和为零，除数为零时返回 `empty_reduction` |
| `scaled_difference(a, b, scale)` | 计算 `scale * (a - b)`，返回同形、独立的连续张量，保留空矩阵的形状 |

`where_positive` 和两个差值算子要求输入为同一引擎上下文中形状相同的二维矩阵，元素类型满足 `TrainingValue`。转置、反向切片和显式广播视图都按逻辑坐标读取。`where_positive` 允许两个输入共享存储，条件非正时会屏蔽对应值中的 NaN 和无穷大。`scaled_difference` 在 `accumulator_t<T>` 中完成减法和缩放，写回时才转换为 `T`。

[CrossEntropyLoss](cross-entropy-loss.md) 将样本数传给两个交叉熵算子的 `divisor`。两个算子都支持非连续视图，要求类别数、样本数和除数均大于零。前向计算无需分配概率矩阵，反向和 Softmax 复用同一套逐列归一化计算。

[MSELoss](../../include/neuralforge/nn/mse_loss.h) 将逻辑元素数作为 `squared_distance` 的除数。CPU 在至少 `double` 的精度下计算平方差并累加，完成平均后才转成返回类型。对可能使中间平方和溢出的极大差值，先计算 `(diff / divisor) * diff`，单独累加后与其余项合并。空张量的均值和梯度都返回 `empty_reduction`。

反向传播调用 `scaled_difference` 计算 `scale * (x - y)`。如果两个有限输入直接相减会溢出，CPU 分别缩放后再相减，保留缩放后仍可表示的梯度。

CPU 间复制直接将源布局的逻辑元素打包到目标 allocation。公共 [GpuEngine](storage.md#gpu-张量传输) 也使用 `target.copy_from(source, input)`，跨引擎复制保留形状与逻辑顺序，并在目标上下文中创建独立的连续存储。

标量 rank 为零、numel 为一；零元素 Tensor 保留完整形状且 valid。空 read/write 接受空 span，不访问元素或计算空指针偏移。包含零长度轴的广播没有重复写入，空 write 可以成功。

## 写入和失败边界

共享别名没有写时复制，write 成功后所有别名都能观察到修改。连续行切片允许直接写回原 Tensor 的对应行；转置、反向或有间隔的非连续输出暂返回 `unsupported_layout`。非空广播中，长度大于一且步长为零的轴返回 `overlapping_write`；单例轴的零步长不会造成重复地址。

原型不提供任意 `as_strided` 构造，也不声称实现了通用重叠检测。需要修改非连续视图的独立副本时，先 clone，再 write；这不会写回原 Tensor。

公共引擎访问已有 Tensor 时，`check_access` 依次检查张量有效性、引擎有效性和上下文归属。布局只读，存储容量固定，读写与计算可以直接复用绑定时的地址范围校验结果。即使传输长度为零，访问移动后的张量也会返回 `invalid_tensor`。所有检查都在修改元素之前完成，校验失败时调用方输出和共享存储保持原样。GPU 原地更新时的设备执行错误见 [Metal 参数初始化与更新](storage.md#metal-参数初始化与更新)。

原型使用局部 `EngineErrorCode` 和 `EngineError`。布局错误保留原始 `LayoutError`；布局分配失败映射到 `allocation_failure` 并保留原因。工厂拦截的分配失败也返回 `allocation_failure`。普通 Tensor 复制仍可因复制元数据抛出 `bad_alloc`，不能把值复制声明为不抛异常。

调用方构造 Shape 的失败由 `Shape::create()` 直接报告；引擎接受的已经是合法 Shape，因此本原型不重复定义 Shape 错误字段。完整 CPU/GPU 引擎的统一错误类型仍待收敛。

## 可运行例子

[tensor_engine_example.cpp](../../examples/tensor_engine_example.cpp) 检查每一步结果，再输出数据：

```text
shared transpose: 1 4 2 5 3 6
independent clone: 10 40 20 50 30 60
second CPU context: 1 4 2 5 3 6
reversed columns: 3 2 1 6 5 4
broadcast bias: 10 10 10 20 20 20
Tensor CPU example passed: views, clone, explicit transfer and validation.
```

前两行对应原始 `{2,3}` 矩阵的转置视图和修改前快照。第三行是两个真实 CPU 上下文之间复制的结果；第四行反向遍历每一行的列；第五行将 `{2,1}` 的 bias 广播为 `{2,3}`。例子还确认广播写入与错误上下文读取被拒绝。

在项目根目录运行：

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DNEURALFORGE_BUILD_EXAMPLES=ON
cmake --build build
./build/tensor_engine_example
ctest --test-dir build --output-on-failure
```

## 验收与下一步

[契约检查](../../tests/tensor_engine_design_test.cpp) 覆盖共享写入、独立布局元数据、clone 独立性、跨上下文往返、相同上下文深拷贝、组合视图、非零 offset 写入、标量、空张量、移动和自赋值、失败前校验、字节及地址溢出、double 精度和 F16 原始位保留。现有 Allocation 测试继续验证最后一个所有者释放资源与上下文。内存耗尽尚未通过故障注入验证。

[Metal 矩阵运算](storage.md#metal-矩阵运算) 已直接按 Tensor 布局读取输入。[Metal 资源测试](../development/testing-and-performance.md#metal-资源测试) 覆盖设备分配、同步传输、共享视图、矩阵运算以及用 ReLU、Softmax 和 MSE 训练多层网络的单次更新。

[完整接口草图](../../examples/storage_engine_design.cpp) 中的仿射公式仍只做编译检查。公共 CPU 引擎已支持 [Linear 前向与反向计算](matrix-ops.md#仿射计算的组合)。[Sequential 与 XOR 训练](sequential.md) 展示如何用各层手写的反向传播完成训练循环。通用自动微分仍属后续工作。
