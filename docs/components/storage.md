# Storage 与引擎设计草案

Storage 从第一版契约开始统一描述 CPU 和 GPU 存储。引擎负责创建 Tensor、读写与传输数据、执行计算和同步；Storage 持有设备资源，Tensor 将存储与 TensorLayout 组合起来。CPU 引擎与 GPU 引擎位于同一层，上层算法通过同一套引擎契约表达公式。

公共库已实现 [Storage](../../include/neuralforge/engine/storage.h)、[Tensor 和 CpuEngine](tensor.md) 以及 [GpuEngine](../../include/neuralforge/engine/gpu_engine.h)。两种引擎均支持同步读写、视图、复制、单精度矩阵乘法、列偏置加法、沿列求和与原地累加。[CPU 存储例子](../../examples/storage_crtp_example.cpp) 随常规测试运行，[完整引擎调用草图](../../examples/storage_engine_design.cpp) 只做编译检查。

## 职责和调用路径

```text
Layer / Loss / Optimizer
          │ 使用引擎原语
          ▼
      统一引擎契约
       ┌──┴──┐
       ▼     ▼
  CpuEngine  GpuEngine
       │     │
  CPU 内核   GPU 内核
  CPU 分配   GPU 分配

Tensor<T> = TensorLayout + Storage<T>
Storage<T> → 共享 allocation → 设备资源与所属上下文
```

| 对象 | 拥有的内容 | 执行的工作 |
| --- | --- | --- |
| Shape | 维度和元素数量 | 形状校验 |
| TensorLayout | Shape、元素步长、元素偏移 | 坐标映射、视图布局变换、存储范围校验 |
| Storage | 共享的 allocation 句柄 | 持有资源，查询容量与设备身份 |
| Tensor | 独立的布局元数据和 Storage 句柄 | 描述引擎输入输出 |
| Engine | 后端执行上下文 | 分配、初始化、视图创建、数据传输、算子执行、同步 |
| 后端 allocation | CPU 数组或 GPU buffer，以及资源释放所需上下文 | 资源析构与后端内部访问 |

Layer 不访问 span、裸指针或 GPU buffer。Storage 不调用 matmul，不自行选择计算引擎，也不保留一份自动同步的 CPU/GPU 双副本。一次跨设备复制产生另一份 allocation。

## 统一存储句柄

保留本项目以元素类型为模板参数的方向，采用 `Storage<T>` 和 `Tensor<T>`。形状与设备在运行期确定，不把具体 GPU API 放进公共模板参数。

Storage 提供 `valid()`、`device()`、`size()`、`size_bytes()` 和有类型的 `belongs_to(context)` 查询。两个引擎均通过 `EngineBase::wrap_allocation` 将已创建的 allocation 包装为 Storage，再组合 Tensor。包装过程不分配元素或执行计算。`size()` 是整份 allocation 可供本类型使用的元素数，`size_bytes()` 是经过溢出校验的 `size() * sizeof(T)`，不计内存池对齐和底层分配粒度产生的额外空间。

Allocation 使用 `Allocation<Derived, T, Context>` CRTP 基类，公开查询转发到派生类公开的 `_impl()`，类型别名从基类继承。具体 allocation 通过具体类型的 shared_ptr 持有和销毁，不通过 CRTP 基类指针管理资源。

统一 Storage 使用 `variant<monostate, shared_ptr<CpuAllocation<T>>, shared_ptr<GpuAllocation<T>>>`。monostate 表示 invalid；其余状态必须含非空共享句柄。零元素 allocation 仍然是 valid。variant 负责设备类型的运行期选择，CRTP 负责具体资源的静态查询，两者作用不同。

`from_allocation` 要求传入的 `shared_ptr` 能保持所指 allocation 存活。直接传入 allocation 工厂的返回句柄满足该约定。空指针或没有共享所有者的别名句柄返回 `invalid_allocation`。如果自行构造别名句柄，调用方还须保证其控制块确实维持所指 allocation 的生命周期。

Storage 在包装时记录 allocation 的不可变容量和设备信息。CPU 和 GPU 的归属查询都使用 C++ 类型，公共头文件不依赖 GPU SDK。复制、移动和 swap 同时处理句柄和元数据，防止移动后遗留旧容量。

Storage 没有原始指针或 span 访问器。引擎在核验资源类型与上下文后取得对应的 allocation。`CpuEngine` 借用元素 span，`GpuEngine` 在传输期间借用共享缓冲区的字节视图。借用不延长资源寿命。Tensor 不公开这个通道。

## 设备身份与资源生命周期

[`DeviceInfo{backend, ordinal}`](../../include/neuralforge/core/device.h) 用后端和该后端内的设备编号判断相等性。默认值为 `{BackendKind::cpu, 0}`。`kind()` 从后端推导设备类别，旧代码初始化时需将 `DeviceKind::cpu` 换成 `BackendKind::cpu`，读取类别时将 `.kind` 改为 `.kind()`。

| `backend` | `kind()` | 当前支持 |
| --- | --- | --- |
| `BackendKind::cpu` | `DeviceKind::cpu` | CPU 执行，编号为 0 |
| `BackendKind::metal` | `DeviceKind::gpu` | 可选的 macOS 后端，编号 0 对应系统默认设备 |
| `BackendKind::cuda` | `DeviceKind::gpu` | 仅设备标识 |

构造描述符不会探测硬件。`metal:0` 与 `cuda:0` 的类别相同，描述符不同。[`DeviceContext`](../../include/neuralforge/core/context.h) 约束 `Allocation` 的上下文类型，要求在常量对象上调用 `device()` 时按值返回 `DeviceInfo` 且不抛异常。

每次 `CpuEngine::create()` 都创建独立的 `CpuContext`，复制引擎共享原上下文。两个引擎的 `device()` 都可能返回 `cpu:0`，直接读取另一上下文的张量仍会返回 `device_mismatch`。跨上下文复制使用 `target.copy_from(source, tensor)`。

引擎拥有共享的后端上下文；allocation 保有释放资源所需的上下文所有权。上下文不反向永久持有 allocation，避免引用环。Tensor 不保存一个必须比它活得更久的裸 Engine 指针；引擎外观销毁后，存储仍能正确释放，后续计算仍须通过兼容的引擎。

`CpuAllocation::belongs_to` 接受 `const CpuContext&`，`GpuAllocation::belongs_to` 接受 `const GpuContext&`。Storage 先检查 variant 中的资源类型，再调用对应 allocation 的 CRTP 接口。无效存储、设备类型不符或上下文对象不同都会返回 false。

第一版接口采用同步完成契约：成功返回时，本次操作完成，宿主输入可以释放，read 的输出可以读取。GPU 后端即使执行失败，也须等已提交工作不再访问资源后才回收。未来增加异步接口时，提交记录必须持有输入、输出和临时 allocation 到任务完成；Tensor 引用计数归零不等于 GPU 已停止使用 buffer。

## 所有权和对象状态

| 操作或状态 | 契约 |
| --- | --- |
| Storage 复制 | 共享 allocation，不复制元素，不分配新的元素缓冲 |
| Tensor 复制 | 复制独立布局元数据，共享 allocation；布局复制可能分配并抛异常 |
| Tensor 复制赋值 | 先完整构造副本，再交换，避免失败时布局和存储不匹配 |
| 移动 | 转移句柄；源对象为 invalid，可以销毁或重新赋值 |
| `clone` | 在当前引擎创建独立存储，保留逻辑形状，结果为连续布局 |
| 零元素 Tensor | valid，保留形状和设备信息，可以不创建物理 buffer |
| 标量 Tensor | rank 为 0，numel 为 1，必须有一个可访问元素 |

第一版不提供公开默认构造或可重置的 shared_ptr。引擎工厂通过 expected 返回合法对象；移动后的对象允许 invalid。invalid Storage 的 `size()`、`size_bytes()` 返回 0，`device()` 要求 valid。所有引擎入口遇到 invalid Tensor 返回 `invalid_tensor`；移动后留下的布局不能被当成可读标量。

Storage 原型采用私有默认构造产生内部 invalid 状态。移动构造先建立该状态，再与源对象 swap；赋值通过值参数与 swap 统一处理复制和移动。自复制、自移动均保留原资源。包装入口拒绝空共享句柄，并校验字节数溢出；复制 invalid 对象仍然得到 invalid 对象。

共享采用显式别名语义，没有写时复制。对原 Tensor 的成功写入，会被共享 allocation 的视图观察到；需要快照时先调用 clone。const Tensor 限制通过该引用执行写入，不保证其他别名不会修改资源。并发读写与线程安全不由 shared_ptr 自动提供。

## 创建与布局校验

创建一个新 Tensor 的流程为：

1. 检查 Shape、元素类型是否为该后端支持的数值类型、元素字节数是否溢出。
2. 构造连续 TensorLayout，校验有符号地址范围和后端容量限制。
3. 分配对应设备资源，再完成指定的初始化或宿主数据复制。
4. 使用 `layout.validate_storage(storage.size())` 校验组合，成功后返回 Tensor。

`from_host(shape, values)` 要求 values 数量恰好等于 numel；`zeros(shape)` 保证元素是该数值类型的零。底层分配本身不承诺清零，内部未初始化缓冲必须在读取前完整写入。GPU 支持的 T 由后端能力决定，不承诺任意 C++ 对象均可搬到设备。

创建视图时，先对现有 TensorLayout 做变换，再校验新布局与原存储的组合，成功后共享原 allocation。Storage 容量不要求与新布局 numel 相等；含 offset、负步长或广播的布局必须按实际地址范围检查。

例如两个元素的存储可以支持 `{2, 3}`、strides `{1, 0}` 的广播视图。它有六个逻辑元素，但只访问两个存储位置。转置、切片和 reshape_view 的元数据语义直接复用现有 TensorLayout；布局能够表达某个视图，不等于所有设备内核已经支持该视图。

## 引擎最小接口

以下接口可用于 [CpuEngine](tensor.md) 和 GpuEngine。可失败的操作返回 `EngineResult<T>`。Metal 的矩阵计算和原地累加目前仅支持 `float`。

| 接口 | 输入与输出契约 |
| --- | --- |
| `device()` | 要求 `valid()` 为真，返回当前上下文的设备描述符 |
| `from_host<T>(shape, values)` | 从连续宿主 span 复制，返回当前引擎的连续 Tensor |
| `zeros<T>(shape)` | 在当前引擎分配并初始化为零 |
| `generate<T>(shape, generator)` | 在当前引擎分配连续存储，按行主序调用宿主生成器 |
| `transpose_view(input)` | 二维轴交换，共享存储，不提交数据搬运 |
| `reshape_view(input, shape)` | 保持逻辑遍历地址序列，共享存储；无法表达则返回布局错误 |
| `slice_view(input, axis, start, count, step)` | 复用布局切片规则，共享存储，允许负步长 |
| `broadcast_view(input, shape)` | 按右对齐规则共享存储，扩展轴使用零步长 |
| `clone(input)` | 输入须属于当前上下文；复制逻辑元素到新的连续存储 |
| `copy_from(source_engine, input)` | 源引擎校验并读取输入，目标引擎分配独立连续存储；同设备调用也执行深拷贝 |
| `read(input, destination)` | 按逻辑行主序写入宿主 span；数量必须相等，成功返回后可读 |
| `add_inplace(dst, src)` | 同形逐元素累加到连续目标，所有共享视图均可见 |
| `add_scaled_inplace(dst, src, alpha)` | 执行 `dst += alpha * src`，不改变目标布局 |
| `write(output, values)` | 按逻辑行主序覆盖既有存储，保留 allocation 身份；数量必须相等 |
| `matmul(a, b)` | 二维矩阵乘法，输出独立连续存储 |
| `add_column_bias(input, bias)` | 将 `(M,1)` 偏置加到 `(M,N)` 的每一列，返回独立连续的 `(M,N)` 张量 |
| `sum_columns(input)` | 对 `(M,N)` 的每行按逻辑列顺序求和，返回独立连续的 `(M,1)` 张量 |

除 copy_from 显式指定源引擎外，入口要求所有 Tensor 属于当前执行上下文。遇到异设备或异上下文输入返回 `device_mismatch`，不隐式上传下载。copy_from 可先使用宿主暂存完成传输，后续直连复制不改变输出独立和逻辑顺序的契约。

第一版 write 仅支持连续输出；能识别的重复地址广播写入返回 `overlapping_write`，其他非连续输出返回 `unsupported_layout`，暂不引入通用重叠检测。读操作允许按后端能力处理转置、反向和广播等布局；不支持时明确返回 `unsupported_layout`，不能直接将底层数组当成逻辑顺序。以下例子的 CPU 路径要求支持转置读取与打包复制。

输入形状、大小、设备和可支持布局在修改输出前完成校验。write/read 的后端执行若中途失败，调用方提供的输出可能已部分修改；不承诺设备故障时事务回滚。创建新 Tensor 失败则不向调用者发布半初始化对象。分配路径将 bad_alloc 转换为 `allocation_failure`；普通值对象复制仍可能抛异常，不据此标记整个接口 noexcept。

## Storage 类与 CPU 存储例子

[storage.h](../../include/neuralforge/engine/storage.h) 给出公共类定义与成员实现。[storage_crtp_example.cpp](../../examples/storage_crtp_example.cpp) 验证以下分配和包装步骤。

```text
CpuAllocation<float>::create(context, 6)
    → Storage<float>::from_allocation(handle)
    → 复制 Storage，共享同一份 allocation
    → 移动 Storage，源对象变为 invalid
    → 最后一个共享持有者释放后，allocation 和上下文释放
```

例子验证共享生命周期、复制与移动、类型明确的上下文归属、零元素和空句柄错误，使用真实 CPU allocation。它不创建 GPU buffer，也不验证数据读写或跨设备传输。

两个可运行例子的统一构建入口：

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DNEURALFORGE_BUILD_EXAMPLES=ON
cmake --build build
./build/storage_crtp_example
./build/tensor_engine_example
ctest --test-dir build --output-on-failure
```

Tensor 例子继续验证实际数据读写、转置共享、clone 独立性、负步长和广播读取，以及两个真实 CPU 上下文之间的显式复制，详见 [Tensor 设计](tensor.md)。

## 共享视图与设备复制草图

[完整例子](../../examples/storage_engine_design.cpp) 的 `storage_example` 检查每一步 expected，无需 TRY 宏。传入已经成功创建的 CPU 和 GPU 引擎后，预期执行：

```text
1. CPU from_host 创建 a：shape {2,3}
   数据 [[10,20,30], [40,50,60]]

2. transpose_view(a) 创建 v：shape {3,2}，strides {1,3}
   a 和 v 共享 CPU allocation A

3. clone(v) 创建快照 c：shape {3,2}，strides {2,1}
   c 独立持有 CPU allocation C

4. write(a, [1,2,3,4,5,6]) 覆盖 A
   v 同时看到修改；c 保留旧值

5. gpu.copy_from(cpu, v) 创建 g：shape {3,2}，strides {2,1}
   g 独立持有 GPU allocation G
```

三个 read 结果应分别为：

| 对象 | 逻辑行主序读回结果 | 说明 |
| --- | --- | --- |
| v | `1,4,2,5,3,6` | 通过转置布局观察修改后的共享存储 |
| c | `10,40,20,50,30,60` | clone 保留复制时的值 |
| g | `1,4,2,5,3,6` | 跨设备复制按照 v 的逻辑顺序打包 |

CPU 原型用另一个 CPU 上下文验证深拷贝。真实 Metal 设备上的转置和跨设备复制由 [metal_engine_test.cpp](../../tests/metal_engine_test.cpp) 验证。草图的 `affine_example` 展示同一份 `matmul → add_column_bias` 公式分别针对 CPU、GPU 引擎实例化。

使用支持本项目 C++26 和标准库的编译器做语法检查：

```sh
clang++ -std=c++26 -Wall -Wextra -Wpedantic -Iinclude -fsyntax-only examples/storage_engine_design.cpp
```

该检查验证 Tensor/Engine 接口声明、模板调用和错误传递的 C++ 语法；不验证其函数实现、链接、数值结果或 GPU 资源生命周期。Tensor/Engine 草图放在 `storage_design` 命名空间，复用 `neuralforge::design::Storage` 原型；可执行的 CPU 子集放在 `neuralforge::design`。原型均不加入公共库 API；启用 `NEURALFORGE_BUILD_EXAMPLES` 时，CMake 通过 OBJECT 目标编译完整草图，不尝试链接未实现的后端。

## GPU 张量传输

包含 `<neuralforge/engine/gpu_engine.h>` 并链接 `neuralforge::gpu`。以下函数接收一个属于 `cpu` 的张量，通过默认 Metal 设备复制后返回独立的 CPU 张量。输入可以是转置、反向切片或广播视图。

```cpp
#include <expected>

#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/gpu_engine.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

EngineResult<Tensor<float>> round_trip(const CpuEngine& cpu, const Tensor<float>& input) {
    auto gpu = GpuEngine::create({BackendKind::metal, 0});
    if (!gpu) {
        return std::unexpected(gpu.error());
    }
    auto device = gpu->copy_from(cpu, input);
    if (!device) {
        return std::unexpected(device.error());
    }
    return cpu.copy_from(*gpu, *device);
}

}
```

两个引擎复用 [EngineBase](../../include/neuralforge/engine/engine_base.h) 的归属检查。复制保留源张量的逻辑形状，结果按行主序连续排列。CPU 上传时用宿主数组打包，回传时直接写入 CPU 目标。两个 Metal 上下文之间的复制和 `clone()` 直接在映射的字节区间之间完成。`write()` 和 `zero_inplace()` 只修改当前连续视图覆盖的区域。

传输由 CPU 同步访问 Metal 共享缓冲区。非空资源映射失败返回 `transfer_failure`。

## Metal 矩阵运算

`gpu.matmul(left, right)` 接收同一上下文内的两个 `Tensor<float>`，计算 `(M,K) × (K,N)`，返回独立连续的 `(M,N)` 张量。其他元素类型在编译期排除。形状、归属检查和空维度规则与 [CpuEngine](tensor.md) 相同。空输出或空内积不提交计算命令。

`gpu.add_column_bias(input, bias)` 即使在空批次也会检查偏置形状。两个输入都可以是非连续视图。`gpu.sum_columns(input)` 让每个线程按逻辑列顺序对一行做单精度累加，广播出的列都参与求和。输入为 `(M,0)` 时返回全零的 `(M,1)` 张量。

对于 `Linear<float>`，前向用矩阵乘法和列偏置加法计算输出。反向通过转置视图和矩阵乘法计算 `dx`、`dw`，通过 `sum_columns(dy)` 计算 `db`。

[Metal 内核](../../src/backend/metal/matrix_ops.metal) 用一个线程计算一个输出元素，按输入的元素偏移量和有符号步长读取，支持转置、切片和广播。两个视图共享同一分配时，单独的内核入口只绑定一次输入缓冲区，遵循 [Metal 着色语言规范第 5.2 节](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf#page=134) 的参数约束。

三个 `.metal` 文件各自包含 [metal_common.h](../../src/backend/metal/metal_common.h)，共享矩阵布局、索引计算和补偿求和，可以独立编译。[CMake](../../cmake/Gpu.cmake) 将公共定义放在生成源码的开头，移除各文件对该头文件的引用，保留 `<metal_stdlib>`。修改公共头或任一内核后，下次构建会自动更新 `metal/matrix_source.h`。发布程序无需携带着色器源文件。

[Metal 上下文](../../src/backend/metal/metal_context.mm) 首次计算时[编译内嵌源码](https://developer.apple.com/documentation/metal/mtldevice/makelibrary%28source%3Aoptions%3A%29)，按需缓存计算管线。每次提交后[等待命令完成](https://developer.apple.com/documentation/metal/mtlcommandbuffer/waituntilcompleted%28%29)并检查状态，成功后可立即读回结果或将其用于下一次计算。计算失败时不发布新张量，也不自动改用 CPU。

| 非空计算失败条件 | 错误 |
| --- | --- |
| 任一输入维度、输出元素数或输入最大元素索引超过 `INT32_MAX` | `size_overflow` |
| 编译着色器或创建计算管线失败 | `initialization_failure` |
| 创建命令缓冲区、编码器或执行命令失败 | `execution_failure` |

## Metal 激活函数与损失

以下算子都支持 `float` 和非连续的二维输入。矩阵输出为独立的连续张量。ReLU、Softmax 和 MSELoss 直接复用公共引擎接口。

| 组件 | 引擎算子 | Metal 实现 |
| --- | --- | --- |
| ReLU | `where_positive` | 前向选择输入，反向选择上游梯度。条件非正时写入零，条件为 NaN 时传播 NaN |
| Softmax | `normalized_exp_columns`、`normalized_exp_columns_backward` | 一个线程处理一个样本列，按列减最大值并补偿求和，反向从原始得分重算 |
| MSELoss | `squared_distance`、`scaled_difference` | 前向在设备上归约平方差并读回一个标量，反向逐元素计算梯度 |

[平方差归约](../../src/backend/metal/activation.metal) 使用一个最多 256 个线程的线程组。各线程跨步处理输入，再做树形求和。极大差值先除以除数再乘回差值，避免可表示的均值因中间平方溢出而丢失。逻辑元素数超过 `INT32_MAX` 时返回 `size_overflow`。GPU 使用单精度，和 CPU 的高精度累加结果可能有舍入差异。

## Metal 参数初始化与更新

`Linear<float>::create(gpu, in_features, out_features, rng)` 使用现有的 [He 初始化器](initializer.md) 和零偏置，也可传入同一 GPU 上下文中的权重和偏置。非零初始化通过 `gpu.generate<T>` 调用宿主生成器，直接写入共享缓冲区。空张量、分配失败或映射失败都不会推进随机流。生成器抛出的异常会直接传播。

1. 调用一次 `layer.make_parameters(gpu)`，让参数共享层的权重和偏置，各自持有独立的零梯度。
2. 在 `forward` 和 `backward` 后，用 `param.accumulate_grad(gpu, delta)` 累加梯度。多次反向传播期间参数值应保持不变。
3. `optimizer.step(gpu, param)` 在 Metal 上执行 `value += (-learning_rate) * grad`。更新后梯度保留，下一轮累积前调用 `param.zero_grad(gpu)`。

原地加法要求同形且目标连续，允许标量和任意秩。源不连续或与目标错位重叠时，先按逻辑顺序复制源值。相同区间或互不相交的连续区间可以直接计算。同一缓冲区只绑定一次。校验或创建快照失败时，目标保持原值。GPU 命令执行失败时返回 `execution_failure`，目标可能已部分更新。

[单层测试](../../tests/metal_engine_test.cpp) 中的 `run_sgd_step` 演示如何传入上游梯度并比较参数更新前后的预测。[多层测试](../../tests/metal_activation_test.cpp) 中的 `xor_step` 用同一个训练函数分别接收 `CpuEngine` 和 `GpuEngine`，组合两个全连接层、ReLU 和 Softmax，检查一次全批量更新前后的 MSE。

## Metal 资源管理

使用 CPU 的目标链接 `neuralforge::neuralforge`。启用 Metal 的目标链接 `neuralforge::gpu`，由 [CMake](../../cmake/Gpu.cmake) 传递适配器依赖。默认关闭 `NEURALFORGE_ENABLE_METAL`，此时无需 GPU 静态库，请求 Metal 返回 `backend_unavailable`。

所有翻译单元共享同一份 `GpuContext` 定义。启用 Metal 时，头文件引用适配器的构造函数，在程序初始化时注册工厂。`neuralforge::gpu` 还会保留适配器静态库的注册代码，支持主程序只调用业务库的场景。只链接核心的模块也能在初始化完成后使用该工厂。建议在 `main` 中创建引擎，避免依赖不同翻译单元的全局对象初始化顺序。每个上下文持有自己的设备状态，借用适配器的静态操作表，在分配、映射和提交计算时调用对应的实现。

在 macOS 上按[测试说明](../development/testing-and-performance.md#metal-资源测试)启用 Metal 后，`neuralforge::gpu` 自动链接 `neuralforge_metal` 和系统框架。该静态库只编译 [metal_context.mm](../../src/backend/metal/metal_context.mm)，其中嵌入的着色器源码由设备在首次计算时编译。

[`GpuContext::create`](../../include/neuralforge/backend/gpu/gpu_context.h) 接受 `DeviceInfo`，返回 `std::expected<std::shared_ptr<GpuContext>, ContextError>`。每个成功创建的上下文独占一条命令队列。工厂不会自动改用 CPU。

| 条件 | 错误 |
| --- | --- |
| 传入 CPU、未知后端或非零 Metal 编号 | `invalid_device` |
| Metal 未开启、没有默认设备或请求 CUDA | `backend_unavailable` |
| 创建命令队列失败 | `initialization_failure` |
| 创建上下文时 C++ 内存分配失败 | `allocation_failure` |

[`GpuAllocation<T>::create(context, count)`](../../include/neuralforge/backend/gpu/gpu_allocation.h) 检查上下文所有权和字节数溢出，接受无 cv 限定的算术类型（排除 `bool`）及 `f16`。元素类型能存入缓冲区并不保证某个算子支持该精度。零元素分配保留上下文，跳过原生缓冲区创建。

[Metal 实现](../../src/backend/metal/metal_context.mm) 检查 `maxBufferLength`，超限返回 `size_overflow`。非空分配使用 [Metal 共享存储模式](https://developer.apple.com/documentation/metal/mtlresourceoptions/storagemodeshared)，创建缓冲区失败返回 `allocation_failure`。缓冲区先于上下文释放。Storage 不公开原生句柄或宿主视图，后续读写需要在 CPU 与 GPU 访问之间完成同步。

## 文件边界和实现验收

`core/` 定义设备信息、上下文约束和 [Allocation 基类](../../include/neuralforge/core/allocation.h)。`backend/cpu/` 实现 [CpuContext](../../include/neuralforge/backend/cpu/cpu_context.h) 与 [CpuAllocation](../../include/neuralforge/backend/cpu/cpu_allocation.h)。使用这些内部类型的后端代码需直接包含对应头文件。`engine/` 组合 Storage、Tensor 和 CpuEngine。后端资源层不依赖 Tensor 或神经网络算法。

`backend/gpu/` 定义 GPU 上下文和资源接口。原生设备和队列由独立编译的适配器持有。CPU 与 Metal 共用[按布局打包的实现](../../include/neuralforge/engine/detail/transfer.h)。当前 GPU 计算同步完成，尚未开放异步提交接口。

实现时至少覆盖：共享视图写入可见性、clone 独立性、跨设备往返数值、非连续复制的逻辑顺序、标量与零元素、元素数及字节数溢出、上下文不匹配、失败前校验、资源析构次数和引擎外观先销毁后的释放。GPU 测试使用真实设备；设备缺失时明确跳过设备测试，不能以 CPU 模拟结果声称 GPU 已通过。

现有 Matrix 继续服务 L1 CPU 代数运算；第一版 CPU Tensor 存储不把行列信息再塞进 allocation。连接现有 Matrix 算子时须明确复制适配成本，或补充接受布局/视图的内核，不能把共享非连续 Tensor 强制当成现有 Matrix。

## 参考对应关系

[neuralnet.cpp 参考版本](../README.md#参考来源) 中的相关实现位于 `include/neuralnet.cpp/` 目录。

| 文件 | 参考内容 |
| --- | --- |
| `compute_tensor.hpp` | `Tensor` 持有 CPU/GPU 存储，底层访问由引擎控制 |
| `compute_engine.hpp` | `ComputeEngine` 提供计算原语 |
| `backend/compute_vk_backend.hpp` | `GpuBuffer` 管理设备资源和延迟销毁 |

本设计保留引擎驱动和同层后端的思路，结合本项目已有的多维 Shape/TensorLayout，将 allocation 与布局分开，并采用资源持有上下文的生命周期方案。参考项目的运行期精度 variant、二维 Matrix 存储和非拥有引擎绑定不直接照搬。
