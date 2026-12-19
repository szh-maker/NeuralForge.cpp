# Storage 与引擎设计草案

Storage 从第一版契约开始统一描述 CPU 和 GPU 存储。引擎负责创建 Tensor、读写与传输数据、执行计算和同步；Storage 持有设备资源，Tensor 将存储与 TensorLayout 组合起来。CPU 引擎与 GPU 引擎位于同一层，上层算法通过同一套引擎契约表达公式。

CPU allocation 工厂和 [Storage 公共头文件](../../include/neuralforge/engine/storage.h) 已接入构建。[CPU 存储例子](../../examples/storage_crtp_example.cpp) 使用公共接口，并随常规测试运行。[Tensor 与 CPU 引擎原型](tensor.md) 使用 `neuralforge::design` 命名空间中的 Storage 原型，提供同步读写、视图和复制。[完整引擎调用草图](../../examples/storage_engine_design.cpp) 目前只做编译检查，GPU allocation、GPU 传输和 Tensor 数学算子仍待实现。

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

Storage 提供 `valid()`、`device()`、`size()`、`size_bytes()` 和有类型的 `belongs_to(context)` 查询。`from_allocation` 是供后端使用的包装入口，只接受已创建的 CPU/GPU allocation，不分配元素或执行计算；CPU 原型引擎通过这个入口组合 Tensor，上层算法只使用 Tensor 与引擎接口。`size()` 是整份 allocation 可供本类型使用的元素数，`size_bytes()` 是经过溢出校验的 `size() * sizeof(T)`，不计内存池对齐和底层分配粒度产生的额外空间。

Allocation 使用 `Allocation<Derived, T, Context>` CRTP 基类，公开查询转发到派生类公开的 `_impl()`，类型别名从基类继承。具体 allocation 通过具体类型的 shared_ptr 持有和销毁，不通过 CRTP 基类指针管理资源。

统一 Storage 使用 `variant<monostate, shared_ptr<CpuAllocation<T>>, shared_ptr<GpuAllocation<T>>>`。monostate 表示 invalid；其余状态必须含非空共享句柄。零元素 allocation 仍然是 valid。variant 负责设备类型的运行期选择，CRTP 负责具体资源的静态查询，两者作用不同。

`from_allocation` 要求传入的 `shared_ptr` 能保持所指 allocation 存活。直接传入 allocation 工厂的返回句柄满足该约定。空指针或没有共享所有者的别名句柄返回 `invalid_allocation`。如果自行构造别名句柄，调用方还须保证其控制块确实维持所指 allocation 的生命周期。

原型在包装时记录 allocation 的不可变容量和设备信息，使公共查询无需实例化所有后端的访问代码。GPU 类型可先前置声明，CPU 示例不需要 GPU SDK；调用 GPU 包装入口或 GPU 上下文查询前，必须提供对应类型的完整实现。复制、移动和 swap 同时处理句柄和元数据，防止移动后遗留旧容量。

Storage 没有原始指针或 span 访问器。CPU 原型通过友元 CpuEngine 在核验设备类型与上下文后取得具体 allocation；只有内部资源类型 `detail::CpuAllocation` 提供借用 span，const 资源返回只读 span，借用不延长资源寿命。Tensor 不公开这个通道。布局处理仍由 TensorLayout 和后端共同完成。拟议 GPU 引擎工厂在后端未编入或设备不可用时返回 `backend_unavailable`。

## 设备身份与资源生命周期

`DeviceInfo{kind, ordinal}` 用于展示 CPU/GPU 和设备编号。执行兼容性另外检查后端上下文身份：两个引擎即使都显示为 GPU 0，也可能使用不同设备上下文、内存池或队列，不能据此直接互用资源。

引擎拥有共享的后端上下文；allocation 保有释放资源所需的上下文所有权。上下文不反向永久持有 allocation，避免引用环。Tensor 不保存一个必须比它活得更久的裸 Engine 指针；引擎外观销毁后，存储仍能正确释放，后续计算仍须通过兼容的引擎。

`CpuAllocation::belongs_to` 接受 `const CpuContext&`，GPU allocation 对应接受具体 GPU 上下文引用。Storage 提供这两种有类型的查询，先检查 variant 中的资源类型，再调用对应 allocation 的 CRTP 接口；invalid 或设备类型不符时返回 false。CPU 实现通过比较上下文对象身份判断归属，具体 allocation 的 shared_ptr 保证上下文存活，不使用 void 指针。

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

以下描述目标接口；存储与视图子集已经在 [CPU 原型](tensor.md) 实现，数学算子和 GPU 接口仍为规划。目标返回值使用统一 `Result<T>`，形状与布局错误保留原始错误码；CPU 原型暂用局部 `EngineResult<T>`。

| 接口 | 输入与输出契约 |
| --- | --- |
| `from_host<T>(shape, values)` | 从连续宿主 span 复制，返回当前引擎的连续 Tensor |
| `zeros<T>(shape)` | 在当前引擎分配并初始化为零 |
| `transpose_view(input)` | 二维轴交换，共享存储，不提交数据搬运 |
| `reshape_view(input, shape)` | 保持逻辑遍历地址序列，共享存储；无法表达则返回布局错误 |
| `slice_view(input, axis, start, count, step)` | 复用布局切片规则，共享存储，允许负步长 |
| `broadcast_view(input, shape)` | 按右对齐规则共享存储，扩展轴使用零步长 |
| `clone(input)` | 输入须属于当前上下文；复制逻辑元素到新的连续存储 |
| `copy_from(source_engine, input)` | 源引擎校验并读取输入，目标引擎分配独立连续存储；同设备调用也执行深拷贝 |
| `read(input, destination)` | 按逻辑行主序写入宿主 span；数量必须相等，成功返回后可读 |
| `write(output, values)` | 按逻辑行主序覆盖既有存储，保留 allocation 身份；数量必须相等 |
| `matmul(a, b)` | 二维矩阵乘法，输出独立连续存储；形状与精度规则沿用现有算子 |
| `add_column_bias(input, bias)` | `(M,N) + (M,1)`，输出独立连续存储 |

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

v 和 c 的数值已由 CPU 原型运行验证；g 仍为 GPU 实现后的验收预期，目前没有执行 GPU 验证。CPU 例子的第三组数值来自另一 CPU 上下文，不能据此声称 GPU 已可用。草图的 `affine_example` 另外展示同一份 `matmul → add_column_bias` 公式分别针对 CPU、GPU 引擎实例化；算法中没有设备分支。

使用支持本项目 C++26 和标准库的编译器做语法检查：

```sh
clang++ -std=c++26 -Wall -Wextra -Wpedantic -Iinclude -fsyntax-only examples/storage_engine_design.cpp
```

该检查验证 Tensor/Engine 接口声明、模板调用和错误传递的 C++ 语法；不验证其函数实现、链接、数值结果或 GPU 资源生命周期。Tensor/Engine 草图放在 `storage_design` 命名空间，复用 `neuralforge::design::Storage` 原型；可执行的 CPU 子集放在 `neuralforge::design`。原型均不加入公共库 API；启用 `NEURALFORGE_BUILD_EXAMPLES` 时，CMake 通过 OBJECT 目标编译完整草图，不尝试链接未实现的后端。

## 文件边界和实现验收

当前设备信息和 Allocation/CpuAllocation 位于 `core/`。正式接入后端时，将具体 allocation 拆到 `backend/cpu/` 与所选 GPU 后端目录，统一 Storage、Tensor 和引擎契约放在 `engine/`。后端资源层不依赖 Tensor 或神经网络算法；公共引擎契约不包含具体后端 SDK。

CPU/GPU 的共同契约在本阶段一起设计；具体资源分配和内核可以分别实现。GPU API 的选择、异步提交 API 和运行期引擎选择方式仍待决定，不影响本草案的同层组织。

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
