# 测试与优化

先通过可独立验证的结果确认正确性，再根据测量优化。模板头文件只被包含时，不会实例化全部成员；必须实际构造对象并调用目标接口。

## 当前构建与验证

在项目根目录执行：

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

当前库目标为 `neuralforge::neuralforge`，通过 INTERFACE 传递包含目录和 C++26 要求。使用 Ninja 或 Makefile 生成器时，编译数据库位于 `build/compile_commands.json`。测试与示例自行依赖库目标，库不依赖测试框架或应用入口。

`neuralforge_header_check` 为每个公共头文件生成独立翻译单元，验证其可独立包含。现有测试覆盖 Matrix、表达式、矩阵乘法、广播与归约、F16 转换；[matrix_ops_test.cpp](../../tests/matrix_ops_test.cpp) 还检查多样本仿射计算的有限差分梯度、空和、输出尺寸溢出及累加精度。测试使用显式检查，在 Release 下也执行，不能只依赖会被 NDEBUG 移除的 assert。

[device_test.cpp](../../tests/device_test.cpp) 验证后端、设备编号和设备类别的关系。[context_test.cpp](../../tests/context_test.cpp) 在编译期检查 `DeviceContext` 约束，运行时验证引擎副本共享上下文、同设备独立上下文之间的访问限制。

[engine_test.cpp](../../tests/engine_test.cpp) 验证 `Engine<E, T>` 的元素类型限制、缺少后端操作时的编译期拒绝，以及基础读写能力与矩阵乘法能力的区分。运行时用受约束的泛型函数写入带偏移的视图，检查克隆的独立性和引擎移动赋值。

[allocation_test.cpp](../../tests/allocation_test.cpp) 覆盖空上下文、无共享所有者的别名句柄、零元素、字节数溢出、上下文归属和共享资源生命周期。设备、上下文、Allocation 和 `backend/cpu/` 的头文件均参与独立编译检查。

`engine/storage.h` 也参与独立编译检查。`BUILD_TESTING=ON` 时，[storage_crtp_example.cpp](../../examples/storage_crtp_example.cpp) 直接验证公共 Storage 的复制、移动、归属、资源释放和无所有权句柄的拒绝行为。

可执行设计原型采用可选构建，不进入公共头文件集合：

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DNEURALFORGE_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

开启示例后还编译 Tensor CPU 例子，并通过 OBJECT 目标检查完整 CPU/GPU 接口草图。启用测试时，CTest 增加 Tensor 例子以及 [tensor_engine_design_test.cpp](../../tests/tensor_engine_design_test.cpp)，检查共享视图、克隆、上下文复制、失败前校验、零元素、移动状态和边界类型。具体契约见 [Tensor 原型](../components/tensor.md)。

## Metal 资源测试

常规构建执行 [gpu_context_test.cpp](../../tests/gpu_context_test.cpp) 和 [gpu_engine_test.cpp](../../tests/gpu_engine_test.cpp)，检查设备选择、错误映射、元素类型和跨引擎复制约束。[第二个翻译单元](../../tests/gpu_engine_link_test.cpp) 始终只链接核心目标，同时引用工厂和张量分配。开启 Metal 时，即使没有设备，测试也会检查两个翻译单元能否找到已链接的适配器。有设备时再验证跨模块分配。[独立入口测试](../../tests/gpu_adapter_link_test.cpp) 还验证主程序只调用业务库时也能保留适配器。关闭 Metal 时仅靠头文件即可链接，请求 `metal:0` 返回 `backend_unavailable`。[metal_matmul_params_test.cpp](../../tests/metal_matmul_params_test.cpp) 在宿主端检查步长编码和 32 位索引边界，无需 GPU。

在 macOS 上可单独构建并运行资源测试，不需要模型文件或第三方数据集。

```sh
cmake -S . -B build-metal -DNEURALFORGE_ENABLE_METAL=ON -DBUILD_TESTING=ON -DNEURALFORGE_ENABLE_SAFETENSORS=OFF
cmake --build build-metal --target gpu_context_test gpu_engine_test gpu_adapter_link_test metal_matmul_params_test metal_allocation_test metal_engine_test metal_activation_test
ctest --test-dir build-metal -R '^(gpu|metal)_' -V
```

`metal_source_test` 通过 `xcrun` 检查三个独立的 `.metal` 文件和构建目录中的 `metal/embedded.metal`。后者与运行时传给 Metal 的源码一致。此测试无需 GPU。当 `xcrun` 找不到 Metal Toolchain 时显示 `Skipped`。如果本机有可直接运行的编译器，可在配置时指定 `-DNEURALFORGE_METAL_COMPILER=/path/to/metal`。显式指定的编译器无法运行或源码编译出错时，测试失败。

[metal_allocation_test.cpp](../../tests/metal_allocation_test.cpp) 通过系统默认 GPU 验证真实分配、空资源、容量上限、Storage 归属和释放顺序。[metal_engine_test.cpp](../../tests/metal_engine_test.cpp) 验证跨设备复制、视图读写、空张量、标量和 `f16` 位模式。矩阵测试从 `(37,19) × (19,35)` 开始，依次执行矩阵乘法、列偏置加法和沿列求和，逐步对照 CPU 结果。其他用例覆盖共享存储、转置、负步长、广播、空维度和索引溢出。全连接层用手算值检查 `Linear<float>` 的前向输出及 `dx`、`dw`、`db`。

原地更新测试检查偏移、完全重合、错位重叠、互不相交的共享区间以及非连续源。训练测试以相同种子在 CPU 和 GPU 上按尺寸创建全连接层，执行两次梯度累积和一次 SGD 更新，对照更新前后的预测值。

[metal_activation_test.cpp](../../tests/metal_activation_test.cpp) 对照 CPU 检查 ReLU、Softmax 和 MSE 的前向及反向，覆盖极小梯度、非有限值、共享视图和跨多轮的平方差归约。XOR 用例以同一随机种子初始化两个全连接层，比较两种引擎上单次 SGD 更新前后的 MSE，并检查损失下降。

没有默认设备时三项真机测试返回 77，CTest 显示 `Skipped`。命令队列、缓冲区、计算管线创建失败或计算出错都会导致测试失败。

## 组件验收

| 阶段 | 核心验证 |
| --- | --- |
| 当前 Matrix | 初始化、行主序索引、深拷贝独立性、自赋值、移动后源对象、空矩阵形状 |
| Matrix 扩展 | span 的 const 语义、fill、swap、reshape 成功及失败后状态、生命周期规则 |
| 通用算子 | 手算小矩阵、非方阵、零维度、尾块、覆盖与累加、别名规则 |
| 网络层 | 前向参考值、有限差分梯度检查、多个样本、梯度累加 |
| 训练闭环 | 固定随机种子、小数据拟合、一次参数更新对照、保存加载往返 |
| 新后端 | 与 CPU 基准实现比较，覆盖相同形状与数值边界 |

浮点计算使用绝对与相对误差容限；数据复制等预期精确的操作可以精确比较。对含求和的并行算法，不能凭数学结合律承诺浮点结果逐位一致；需要固定求和顺序或明确误差范围。

现有测试覆盖索引越界、尺寸溢出和截断文件等错误。构造异常和内存耗尽仍需专门的故障注入测试。

Shape 和 TensorLayout 的测试各使用两个翻译单元，检查头文件重复定义导致的链接问题。所有权、视图或缓冲区行为变化时，按需使用地址与未定义行为检查工具。

## 优化顺序

1. 保留简单、可对照的正确实现，记录输入形状和元素类型。
2. 测量时间与分配，先定位重复复制、初始化或临时对象。
3. 根据瓶颈加入输出缓冲复用、缓存分块和向量化。
4. 计算量足够时再引入线程调度；GPU、混合精度和算子融合另行验证。

基准放在后续的 `benchmarks/`，记录编译器、编译选项、硬件、预热和重复测量方式。不直接沿用参考项目的分块大小、并行阈值或速度数据。

默认不启用会改变 NaN、Inf 或浮点运算语义的激进选项。性能优化必须同时说明数值影响；没有测量依据时，不增加手写 SIMD、内存池或复杂模板策略。
