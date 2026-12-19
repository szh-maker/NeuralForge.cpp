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

[allocation_test.cpp](../../tests/allocation_test.cpp) 覆盖 CpuAllocation 的空上下文错误码、零元素、字节数溢出、上下文归属和共享资源生命周期；`core/device.h` 与 `core/allocation.h` 已加入独立头文件编译检查。

`engine/storage.h` 也参与独立编译检查。`BUILD_TESTING=ON` 时，[storage_crtp_example.cpp](../../examples/storage_crtp_example.cpp) 直接验证公共 Storage 的复制、移动、归属、资源释放和无所有权句柄的拒绝行为。

可执行设计原型采用可选构建，不进入公共头文件集合：

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DNEURALFORGE_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

开启示例后还编译 Tensor CPU 例子，并通过 OBJECT 目标检查完整 CPU/GPU 接口草图。启用测试时，CTest 增加 Tensor 例子以及 [tensor_engine_design_test.cpp](../../tests/tensor_engine_design_test.cpp)，检查共享视图、克隆、上下文复制、失败前校验、零元素、移动状态和边界类型。具体契约见 [Tensor 原型](../components/tensor.md)。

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

当前测试没有覆盖构造异常、分配失败或非法索引访问。错误策略确定后，为相应契约补充验证；不要从现有测试通过推断这些路径已经验证。

Header-only 还需要在后续接口增多时补充多个翻译单元的链接检查，发现非 inline 定义引起的重复符号。所有权、视图或缓冲区行为变化时，按需使用地址与未定义行为检查工具。

## 优化顺序

1. 保留简单、可对照的正确实现，记录输入形状和元素类型。
2. 测量时间与分配，先定位重复复制、初始化或临时对象。
3. 根据瓶颈加入输出缓冲复用、缓存分块和向量化。
4. 计算量足够时再引入线程调度；GPU、混合精度和算子融合另行验证。

基准放在后续的 `benchmarks/`，记录编译器、编译选项、硬件、预热和重复测量方式。不直接沿用参考项目的分块大小、并行阈值或速度数据。

默认不启用会改变 NaN、Inf 或浮点运算语义的激进选项。性能优化必须同时说明数值影响；没有测量依据时，不增加手写 SIMD、内存池或复杂模板策略。
