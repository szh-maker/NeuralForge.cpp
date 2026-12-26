# 模型交换与权重文件

| 使用场景 | 接口 | 文件内容 |
| --- | --- | --- |
| 已创建网络，只恢复参数 | [`save_weights` 和 `load_weights`](../../include/neuralforge/io/safetensors.h) | Safetensors 命名张量 |
| 从文件恢复顺序网络 | [`save_model` 和 `load_model<T>`](../../include/neuralforge/io/onnx.h) | ONNX 推理图和内嵌参数 |
| 读取早期示例 | `load_weights` | NFW v1，只读 |

两种新格式都支持 `f16`、`float`、`double`，要求读取类型与文件一致。文件不记录梯度、优化器状态、训练轮次和随机数状态。

## 构建

计算核心的 CMake 目标是 `neuralforge::neuralforge`。使用 Safetensors 时链接 `neuralforge::safetensors`，使用 ONNX 时链接 `neuralforge::onnx`。两个适配器可以独立启用，都传递核心依赖。

首次配置时，顶层项目开启测试或示例会默认启用 Safetensors。两者都关闭时，计算核心默认不查找或下载 JSON。用 `add_subdirectory` 引入时，两个适配器默认关闭，父项目的 `BUILD_TESTING` 不会开启本项目的测试。需要权重读写时，在引入前设置 `NEURALFORGE_ENABLE_SAFETENSORS=ON`。复用已有构建目录时，CMake 保留上次的选项值。

- Safetensors 通过 nlohmann/json 解析文件头。启用时 CMake 优先查找已安装的包或头文件，找不到时通过 FetchContent 获取 3.12.0。离线配置可设置 `NEURALFORGE_JSON_INCLUDE_DIR`，其下须有 `nlohmann/json.hpp`。设置 `-DNEURALFORGE_ENABLE_SAFETENSORS=OFF` 仍可训练 XOR，可执行文件会关闭 Safetensors 读写及 NFW 加载。
- ONNX 默认关闭。打开 `NEURALFORGE_ENABLE_ONNX` 后需要 Protobuf C++ 库及匹配的 `protoc`。非系统安装可通过 `-DCMAKE_PREFIX_PATH=/path/to/protobuf` 指定安装前缀。
- 构建默认用[项目内的字段定义](../../proto/neuralforge_onnx.proto)生成 C++ 代码。它使用 [ONNX 标准字段编号](https://github.com/onnx/onnx/blob/v1.17.0/onnx/onnx.proto)，只声明本适配器需要的字段。要用完整定义，可设置 `-DNEURALFORGE_ONNX_PROTO_FILE=/path/to/onnx.proto`，使用 IR 10 或更新的官方 proto2 文件。生成文件位于构建目录，包名隔离以避免和 ONNX SDK 冲突。

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DNEURALFORGE_ENABLE_SAFETENSORS=ON -DNEURALFORGE_ENABLE_ONNX=ON
cmake --build build --target xor_training safetensors_test serialization_test onnx_test
ctest --test-dir build -R '^(safetensors|serialization|onnx)_test$' --output-on-failure
```

## XOR 示例

```sh
./build/xor_training 5489 2 --shuffle 42 --save build/xor.safetensors
./build/xor_training --load build/xor.safetensors
./build/xor_training 5489 2 --shuffle 42 --save build/xor.onnx
./build/xor_training --load build/xor.onnx
```

每次训练完成 400 次更新。加载时跳过训练，直接评估四个样本。示例使用 `double`，可通过下面的方式将原有 XOR 权重转换成 ONNX。

```cpp
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/io/onnx.h>
#include <neuralforge/io/safetensors.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/relu.h>

neuralforge::IOResult<void> convert_xor(const neuralforge::CpuEngine& cpu) {
    using namespace neuralforge;
    auto model = Sequential<double>::create(cpu, LinearSpec{2, 4}, ReLU<double>{}, LinearSpec{4, 1});
    if (!model) {
        return std::unexpected(model.error());
    }
    if (auto status = load_weights(cpu, *model, "xor.nfw"); !status) {
        return status;
    }
    if (auto status = save_weights(cpu, *model, "xor.safetensors"); !status) {
        return status;
    }
    return save_model(cpu, *model, "xor.onnx");
}
```

对生成的文件调用 `load_model<double>(cpu, "xor.onnx")`，成功后直接使用返回的 `Sequential<double>`。旧头文件 `model/serialization.h` 保留为权重接口的兼容入口。

## Safetensors 参数名与形状

权重键名匹配 PyTorch 默认编号的 `torch.nn.Sequential`。层编号从零开始，ReLU 和 Softmax 各占一个层位置，文件中没有对应的参数。示例的键名和形状如下。

| 层 | 文件中的键 | 文件形状 | 框架内形状 |
| --- | --- | --- | --- |
| Linear 0 | `0.weight` | `[4,2]` | `[4,2]` |
| Linear 0 | `0.bias` | `[4]` | `[4,1]` |
| Linear 2 | `2.weight` | `[1,4]` | `[1,4]` |
| Linear 2 | `2.bias` | `[1]` | `[1,1]` |

[Safetensors 格式](https://github.com/safetensors/safetensors#format) 使用小端 64 位头长度、JSON 头和连续数据区。读取时按名称匹配，允许文件内顺序变化。键、类型、形状和数据区间须全部匹配。格式本身不含数据校验和，长度不变的浮点数据位翻转可能无法发现。

保存通过引擎按逻辑顺序读取，支持非连续源。加载使用独立缓冲，全部检查通过后由 `write_many` 一次写回。目标须连续，重叠区域的值须逐位相同。已有模型副本及参数句柄可观察到新值，原有梯度保持不变。请在依赖旧权重的反向传播全部结束后加载。

## ONNX 支持范围

导出使用 IR 8、默认域 opset 17。外部张量按 `[batch, features]` 排列，批大小可变。内部模型继续按列存放样本。Linear 对应 [Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html)，按 `X × Wᵀ + b` 执行，`transB=1`，偏置为一维。ReLU 对应 [Relu](https://onnx.ai/onnx/operators/onnx__Relu.html)。

- 导入支持 IR 7 至 10、默认域 opset 13 至 21。要求单输入单输出、二维端口，算子限于按拓扑顺序组成一条链的 Gemm、Relu 和 Softmax。
- 导入时校验文件中固定维度的一致性。转换后的 `Sequential` 只保留各层实际要求的形状约束，允许更换批大小。纯激活模型还允许更换特征数，例如从固定 `[1, 2]` 的 Relu 图导入后，可以处理 `[4, 3]` 的外部输入。重新导出时这两个轴分别为动态的 `batch` 和 `features`。含 Linear 的模型保留由权重确定的特征数。
- [Softmax](https://onnx.ai/onnx/operators/onnx__Softmax.html) 导出时显式指定 `axis=1`，对应外部布局的类别维。导入接受默认轴、`axis=1` 和 `axis=-1`。沿批次维归一化的模型会返回 `unsupported_model`。
- Gemm 要求 `alpha=beta=1`、`transA=0`。支持 `transB=0` 和 `transB=1`，偏置可以省略，或为 `[out]`、`[1,out]`。参数必须是内嵌的 initializer，按名称查找，允许原始数据和对应类型的数值字段。
- 同名 initializer 在用途和转置方式相同时只解码一次。导出按层写入各自的参数值，文件不承诺恢复原有的存储别名关系。
- 不支持分支、外部参数文件、局部函数、训练图或其他算子。导入遇到不支持的语义时返回错误。跨后端推理结果按数值容差比较，特别是半精度下乘加融合可能改变舍入结果。

## 失败与验证

`IOResult<T>` 沿用 `EngineResult<T>` 的错误通道，文件和格式错误使用 `io_error`、`invalid_format`、`unsupported_version`、`unsupported_model` 或 `unsupported_operator`。类型、形状、布局和上下文错误保留对应引擎错误码。两种保存接口都独占创建同目录的 `<目标>.tmp`，成功关闭后才替换目标，临时文件被占用时原文件保持不变。

[权重测试](../../tests/serialization_test.cpp)、[Safetensors 测试](../../tests/safetensors_test.cpp) 和 [ONNX 测试](../../tests/onnx_test.cpp) 默认使用本地 C++ 实现。另有[跨框架测试](../../tests/model_interop.py)使用 Python 的 `numpy`、`torch`、`safetensors`、`onnx`、`onnxruntime`。选择安装了这些包的解释器后运行以下命令。

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DNEURALFORGE_ENABLE_SAFETENSORS=ON -DNEURALFORGE_ENABLE_ONNX=ON -DNEURALFORGE_TEST_INTEROP=ON
cmake --build build --target xor_training
ctest --test-dir build -R '^model_interop$' --output-on-failure
```
