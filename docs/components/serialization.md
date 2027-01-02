# 模型交换与权重文件

| 使用场景 | 接口 | 文件内容 |
| --- | --- | --- |
| 已创建 Sequential，只恢复参数 | [`save_weights` 和 `load_weights`](../../include/neuralforge/io/safetensors.h) | Safetensors 命名张量 |
| 从文件重建 GPT | [`save_gpt` 和 `load_gpt<T>`](../../include/neuralforge/io/gpt_safetensors.h) | Safetensors 命名张量和 GPT 结构配置 |
| 从完整轮次恢复 GPT 训练 | [`save_gpt_checkpoint` 和 `load_gpt_checkpoint<T>`](../../include/neuralforge/io/gpt_checkpoint.h) | Safetensors 模型、AdamW 状态、训练进度和洗牌随机流 |
| 从文件恢复顺序网络 | [`save_model` 和 `load_model<T>`](../../include/neuralforge/io/onnx.h) | ONNX 推理图和内嵌参数 |

两种格式都支持 `f16`、`float`、`double`，要求读取类型与文件一致。只有训练断点记录优化器状态、训练轮次和洗牌随机流。所有接口均不保存累计梯度。

## 构建

计算核心的 CMake 目标是 `neuralforge::neuralforge`。使用 Safetensors 时链接 `neuralforge::safetensors`，使用 ONNX 时链接 `neuralforge::onnx`。两个适配器可以独立启用，都传递核心依赖。

首次配置默认启用 Safetensors，关闭 ONNX。通过 `add_subdirectory` 引入时默认值相同，父项目的 `BUILD_TESTING` 不会开启本项目的测试。复用已有构建目录时，CMake 保留上次的选项值。

- Safetensors 使用仓库内置的 [nlohmann/json 3.12.0](../../lib/nlohmann/json.hpp) 解析文件头，离线构建无需额外配置。仅链接计算核心时不会引入 JSON。设置 `-DNEURALFORGE_ENABLE_SAFETENSORS=OFF` 可关闭 Safetensors，仍能训练 XOR。
- ONNX 默认关闭。打开 `NEURALFORGE_ENABLE_ONNX` 后需要 Protobuf C++ 库及匹配的 `protoc`。非系统安装可通过 `-DCMAKE_PREFIX_PATH=/path/to/protobuf` 指定安装前缀。
- 构建默认用[项目内的字段定义](../../proto/neuralforge_onnx.proto)生成 C++ 代码。它使用 [ONNX 标准字段编号](https://github.com/onnx/onnx/blob/v1.17.0/onnx/onnx.proto)，只声明本适配器需要的字段。要用完整定义，可设置 `-DNEURALFORGE_ONNX_PROTO_FILE=/path/to/onnx.proto`，使用 IR 10 或更新的官方 proto2 文件。生成文件位于构建目录，包名隔离以避免和 ONNX SDK 冲突。

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DNEURALFORGE_ENABLE_SAFETENSORS=ON -DNEURALFORGE_ENABLE_ONNX=ON
cmake --build build --target xor_training safetensors_test gpt_safetensors_test serialization_test onnx_test
ctest --test-dir build -R '^(safetensors|gpt_safetensors|serialization|onnx)_test$' --output-on-failure
```

## XOR 示例

```sh
./build/xor_training 5489 2 --shuffle 42 --save build/xor.safetensors
./build/xor_training --load build/xor.safetensors
./build/xor_training 5489 2 --shuffle 42 --save build/xor.onnx
./build/xor_training --load build/xor.onnx
```

每次训练完成 400 次更新。加载时跳过训练，直接评估四个样本。示例使用 `double`。以下函数创建相同的网络，载入上面保存的 Safetensors 权重，再导出 ONNX 模型。

```cpp
#include <expected>

#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/io/io_result.h>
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
    if (auto status = load_weights(cpu, *model, "build/xor.safetensors"); !status) {
        return status;
    }
    return save_model(cpu, *model, "build/converted.onnx");
}
```

对生成的文件调用 `load_model<double>(cpu, "build/converted.onnx")`，成功后直接使用返回的 `Sequential<double>`。

## Safetensors 参数名与形状

`save_weights` 和 `load_weights` 都要求文件扩展名为 `.safetensors`。其他扩展名返回 `invalid_argument`。

权重键名匹配 PyTorch 默认编号的 `torch.nn.Sequential`。层编号从零开始，ReLU 和 Softmax 各占一个层位置，文件中没有对应的参数。示例的键名和形状如下。

| 层 | 文件中的键 | 文件形状 | 框架内形状 |
| --- | --- | --- | --- |
| Linear 0 | `0.weight` | `[4,2]` | `[4,2]` |
| Linear 0 | `0.bias` | `[4]` | `[4,1]` |
| Linear 2 | `2.weight` | `[1,4]` | `[1,4]` |
| Linear 2 | `2.bias` | `[1]` | `[1,1]` |

[Safetensors 格式](https://github.com/safetensors/safetensors#format) 使用小端 64 位头长度、JSON 头和连续数据区。读取时按名称匹配，允许文件内顺序变化。键、类型、形状和数据区间须全部匹配。格式本身不含数据校验和，长度不变的浮点数据位翻转可能无法发现。

保存通过引擎按逻辑顺序读取，支持非连续源。CPU 和 Metal 加载时都先解码到独立缓冲，再由 [`write_many`](tensor.md#公共引擎的宿主读写) 统一写回。失败时全部参数保持原值。目标须连续，重叠区域的值须逐位相同。已有模型副本及参数句柄可观察到新值，原有梯度保持不变。请在依赖旧权重的反向传播全部结束后加载。

## GPT 模型文件

[`save_gpt(engine, model, path)` 和 `load_gpt<T>(engine, path)`](../../include/neuralforge/io/gpt_safetensors.h) 使用 `.safetensors` 文件。调用方链接 `neuralforge::safetensors`。下面的函数将已有模型保存到磁盘，再在同一引擎上加载一份独立模型。

```cpp
#include <expected>
#include <filesystem>

#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/io/gpt_safetensors.h>
#include <neuralforge/io/io_result.h>
#include <neuralforge/model/gpt.h>

neuralforge::IOResult<neuralforge::GPT<float>> round_trip(const neuralforge::CpuEngine& cpu, const neuralforge::GPT<float>& model, const std::filesystem::path& path) {
    if (auto saved = neuralforge::save_gpt(cpu, model, path); !saved) {
        return std::unexpected(saved.error());
    }
    return neuralforge::load_gpt<float>(cpu, path);
}
```

文件头 `__metadata__` 的值都是字符串。`neuralforge.model=gpt` 和 `neuralforge.version=1` 标识模型和布局版本。结构字段为 `vocab_size`、`block_size`、`num_layers`、`num_heads`、`embed_dim`、`hidden_dim` 和 `tie_weights`。尺寸用正十进制数，隐藏宽度保存展开后的实际值，权重共享标志为 `true` 或 `false`。

下表用 V、S、C、D 分别表示词表大小、最大序列长度、嵌入宽度、前馈隐藏宽度。每块的键以 `transformer.h.<i>.` 开头，层号从 0 开始。

| 范围 | 键前缀 | `.weight` 形状 | `.bias` 形状 |
| --- | --- | --- | --- |
| 整体 | `transformer.wte` 和 `transformer.wpe` | `[V,C]`、`[S,C]` | 无 |
| 每块 | `ln_1` 和 `ln_2` | `[C]` | `[C]` |
| 每块 | `attn.c_attn` | `[3C,C]` | `[3C]` |
| 每块 | `attn.c_proj` | `[C,C]` | `[C]` |
| 每块 | `mlp.c_fc` | `[D,C]` | `[D]` |
| 每块 | `mlp.c_proj` | `[C,D]` | `[C]` |
| 整体 | `transformer.ln_f` | `[C]` | `[C]` |
| 独立投影 | `lm_head` | `[V,C]` | 无 |

共享词表时只保存 `transformer.wte.weight`，加载时让输出投影重新引用这张表。线性权重按 `[out,in]` 排列。`attn.c_attn` 的行和偏置按头交错，每个头内依次为 Q、K、V。外部模型即使键名相同，也要核对投影方向、QKV 排列和结构元数据。分词规则由调用方提供，[命令行示例](gpt.md#保存模型与独立推理)固定使用字节词表。

加载时先校验配置、键名、类型、形状和字节区间，再创建模型并批量写入参数。CPU 可读写 F16、F32 和 F64，Metal 使用 F32。[专项测试](../../tests/gpt_safetensors_test.cpp) 核对权重、输出以及共享关系，并在 Metal 可用时验证跨后端读写。

## GPT 训练断点

[`GPTCheckpoint<T>`](../../include/neuralforge/training/gpt_state.h) 持有模型、按模型参数顺序绑定的 AdamW 和 `GPTTrainingProgress`。在一轮结束后调用 `save_gpt_checkpoint(engine, checkpoint, path)`。调用 `load_gpt_checkpoint<T>(engine, path)` 可以在目标引擎上重建这些对象，接着用 `progress.shuffle` 生成下一轮样本顺序。参见[命令行示例](gpt.md#断点续训)。

断点不含累计梯度。`load_gpt_checkpoint` 用 [`from_state_direct`](adamw.md#保存和恢复状态) 恢复优化器，续训时调用 `optimizer.step(engine, gradients)` 传入当批梯度。已有的版本 1 断点沿用相同格式。

断点扩展了 GPT 模型文件，额外包含以下内容。

| 字段或张量 | 含义 |
| --- | --- |
| `neuralforge.checkpoint` | 断点版本，当前为 `1`。推理和续训入口会拒绝彼此的文件 |
| `epoch`、`batch_size`、`samples_per_epoch`、`adamw.step` | 已完成轮次、每批窗口数、每轮窗口数和更新步数。每批更新一次，包含尾批 |
| `seed`、`shuffle_mt19937_64` | 初始种子和下一轮洗牌前的随机引擎状态。序列化采用当前 C++ 标准库的经典区域设置 |
| `data_fingerprint` | 调用方提供的 64 位数据标识，训练示例对原始语料计算 FNV-1a。用于检测语料变化，不提供完整性认证 |
| `adamw.learning_rate`、`adamw.beta1`、`adamw.beta2`、`adamw.epsilon`、`adamw.weight_decay`、`adamw.fuse_parameters` | AdamW 原始配置，浮点字段按可往返的十进制文本写入 |
| `adamw.no_decay` | 按独立参数顺序排列的字符串，逐项用 `1` 表示免衰减、`0` 表示参与衰减 |
| `adamw.exp_avg.<参数名>`、`adamw.exp_avg_sq.<参数名>` | 与对应参数同形的[一阶矩和二阶矩](adamw.md#保存和恢复状态)。F16 和 F32 模型使用 F32 矩，F64 模型使用 F64 矩 |

保存和加载都会检查训练进度及洗牌状态。更新步数须等于已完成轮数乘每轮批次数，洗牌状态字不能全为零。若标准库另存游标，游标须在有效范围内。保存时先校验进度和洗牌状态，再读取模型和优化器数据。校验失败会返回 `invalid_argument`，保留上一个断点。

加载时还会核对模型字段、两组矩和全部字节区间。断点拒绝非有限权重或矩。语料本身和文件路径不写入断点，继续训练前需由调用方验证数据指纹和训练窗口数。每次写入使用与模型导出相同的临时文件替换流程。

## ONNX 支持范围

导出使用 IR 8、默认域 opset 17。外部张量按 `[batch, features]` 排列，批大小可变。内部模型继续按列存放样本。Linear 对应 [Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html)，按 `X × Wᵀ + b` 执行，`transB=1`，偏置为一维。ReLU 对应 [Relu](https://onnx.ai/onnx/operators/onnx__Relu.html)。

- 导入支持 IR 7 至 10、默认域 opset 13 至 21。要求单输入单输出、二维端口，算子限于按拓扑顺序组成一条链的 Gemm、Relu 和 Softmax。
- 导入时校验文件中固定维度的一致性。转换后的 `Sequential` 只保留各层实际要求的形状约束，允许更换批大小。纯激活模型还允许更换特征数，例如从固定 `[1, 2]` 的 Relu 图导入后，可以处理 `[4, 3]` 的外部输入。重新导出时这两个轴分别为动态的 `batch` 和 `features`。含 Linear 的模型保留由权重确定的特征数。
- [Softmax](https://onnx.ai/onnx/operators/onnx__Softmax.html) 导出时显式指定 `axis=1`，对应外部布局的类别维。导入接受默认轴、`axis=1` 和 `axis=-1`。沿批次维归一化的模型会返回 `unsupported_model`。
- Gemm 要求 `alpha=beta=1`、`transA=0`。支持 `transB=0` 和 `transB=1`，偏置可以省略，或为 `[out]`、`[1,out]`。参数必须是内嵌的 initializer，按名称查找，允许原始数据和对应类型的数值字段。
- 同名 initializer 在用途和转置方式相同时只解码一次。导出按层写入各自的参数值，文件不承诺恢复原有的存储别名关系。
- 不支持分支、外部参数文件、局部函数、训练图或其他算子。导入遇到不支持的语义时返回错误。跨后端推理结果按数值容差比较，特别是半精度下乘加融合可能改变舍入结果。

## 失败与验证

`IOResult<T>` 沿用 `EngineResult<T>` 的错误通道，文件和格式错误使用 `io_error`、`invalid_format`、`unsupported_version`、`unsupported_model` 或 `unsupported_operator`。类型、形状、布局和上下文错误保留对应引擎错误码。保存接口都独占创建同目录的 `<目标>.tmp`，成功关闭后才替换目标，临时文件被占用时原文件保持不变。

[权重测试](../../tests/serialization_test.cpp)、[Safetensors 测试](../../tests/safetensors_test.cpp) 和 [ONNX 测试](../../tests/onnx_test.cpp) 默认使用本地 C++ 实现。另有[跨框架测试](../../tests/model_interop.py)使用 Python 的 `numpy`、`torch`、`safetensors`、`onnx`、`onnxruntime`。选择安装了这些包的解释器后运行以下命令。

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DNEURALFORGE_ENABLE_SAFETENSORS=ON -DNEURALFORGE_ENABLE_ONNX=ON -DNEURALFORGE_TEST_INTEROP=ON
cmake --build build --target xor_training
ctest --test-dir build -R '^model_interop$' --output-on-failure
```
