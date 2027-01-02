# NeuralForge.cpp

NeuralForge.cpp 是一个用 C++26 编写的神经网络框架。计算核心和通用 GPU 接口仅使用头文件。Metal 和 ONNX 适配器按需单独编译。你可以从一个四样本的 XOR 例子开始，跟踪每一层的前向计算、手写反向传播和 SGD 权重更新。

示例默认使用 CPU。模型通过 `Sequential` 组合 `Linear`、`ReLU` 和 [`Softmax`](docs/components/softmax.md)。macOS 可选启用 [GpuEngine](docs/components/storage.md#gpu-张量传输)，支持张量视图、同步传输、[Metal 单精度运算](docs/components/storage.md#metal-矩阵运算)和[分类评估](docs/components/classification-metrics.md)。[XOR 测试](tests/metal_activation_test.cpp) 和[三分类测试](tests/metal_cross_entropy_test.cpp) 分别演示如何在 Metal 上用 `MSELoss` 和 `CrossEntropyLoss` 计算梯度，再用 SGD 更新 `Sequential<float>` 的参数。CUDA 后端尚未实现。

## 快速开始

需要 CMake 3.30 或更高版本、支持 C++26 模式的编译器，以及提供 `std::expected` 的标准库。XOR 示例自带训练数据。

默认启用 Safetensors 权重读写。仓库内置 [nlohmann/json 3.12.0](lib/nlohmann/json.hpp)，无需额外安装或联网下载。ONNX 和 Metal 默认关闭，可分别启用。

在项目根目录执行以下命令。示例使用 Ninja 或 Makefiles 等单配置生成器。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DNEURALFORGE_BUILD_EXAMPLES=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/xor_training
```

[XOR 训练示例](examples/xor_training.cpp) 默认使用种子 `5489`，以学习率 `0.25` 进行 200 次全批量更新。程序会检查首步梯度和权重更新，并在训练结束后验证四个预测。参考输出节选如下。

```text
step   0  MSE 0.729250805824
step 200  MSE 1.62311815815e-12
correct 4/4
```

运行 `./build/xor_training 42` 可更换权重初始化种子。第二个参数控制批大小，例如 `./build/xor_training 5489 2` 会把四个样本分成两批，200 轮共更新 400 次。日志中的 `step` 是已完成的参数更新次数，MSE 在全部四个样本上计算。

默认按原始顺序训练。运行 `./build/xor_training 5489 2 --shuffle 42` 可在每轮开始时打乱样本顺序。`42` 是独立的打乱种子，修改它不会改变初始权重。

运行 `./build/mse_regression --split` 可以查看[训练集与测试集划分](docs/architecture/data-layout.md#训练集与测试集划分)。示例从 5 个线性回归样本中保留 1 个用于测试，每轮只打乱其余 4 个训练样本，训练完成后分别报告两组的 MSE。

运行 `./build/multiclass_training` 可以训练一个[三分类模型](examples/multiclass_training.cpp)。示例用整数标签和 [CrossEntropyLoss](docs/components/cross-entropy-loss.md) 训练，分别报告训练集与测试集的准确率，并打印测试集的[混淆矩阵](docs/components/classification-metrics.md)。

## MNIST 手写数字识别

按[文件清单](datasets/mnist/README.md)准备解压后的 IDX 数据。从项目根目录运行以下命令，训练一个 `784 → 128 → 64 → 10` 的全连接网络，再单独加载权重评估测试集。

```sh
./build/mnist_training --save build/mnist.safetensors
./build/mnist_training --load build/mnist.safetensors
```

默认使用 CPU，每批 64 个样本，训练 10 轮。在 macOS 上可配置 `-DNEURALFORGE_ENABLE_METAL=ON` 并重新构建，再给训练或加载命令加上 `--backend metal`。完整训练建议使用 Release 构建。只训练和评估时可以省略 `--save`，无需启用模型读写。参见 [MNIST 后端选择和运行命令](docs/components/mnist.md#训练和评估)。

## GPT 文本训练

[gpt_training](examples/gpt_training.cpp) 使用两层因果 GPT 和 AdamW 学习预测下一个字节。用项目自带的文本就能跑通训练和验证。

```sh
./build/gpt_training --data README.md --backend cpu --threads 4 --epochs 3
```

按[数据说明](datasets/tiny-shakespeare/README.md)准备 Tiny Shakespeare 后，省略 `--data` 即可使用该语料。启用 Metal 后可以用 `--backend metal` 训练。参见 [GPT 训练参数与指标](docs/components/gpt.md#用文本文件训练)。

加上 `--save` 可以把 GPT 的结构和权重写入一个 Safetensors 文件。之后用 `--load` 和 `--prompt` [直接续写](docs/components/gpt.md#保存模型与独立推理)，无需原始语料。也可以在训练命令中指定 `--prompt`，在最后一轮验证后立即生成。

```sh
./build/gpt_training --data README.md --threads 4 --epochs 3 --save build/gpt.safetensors
./build/gpt_training --load build/gpt.safetensors --prompt "NeuralForge" --max-new-tokens 64 --temperature 0.8 --top-k 20 --sample-seed 42
```

## 测量矩阵乘法和注意力性能

可选的 [matmul_benchmark](docs/development/testing-and-performance.md#矩阵乘法基准) 直接调用引擎，无需下载数据集。默认使用 CPU，报告每次调用的耗时、吞吐量和相对于双精度参考值的最大绝对误差。

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DNEURALFORGE_BUILD_BENCHMARKS=ON
cmake --build build-bench --target matmul_benchmark causal_softmax_benchmark attention_benchmark multi_head_attention_benchmark layer_norm_benchmark feed_forward_benchmark transformer_block_benchmark embedding_benchmark lm_head_benchmark gpt_benchmark adamw_benchmark
./build-bench/benchmarks/matmul_benchmark --shape 128x784x64 --layout all
./build-bench/benchmarks/matmul_benchmark --batch 2x4 --shape 128x64x128 --layout transpose-right --threads 4
./build-bench/benchmarks/matmul_benchmark --linear --shape 128x784x64 --threads 4 --ops-per-sample 8
./build-bench/benchmarks/matmul_benchmark --shape 512x512x512 --threads 4 --ops-per-sample 8
```

默认测单线程 CPU 的单次延迟。`--threads 4` 为 CPU 矩阵乘法分配最多 4 个线程，包含调用线程。`--ops-per-sample 8` 每组测 8 次乘法并报告每次的平均耗时。在 macOS 上配置时加上 `-DNEURALFORGE_ENABLE_METAL=ON`，再用 `--backend both` 对照 CPU 和 Metal。

`--batch 2x4` 测量 [批量矩阵乘法](docs/components/tensor.md#批量矩阵乘法)，每次调用处理 2 个样本、每个样本 4 个头。上面的右转置用例对应每头 128 个 token、维度 64 的 `Q × Kᵀ`。

对相同布局，可单独测量[因果 Softmax 的前向和反向](docs/development/testing-and-performance.md#因果-softmax-基准)。输入是每个头的 `128 × 128` 得分，缩放系数为 `1 / sqrt(64)`。

```sh
./build-bench/benchmarks/causal_softmax_benchmark --batch 2x4 --seq-len 128 --head-dim 64 --threads 4 --ops-per-sample 8
```

使用 [attention_benchmark](docs/development/testing-and-performance.md#注意力基准) 测量从 Q、K、V 到注意力输出的完整前向，以及从上游梯度到 `dQ`、`dK`、`dV` 的反向。加上 `--layout all` 可对比独立张量和打包 QKV 视图。

```sh
./build-bench/benchmarks/attention_benchmark --batch 2x4 --seq-len 128 --head-dim 64 --threads 4 --ops-per-sample 8
```

下面分别测量含两次线性投影的[多头注意力层](docs/development/testing-and-performance.md#多头注意力基准)、[LayerNorm](docs/development/testing-and-performance.md#layernorm-基准) 和 [FeedForward](docs/development/testing-and-performance.md#feedforward-基准)。三个基准都处理两条长度为 128 的序列，每个 token 有 256 个特征。

```sh
./build-bench/benchmarks/multi_head_attention_benchmark --batch 2x4 --seq-len 128 --head-dim 64 --threads 4 --ops-per-sample 8
./build-bench/benchmarks/layer_norm_benchmark --batch 2 --seq-len 128 --features 256 --threads 4 --ops-per-sample 8
./build-bench/benchmarks/feed_forward_benchmark --batch 2 --seq-len 128 --features 256 --threads 4 --ops-per-sample 8
```

[Embedding 基准](docs/development/testing-and-performance.md#embedding-基准) 测量按 ID 查表和重复 ID 的梯度累加。[TransformerBlock 基准](docs/development/testing-and-performance.md#transformerblock-基准) 测量整个因果块的前向与反向。[LMHead 基准](docs/development/testing-and-performance.md#lmhead-基准) 测量从隐藏状态到词表得分的投影及其梯度。

```sh
./build-bench/benchmarks/embedding_benchmark --batch 2 --seq-len 128 --features 256 --vocab-size 4096 --threads 4 --ops-per-sample 8
./build-bench/benchmarks/transformer_block_benchmark --batch 2x4 --seq-len 128 --head-dim 64 --threads 4 --ops-per-sample 8
./build-bench/benchmarks/lm_head_benchmark --batch 2 --seq-len 128 --features 256 --vocab-size 4096 --threads 4 --ops-per-sample 8
./build-bench/benchmarks/gpt_benchmark --batch 2x4 --seq-len 128 --head-dim 64 --layers 2 --vocab-size 4096 --threads 4 --ops-per-sample 8
./build-bench/benchmarks/adamw_benchmark --elements 1048576 --threads 4 --ops-per-sample 8
```

[GPT 基准](docs/development/testing-and-performance.md#gpt-基准) 测量从词 ID 到词表得分的完整前向和全部参数的反向。默认共享输入和输出词表，追加 `--tie-weights off` 可测独立输出投影。

[AdamW 基准](docs/development/testing-and-performance.md#adamw-基准) 报告每步耗时与等效带宽。用 `--backend both --params all --gradients bound --fusion both` 可在固定元素总数下[对比逐张量和融合更新](docs/development/testing-and-performance.md#对比-adamw-多参数更新)，Metal 还会报告派发次数、命令编码、GPU 执行与宿主等待耗时。用 `--formula all` 可[对比原公式、预计算和等量访存](docs/development/testing-and-performance.md#对比-adamw-公式和访存开销)。用 `--backend both --kernel all --threadgroup all` 可对比标量和 `float4` 内核在[五档线程组尺寸](docs/development/testing-and-performance.md#对比-adamw-的线程组尺寸)下的表现。

使用启用 Metal 的构建时，给 `layer_norm_benchmark` 加上 `--backend both --kernel all`，可以对比两种[行归约内核](docs/development/testing-and-performance.md#layernorm-基准)。用 `--backend both --params-kernel all` 对比按列和二维分块归约，分别查看完整反向和单独计算参数梯度的耗时。

`--linear` 按给定的前向形状分别测量带偏置的 Linear、Linear 加 ReLU、输入梯度和权重梯度的矩阵乘法。也可以用 `--epilogue all` 对照同一形状下普通乘法与两种带偏置的运算。

Metal 后端根据输入布局、输出尺寸和管线能力[自动选择矩阵乘法内核](docs/components/storage.md#metal-矩阵运算)。使用 `--backend metal --kernel auto` 查看实际选择，或用 `--backend metal --kernel all --ops-per-sample 8` 对比所有可测内核。`median_ms` 包含提交和等待，`gpu_ms` 来自 Metal 命令缓冲区的 GPU 时间戳，二者都按单次运算报告。

在 `--backend metal` 或 `--backend both` 后加 `--profile` 可查看[分阶段耗时](docs/development/testing-and-performance.md#metal-分阶段计时)，包括缓冲区分配、选核、命令编码、提交与等待，以及新建和复用的缓冲区数量。

用 `--schedule all` 在相同运算量下比较 [Metal 命令调度](docs/development/testing-and-performance.md#metal-命令调度对比)。以下命令每个计时样本执行 32 次批量乘法，对比同步分组、单次合并和异步提交。加上 `--max-in-flight 2` 可将异步模式限制为最多 2 条命令在途，其他模式保持不变。

```sh
./build-bench/benchmarks/matmul_benchmark --backend both --threads 8 --schedule all --profile --batch 2x4 --shape 128x64x128 --layout transpose-right --warmup 20 --iterations 31
```

分组测试默认复用已完成的 Metal 输出缓冲区。加上 `--buffer-reuse both` 可在相同调度下[对比关闭和开启复用](docs/development/testing-and-performance.md#metal-缓冲区复用)，通过 `new_buffers` 和 `reused_buffers` 核对正式样本的分配次数。

## 保存权重或导出模型

Safetensors 文件包含权重和偏置。保存和加载都使用 `.safetensors` 扩展名。加载时示例先创建相同的 XOR 网络，再恢复参数。

```sh
./build/xor_training 5489 2 --shuffle 42 --save build/xor.safetensors
./build/xor_training --load build/xor.safetensors
```

使用 ONNX 可以在新进程中直接恢复网络结构和参数。安装 Protobuf C++ 库和匹配的 `protoc` 后启用该功能。

```sh
cmake -S . -B build -DNEURALFORGE_ENABLE_ONNX=ON
cmake --build build --target xor_training
./build/xor_training 5489 2 --shuffle 42 --save build/xor.onnx
./build/xor_training --load build/xor.onnx
```

两种格式都支持 `f16`、`float` 和 `double`。ONNX 可导入由 `Gemm`、`Relu` 和 `Softmax` 组成的单输入、单输出顺序网络。详见[模型交换与权重文件](docs/components/serialization.md)。

## 在 CMake 项目中使用

通过 `add_subdirectory` 引入本项目后，CPU 程序链接 `neuralforge::neuralforge` 即可。使用 `GpuEngine` 的目标链接 `neuralforge::gpu`，它已包含计算核心。

需要读写权重的目标链接 `neuralforge::safetensors`，并包含 `<neuralforge/io/safetensors.h>`。仅使用计算核心的目标不依赖 JSON。可用 `-DNEURALFORGE_ENABLE_SAFETENSORS=OFF` 关闭权重适配器。

默认关闭 Metal，以上三个目标都只提供头文件。在 macOS 上配置 `-DNEURALFORGE_ENABLE_METAL=ON` 后，`neuralforge::gpu` 会自动链接 Metal 适配器和系统框架。[构建与测试说明](docs/development/testing-and-performance.md#metal-资源测试) 包含真机测试命令。

## 如何组装模型

XOR 网络有两个输入特征、四个隐藏单元和一个输出。下面的函数创建同样的网络，调用方通过 `EngineResult` 检查创建是否成功。

```cpp
#include <random>

#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/relu.h>

neuralforge::EngineResult<neuralforge::Sequential<double>>
make_xor(const neuralforge::CpuEngine& cpu) {
    using namespace neuralforge;
    std::mt19937_64 rng{5489};
    return Sequential<double>::create(
        cpu, rng, LinearSpec{2, 4}, ReLU<double>{}, LinearSpec{4, 1});
}
```

每列表示一个样本，四个样本一起输入时，张量形状依次为 `[2, 4] → [4, 4] → [4, 4] → [1, 4]`。模型自动初始化权重和偏置。训练时用 `forward_train` 保存本批次的中间结果，推理时直接调用 `forward`。

## 继续阅读

| 想了解的内容 | 入口 |
| --- | --- |
| 训练循环与第一次权重更新的手算过程 | [Sequential 与 XOR](docs/components/sequential.md) |
| 将多分类得分转换为每个样本的类别概率 | [Softmax 前向与反向](docs/components/softmax.md) |
| 将多头注意力得分转换为只依赖当前位置及过去位置的概率 | [因果 Softmax](docs/components/softmax.md#因果-softmax) |
| 从已分头的 Q、K、V 计算注意力输出及三个输入的梯度 | [因果缩放点积注意力](docs/components/attention.md) |
| 将词 ID 或位置 ID 转成可训练的 `[B,T,C]` 向量 | [Embedding](docs/components/embedding.md) |
| 从 `[B,T,C]` 序列计算多头自注意力并训练投影参数 | [MultiHeadAttention](docs/components/multi-head-attention.md) |
| 沿特征轴归一化每个 token，训练缩放和平移参数 | [LayerNorm](docs/components/layer-norm.md) |
| 对每个 token 做两次线性投影和 GELU 激活 | [FeedForward](docs/components/feed-forward.md) |
| 组合 Pre-LN 因果 Transformer 块，训练全部 12 组参数 | [TransformerBlock](docs/components/transformer-block.md) |
| 计算每个位置的词表得分，复用词嵌入权重训练 | [LMHead](docs/components/lm-head.md) |
| 组装多层因果语言模型，计算下一词损失并更新参数 | [GPT](docs/components/gpt.md)、[AdamW](docs/components/adamw.md) |
| 将文本编码为字节 ID，切分训练集与验证集，生成下一词预测批次 | [ByteTokenizer 与 LanguageModelDataset](docs/components/language-model-dataset.md) |
| 用类别编号、独热标签或软标签训练分类器 | [交叉熵与三分类训练](docs/components/cross-entropy-loss.md) |
| 读取预测类别、按样本累计准确率、查看误分类 | [分类评估](docs/components/classification-metrics.md) |
| 按列划分数据集和遍历小批次 | [TensorDataset 与批次遍历](docs/architecture/data-layout.md#数据集与批次遍历) |
| 放置本地训练与测试数据 | [数据集目录](datasets/README.md) |
| 张量形状、广播和梯度 | [数据布局](docs/architecture/data-layout.md) |
| He、Xavier 初始化与随机数复现 | [参数初始化](docs/components/initializer.md) |
| 计算引擎、网络层与模型的职责 | [架构分层](docs/architecture/overview.md) |
| 更多组件、开发规范和测试方法 | [开发文档索引](docs/README.md) |
