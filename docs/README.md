# NeuralForge.cpp 开发文档

初次使用请先阅读[项目首页](../README.md)，按快速开始中的命令构建项目并运行 XOR 训练。这里记录组件的接口约定、设计依据和验证方法。

## 阅读索引

| 文档 | 解决的问题 |
| --- | --- |
| [架构分层](architecture/overview.md) | 各层负责什么，依赖如何组织，按什么顺序实现 |
| [数据布局](architecture/data-layout.md) | 行列、batch、广播、归约和梯度形状如何约定 |
| [代码规范](development/coding-standards.md) | 泛型、header-only、命名、所有权与接口规则 |
| [错误处理](development/error-handling.md) | expected、optional、断言的边界，以及构造失败的待决事项 |
| [测试与优化](development/testing-and-performance.md) | 如何验证正确性，何时开始性能优化 |
| [矩阵乘法基准](development/testing-and-performance.md#矩阵乘法基准) | 用相同输入比较 CPU 和 Metal 的延迟、吞吐量和数值误差 |
| [因果 Softmax](components/softmax.md#因果-softmax) | 注意力得分的缩放、因果掩码、按键归一化和[前反向基准](development/testing-and-performance.md#因果-softmax-基准) |
| [因果缩放点积注意力](components/attention.md) | Q、K、V 的布局、训练记录、三个输入的梯度和[注意力基准](development/testing-and-performance.md#注意力基准) |
| [因果多头自注意力](components/multi-head-attention.md) | QKV 投影、分头与合头、参数顺序和[完整层基准](development/testing-and-performance.md#多头注意力基准) |
| [Embedding](components/embedding.md) | 词表和位置表、重复 ID 的梯度累加及[查表基准](development/testing-and-performance.md#embedding-基准) |
| [TransformerBlock](components/transformer-block.md) | Pre-LN 残差路径、训练记录、参数顺序和[整块基准](development/testing-and-performance.md#transformerblock-基准) |
| [LMHead](components/lm-head.md) | 无偏置词表投影、交叉熵视图、共享词嵌入权重和[投影基准](development/testing-and-performance.md#lmhead-基准) |
| [AdamW](components/adamw.md) | 整组参数更新、跨批梯度累积、权重衰减和[优化器基准](development/testing-and-performance.md#adamw-基准) |
| [GPT](components/gpt.md) | 多层因果解码器、[文本训练和验证](components/gpt.md#用文本文件训练)、[断点续训](components/gpt.md#断点续训)、[保存模型与独立推理](components/gpt.md#保存模型与独立推理)、[自回归生成](components/gpt.md#自回归生成)与[整模型基准](development/testing-and-performance.md#gpt-基准) |
| [字节编码与下一词数据集](components/language-model-dataset.md) | 字节往返、滑动窗口、按时间切分和批次遍历 |
| [GELU 与 FeedForward](components/feed-forward.md) | 逐元素激活、逐 token 投影、参数梯度和[性能基准](development/testing-and-performance.md#feedforward-基准) |
| [LayerNorm](components/layer-norm.md) | 末轴归一化、训练缓存、仿射参数和[性能基准](development/testing-and-performance.md#layernorm-基准) |
| [Matrix 设计](components/matrix.md) | 当前容器契约、已有能力和下一步接口 |
| [矩阵算子](components/matrix-ops.md) | 表达式、矩阵乘法、偏置广播与归约的形状和数值契约 |
| [Storage 与引擎设计草案](components/storage.md) | CPU/GPU 统一存储、引擎访问边界、共享视图和跨设备复制例子 |
| [Tensor 与 CPU 引擎原型](components/tensor.md) | 可执行的布局与存储组合、共享视图、克隆、上下文复制及错误边界 |
| [参数初始化](components/initializer.md) | 按层宽创建模型、选择初始化分布、复现随机序列和分配梯度 |
| [Sequential 与 XOR 训练](components/sequential.md) | 组合网络层、管理训练缓存、按参数顺序收集梯度和手算首步更新 |
| [交叉熵与三分类训练](components/cross-entropy-loss.md) | 选择标签类型、计算多分类损失与梯度、用 Softmax 输出概率 |
| [分类评估](components/classification-metrics.md) | 从得分取出预测类别、合并多个批次的准确率、解读混淆矩阵 |
| [MNIST 数据加载和训练](components/mnist.md) | 从 IDX 文件加载手写数字，训练分类器并重新加载模型评估 |
| [模型交换与权重文件](components/serialization.md) | 读写 Safetensors 权重、导入导出 ONNX 模型 |

## 当前实现范围

目前已实现：

- `Matrix<T>` 的构造、复制、移动、形状查询、元素与行访问、span、fill、swap、reshape 和检查访问。
- 逐元素加减乘表达式、延迟求值和已有输出赋值。
- 即时加减、转置、矩阵乘法、列向量偏置广播，以及保留维度的两个轴求和。
- F16 存储和转换；矩阵乘法与求和使用 float 累加，double 保持 double 精度。
- Shape 和 TensorLayout，包括步长、地址范围校验、轴置换、切片、广播与 reshape_view。
- [设备和上下文](components/storage.md#设备身份与资源生命周期) 包括 DeviceInfo、DeviceContext 约束、CRTP Allocation、CPU 资源管理和可选的 [Metal 资源管理](components/storage.md#metal-资源管理)。CUDA 目前只提供后端标识。
- [引擎契约与公共实现](architecture/overview.md#引擎契约与公共实现) 通过 `Engine<E, T>` 检查基础读写，`CpuEngine` 复用 `EngineBase` 的上下文管理、张量绑定和视图操作。
- [初始化器](../include/neuralforge/nn/initializer.h) 支持常量、均匀分布、正态分布和 He、Xavier 系列策略。
- [Linear 全连接层](../include/neuralforge/nn/linear.h) 可按输入和输出宽度初始化，通过 CpuEngine 执行前向与反向计算，返回输入、权重和偏置的梯度。
- [ReLU](../include/neuralforge/nn/relu.h) 执行逐元素激活。[Softmax](components/softmax.md) 逐列计算类别概率和输入梯度。
- [Embedding](components/embedding.md) 按整数 ID 查询权重行，词向量和位置向量使用各自的权重表。
- [LMHead](components/lm-head.md) 将隐藏状态投影到词表，可以独立训练或与词嵌入共享权重。
- [MultiHeadAttention](components/multi-head-attention.md) 在 CPU 和 Metal 上执行序列的因果自注意力，支持训练和推理。
- [FeedForward](components/feed-forward.md) 对每个 token 独立执行两次线性投影和 GELU 激活。
- [LayerNorm](components/layer-norm.md) 在 CPU 和 Metal 上沿最后一维归一化，支持缩放和平移参数的训练。
- [MSELoss](../include/neuralforge/nn/mse_loss.h) 按全部输出元素计算均方误差。[CrossEntropyLoss](../include/neuralforge/nn/cross_entropy_loss.h) 接收原始分类得分和类别索引或概率标签，按样本数取平均。
- CPU 和 Metal 都支持按列预测类别、统计正确数和生成[混淆矩阵](components/classification-metrics.md#读取混淆矩阵)。[Accuracy](../include/neuralforge/metrics/accuracy.h) 可计算单批和跨批准确率。
- [Parameter](../include/neuralforge/nn/parameter.h) 保存参数值和同形梯度，支持多次反向传播后原地累加与清零。
- [AdamW 优化器](components/adamw.md) 按整组参数维护步数，按参数保存两份矩，支持直接梯度和累积梯度。
- [SGD 优化器](../include/neuralforge/optim/sgd.h) 按学习率和累积梯度原地更新单个参数，保留梯度供调用方显式清零。
- [TransformerBlock](components/transformer-block.md) 在两个 Pre-LN 残差分支中组合因果注意力和前馈网络。
- [GPT](components/gpt.md) 将词嵌入和可学习位置嵌入相加，依次经过多个因果块、最后的归一化和词表投影。
- [Sequential](../include/neuralforge/model/sequential.h) 按指定顺序组合 Linear、ReLU 和 Softmax，支持按尺寸初始化或复用已有层。
- Safetensors 可以按名称恢复 [Sequential 权重](../include/neuralforge/io/safetensors.h)，也可以从一个文件[重建 GPT](../include/neuralforge/io/gpt_safetensors.h)。[ONNX](../include/neuralforge/io/onnx.h) 可以从支持的推理图重建 Sequential。
- [TensorDataset](../include/neuralforge/data/tensor_dataset.h) 按列配对输入和标签，支持连续子集视图、按索引复制样本、顺序分批和[随机分批](../include/neuralforge/data/shuffle.h)。[XOR 示例](../examples/xor_training.cpp) 使用同一训练循环执行全批量和小批量训练。
- [train_test_split](../include/neuralforge/data/split.h) 按指定测试样本数随机划分数据集。[线性回归示例](../examples/mse_regression.cpp) 在训练结束后单独评估测试集。

上述功能均有测试，仿射前后向公式已有多样本有限差分验证。[Storage 公共头文件](../include/neuralforge/engine/storage.h) 和 [Tensor 公共头文件](../include/neuralforge/engine/tensor.h) 均参与独立编译检查。CPU 存储例子和 [Tensor 绑定例子](../examples/tensor_binding_example.cpp) 随常规测试运行。[CPU 引擎原型](../examples/tensor_engine_design.h) 展示同步宿主读写、共享视图、独立克隆和 CPU 上下文间复制。

Storage 可持有 CPU 和 Metal 分配的资源。[GpuEngine](components/storage.md#gpu-张量传输) 支持张量读写、视图、跨引擎复制和 [Metal 单精度矩阵运算](components/storage.md#metal-矩阵运算)。`Sequential<float>` 可在 Metal 上使用[均方误差](../tests/metal_activation_test.cpp)或[交叉熵](../tests/metal_cross_entropy_test.cpp)计算梯度，再通过 SGD 更新参数。

## 运行设计例子

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DNEURALFORGE_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build --output-on-failure
./build/storage_crtp_example
./build/tensor_binding_example
./build/tensor_engine_example
./build/mse_regression
./build/mse_regression --split
./build/xor_training
```

顶层构建默认开启 `BUILD_TESTING`，关闭 `NEURALFORGE_BUILD_EXAMPLES`。任一选项开启都会构建 Storage、Tensor 绑定、MSE 回归、XOR、三分类、MNIST 和 GPT 示例。MNIST 训练需要[准备本地数据](../datasets/mnist/README.md)，GPT 支持[自选文本或 Tiny Shakespeare](../datasets/tiny-shakespeare/README.md)。常规测试使用生成的 IDX 文件和短文本。开启示例选项还会构建 `tensor_engine_example` 并编译 CPU/GPU 接口草图。输出与接口边界见 [Tensor 设计](components/tensor.md)。

文档中的“当前”描述已有代码；“规划”描述后续开发约定；“待决”表示尚未确定。规划接口名称用于讨论，不能视为已经可调用的 API。

当前构建采用 C++26；库头文件使用 `.h` 扩展名，不使用 C++ Modules。

## 参考来源

项目分层与计算引擎设计参考了 [neuralnet-cpp-dev/neuralnet.cpp](https://github.com/neuralnet-cpp-dev/neuralnet.cpp)。下表记录参考版本 `384c58b` 中的文件路径。构建 NeuralForge.cpp 无需下载该仓库。

| 参考内容 | 上游仓库中的路径 |
| --- | --- |
| 架构分层 | `docs/introduction/01-architecture.md` |
| 开发规范 | `docs/development/10-development-standards.md` |
| 计算引擎指南 | `docs/development/01-compute-engine-development.md` |
| 分层规则 | `AGENTS.md` |
| Matrix 实现 | `include/neuralnet.cpp/algebra_matrix.hpp` |

参考版本的 Matrix 使用精度模板和 `unique_ptr` 数组。NeuralForge.cpp 使用 `Matrix<T>`，将数据容器与计算算法分开，具体接口见 [Matrix 设计](components/matrix.md)。
