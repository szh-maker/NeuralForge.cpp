# 架构分层

框架采用 L0 至 L5 六层组织。上层通过下层公开接口工作，底层不依赖模型或训练入口；同层模块也要保持单向依赖。计算从一开始采用引擎驱动，CPU 和 GPU 是同一层的后端实现，共享 Tensor 和 Storage 契约；具体后端与内核按阶段实现。

## 各层职责

公共库已实现 L0 数值类型与累加 traits，L1 的 Matrix、Shape、TensorLayout、逐元素表达式、矩阵乘法、广播与求和算子，以及 L2 的 Storage、Tensor、CpuEngine、GpuEngine、Linear、ReLU、[Softmax](../components/softmax.md)、[缩放点积注意力](../components/attention.md)、[多头自注意力](../components/multi-head-attention.md)、[LayerNorm](../components/layer-norm.md)、[GELU 与 FeedForward](../components/feed-forward.md)、MSELoss、[CrossEntropyLoss](../components/cross-entropy-loss.md)、Parameter、SGD 和 [AdamW](../components/adamw.md)。L3 的 [TransformerBlock](../components/transformer-block.md) 组合两个归一化层、因果多头注意力和前馈层，负责残差连接和训练记录。[Sequential](../components/sequential.md) 按指定顺序执行各层前向，逆序执行反向。引擎提供可选的融合原语时，相邻层可合并执行。

| 层级 | 组成 | 职责与边界 |
| --- | --- | --- |
| L0 基础支持 | 数值 traits、错误类型、断言、[CPU 任务调度](../../include/neuralforge/backend/cpu/cpu_executor.h) | 提供通用支持，不依赖 Matrix、Tensor 或 Layer |
| L1 数据与代数 | Matrix、Shape、TensorLayout、设备资源、矩阵算法、CPU/GPU 内核 | 存储与通用数学计算，不包含神经网络前后向公式 |
| L2 计算与算法 | Storage、Tensor、引擎接口与实现、Parameter、Layer、Loss、Optimizer | 引擎执行原语，算法组件组合原语表达公式 |
| L3 模型组织 | Sequential、LinearSpec、TransformerBlock、GPTConfig、GPT | 组合网络层、管理训练缓存、收集参数和梯度 |
| L4 领域构建 | 模型工厂、数据集适配、批次准备与自回归生成 | 组装具体任务所需的模型和数据，管理生成上下文与采样 |
| L5 用户入口 | 示例、训练和推理程序 | 选择配置，驱动训练循环，输出日志与评估结果 |

层级是职责划分，不要求与目录一一对应。可以跨越中间层使用必要的公开接口，但不能穿透私有存储或形成循环依赖。

## 计算路径

前向计算的目标路径为：用户入口调用 Model，Model 调用 Layer，Layer 使用引擎原语，引擎实现调用具体计算内核。

- Matrix 管理 CPU 数据。L1 算法通过其公开访问接口计算；优化内核隐藏在后端内部。
- Tensor 提供形状、类型和设备信息。CPU 和 GPU 引擎负责各自的存储访问和跨上下文复制。
- `EngineBase` 校验上下文与布局并组织输出分配。`CpuEngine` 负责 CPU 内存访问和重叠区间处理。[内部计算函数](../../include/neuralforge/engine/detail) 通过只读访问器或 `std::span` 完成分类统计、归一化指数、层归一化、交叉熵和原地累加，不依赖存储句柄。
- Layer、Loss、Optimizer 不读取 Tensor 的 CPU 数组，不自行启动线程或调用 GPU API。
- `CpuEngine` 的副本共享同一组工作线程。矩阵乘法划分输出列，`CpuExecutor` 通过协程派发任务并等待所有工作线程完成。调度器只接收块编号和计算函数。Tensor 仅持有存储上下文，不持有执行器。
- `core/` 的设备和上下文契约不依赖具体后端。`Storage` 可以持有 CPU 或 GPU 资源，`CpuEngine` 只访问归属当前 CPU 上下文的资源。算法组件通过引擎操作 Tensor。
- 同一个层的数学公式应复用于不同后端。ReLU、交叉熵、AdamW 等语义属于算法组件。

## 泛型与对象组织

元素类型、数值 traits 和通用算法优先使用模板、concepts 与 `if constexpr`。形状保持运行期确定，不为每一种 batch 大小产生新的类型。

`Sequential<T>` 接受 `LinearSpec`、已有的 `Linear<T>`、`ReLU<T>` 和 `Softmax<T>`。创建时统一检查层间特征数和已有参数的引擎上下文。

[`ScaledDotProductAttention<T>`](../components/attention.md) 是独立的三输入组件。它在算法层组合批量矩阵乘法、轴置换和因果 Softmax，训练记录随每次前向返回。CPU 和 Metal 共用前向与反向公式，设备调度留在引擎中。

[`Embedding<T>`](../components/embedding.md) 用同一个层类型描述可训练的词表和位置表。层管理权重和训练时的 ID 快照，引擎负责查表、检查 ID 范围和累加重复行的梯度。

[`LMHead<T>`](../components/lm-head.md) 通过矩阵乘法和视图执行词表投影。与词嵌入共享权重时，由嵌入层注册参数，训练代码将两路梯度累加后更新一次。

[`GPT<T>`](../components/gpt.md) 根据 `GPTConfig` 建立独立的因果块，负责生成位置 ID、组合前后向、合并共享词表梯度。CPU 和 Metal 通过同一组引擎原语运行。标签移位、交叉熵和优化器更新由训练入口负责。

[`MultiHeadAttention<T>`](../components/multi-head-attention.md) 组合两个 `Linear<T>` 和 `ScaledDotProductAttention<T>`，接收三维序列张量。分头使用共享视图，合头和反向打包由引擎负责。参数与梯度按两个投影的前向顺序排列。

[`FeedForward<T>`](../components/feed-forward.md) 组合两个 Linear 和 GELU。它与多头注意力共用序列视图和投影参数校验，保持输入输出布局一致。GELU 由引擎负责逐元素计算。

[`LayerNorm<T>`](../components/layer-norm.md) 维护缩放和平移参数，训练记录持有独立缓存。引擎负责沿最后一维归一化和计算梯度，层与注意力通过连续的 `[B,T,C]` 张量连接。

[Storage 与引擎草案](../components/storage.md) 规定 Tensor 复制布局并共享 allocation。共享同一存储的视图可观察写入，需要独立副本时调用引擎的 `clone`。设备资源持有释放所需的后端上下文。[公共 CPU 引擎](../components/tensor.md) 已实现这一契约。Matrix 保持深拷贝语义。

## 引擎契约与公共实现

[`Engine<E, T>`](../../include/neuralforge/engine/engine.h) 是供泛型调用方使用的 concept。它按元素类型检查 `valid()`、`device()`、`zeros<T>()`、`from_host<T>()`、`read()` 和 `write()` 的签名。满足这个契约的类型可以独立实现。

各算法在公开模板签名中约束实际使用的原语。前向和反向分别检查，`Sequential` 按运行时层序列的全部候选类型组合约束。顺序分批依赖矩阵校验和切片，随机分批与数据集划分依赖矩阵校验和按索引收集输入、标签。调用方可用 `requires` 探测指定引擎和元素类型支持的操作，示例见[编译期测试](../../tests/engine_test.cpp)。

[`detail::EngineBase<Derived, Context>`](../../include/neuralforge/engine/engine_base.h) 以 CRTP 复用流程。它持有上下文并处理资源归属、布局校验、张量构造和视图变换。复制引擎共享上下文，移动转移上下文。各引擎的私有 `*_impl` 成员完成实际内存访问和计算。派生类必须提供相应的实现，基类才会开放 `matmul`、`clone` 和 `add_inplace` 等接口。

例如 `matmul` 在基类检查两个矩阵的归属、秩和内维度。内维度为零时直接返回零张量。`matmul`、`add_column_bias` 和 `sum_columns` 共用 `compute_matrix`，在分配前检查后端的输出索引上限，对非空输出调用对应的计算实现。[CPU 浮点矩阵乘法](../../include/neuralforge/engine/detail/matmul.h) 直接读取张量视图，分块复用右侧数据，非 `bool` 整数逐项检查乘积和中间和。创建视图仅变换布局并校验容量。

GPU 将缓冲区和布局交给 `GpuContext`。Metal 后端用纯 C++ 的 [MatmulPlan](../../src/backend/metal/matmul_plan.h) 选择矩阵乘法内核并计算线程组尺寸。[Metal 上下文](../../src/backend/metal/metal_context.mm) 提供管线限制，绑定资源并编码命令。[矩阵乘法内核](../../src/backend/metal/matmul.metal) 直接读取张量视图。这些细节都留在 Metal 后端内部。

[CommandSchedule](../../src/backend/metal/command_schedule.h) 描述提交间隔、同步方式和在途上限。Metal 上下文负责提交、等待、检查状态和回收资源。普通批处理默认合并命令，延迟训练按统计记录切分，矩阵乘法基准按乘法次数切分。三者共用同一套命令管理逻辑。

ReLU、Softmax、MSELoss 和 CrossEntropyLoss 共用[引擎算子接口](../components/storage.md#metal-激活函数与损失)。基类检查矩阵归属、形状和空归约，统一分配矩阵输出。后端负责计算和工作区管理。交叉熵的标签形状由基类检查，标签值由 CPU 或 Metal 内核校验。

`generate` 由基类分配连续张量，后端按行主序写入生成器产生的值。`add_inplace` 与 `add_scaled_inplace` 共用原地写入校验。各引擎判断两个张量是否共享分配，基类的 `with_contiguous_source` 在源不连续或区间错位重叠时保留源快照，直至本次计算结束。

## 目录映射

公共头文件根目录为 `include/neuralforge/`。下表列出已有目录和规划中的扩展位置。

| 目录 | 内容 |
| --- | --- |
| `core/` | L0 的类型和错误支持，以及 L1 Matrix、Shape、TensorLayout、DeviceInfo、DeviceContext 和 Allocation 契约 |
| `ops/` | L1 通用矩阵算法 |
| `backend/cpu/` | L1 的 CpuContext 和 CpuAllocation，管理 CPU 资源及其归属 |
| `backend/gpu/` | L1 的 GpuContext 和 GpuAllocation。头文件提供设备选择、上下文工厂和资源接口，无需平台 SDK |
| 根目录的 `src/backend/metal/` | 可选 Metal 适配器。Objective-C++ 管理设备资源并调度 `.metal` 内核 |
| `engine/` | L2 Storage、Tensor、引擎契约与适配实现 |
| `nn/`、`optim/` | L2 参数、网络层、损失和优化器 |
| `metrics/` | L2 [分类评估](../components/classification-metrics.md)，由引擎提取类别和计数，Accuracy 累计各批样本数与正确数 |
| `model/` | L3 模型组织，Sequential 支持按规格初始化和从运行时层序列构建 |
| `inference/` | L4 [自回归生成](../components/gpt.md#自回归生成)，使用模型的末位得分选择下一个 token，与文本编码解耦 |
| `training/` | L4 [GPT 训练状态](../../include/neuralforge/training/gpt_state.h)，组合模型、AdamW 和每轮训练进度，文件读写由 `io/` 负责 |
| `io/` | [模型交换与权重文件](../components/serialization.md) 使用公开的模型和引擎接口。[MNIST IDX 读取](../../include/neuralforge/io/mnist_idx.h) 和[文本读取](../../include/neuralforge/io/text.h) 负责文件访问，数据集适配器负责准备样本。计算核心不依赖文件格式 |
| `domain/`、`data/` | L4 模型工厂与数据准备，含 [TensorDataset 与批次遍历](data-layout.md#数据集与批次遍历)、[MNIST 加载](../components/mnist.md) 和[字节编码与下一词数据集](../components/language-model-dataset.md) |
| 根目录的 `examples/`、后续 `apps/` | L5 使用示例及训练推理入口 |
| 根目录的 [`benchmarks/`](../../benchmarks/) | L5 独立性能测试程序，通过公开引擎接口测量，核心库不依赖计时代码 |

统一入口规划为 `neuralforge/neuralforge.h`。叶子头文件不得反向包含统一入口。

## 第三方依赖

按功能划分 CMake 目标。每个适配器声明自己使用的依赖，单独链接计算核心 `neuralforge::neuralforge` 的程序不需要 JSON、Protobuf 或 GPU SDK。

- 小型纯头文件库随仓库放在根目录的 `lib/` 下，保留上游版本和许可证。只有 `neuralforge::safetensors` 通过 `SYSTEM INTERFACE` 传递这个包含目录，供权重读写使用 [nlohmann/json 3.12.0](../../lib/nlohmann/json.hpp)（[MIT 许可证](../../lib/nlohmann/LICENSE.MIT)）。
- 需要单独安装的大型库由对应适配器通过 `find_package` 查找。例如启用 ONNX 时才查找 Protobuf。
- 平台后端使用系统提供的 SDK。启用 Metal 时才在 macOS 上编译 Objective-C++ 适配器并链接系统框架。

## 训练流程与实现顺序

训练循环依次准备批次、执行前向、计算损失及其梯度、执行反向、更新参数。每批更新一次时，SGD 和 AdamW 均可直接使用本批梯度。跨批累积时，在窗口开始前清零 `Parameter` 的梯度，每批反向后累加，窗口结束时更新。损失平均规则见[数据布局](data-layout.md)。

AdamW 优化器维护整组步数，计算偏差修正，并指定哪些参数参与衰减。引擎在 `prepare_adamw` 中校验绑定并创建持有两份矩的 `AdamWPlan`，每步由 `adamw_multi_inplace` 统一校验梯度并原地更新。默认逐张量执行。显式启用[多参数融合](../components/adamw.md#多参数融合)后，CPU 缓存跨张量的分块起点并按整组规模调度工作线程，Metal 缓存设备地址和线程组分块表，合并为一次派发。

各层手写 `backward`。`Sequential` 按前向顺序收集每个 Linear 的权重和偏置，`g.dparams[i]` 与 `params[i]` 对应。一次前向的缓存只供原模型或共享副本使用。所有依赖同一组参数的反向都完成后，优化器才能更新参数。

[MNIST 示例](../components/mnist.md) 支持 CPU 和 Metal 训练、评估及模型读写。`GpuEngine` 复用 `EngineBase` 的校验和视图操作，支持同步传输、[按索引采样](../components/tensor.md#按索引复制列)和 [Metal 单精度矩阵运算](../components/storage.md#metal-矩阵运算)。`Sequential<float>` 可配合 MSELoss 或 CrossEntropyLoss 和 SGD 训练。最后一层 Linear 的原始得分可直接用于计算交叉熵、[准确率和混淆矩阵](../components/classification-metrics.md)。[GPT 示例](../components/gpt.md#下一词训练) 用两层因果解码器、交叉熵和 AdamW 训练下一词预测。
