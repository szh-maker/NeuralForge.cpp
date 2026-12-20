# 架构分层

框架采用 L0 至 L5 六层组织。上层通过下层公开接口工作，底层不依赖模型或训练入口；同层模块也要保持单向依赖。计算从一开始采用引擎驱动，CPU 和 GPU 是同一层的后端实现，共享 Tensor 和 Storage 契约；具体后端与内核按阶段实现。

## 各层职责

公共库已实现 L0 数值类型与累加 traits，L1 的 Matrix、Shape、TensorLayout、逐元素表达式、矩阵乘法、广播与求和算子，以及 L2 的 Storage、Tensor、CpuEngine、Linear、ReLU、[Softmax](../components/softmax.md)、MSELoss、[CrossEntropyLoss](../components/cross-entropy-loss.md)、Parameter 和 SGD。L3 的 [Sequential](../components/sequential.md) 按指定顺序执行各层前向，逆序执行反向。训练入口负责用 Parameter 累加梯度，再用 SGD 更新参数。

| 层级 | 组成 | 职责与边界 |
| --- | --- | --- |
| L0 基础支持 | 数值 traits、错误类型、断言、后续线程调度 | 提供通用支持，不依赖 Matrix、Tensor 或 Layer |
| L1 数据与代数 | Matrix、Shape、TensorLayout、设备资源、矩阵算法、CPU/GPU 内核 | 存储与通用数学计算，不包含神经网络前后向公式 |
| L2 计算与算法 | Storage、Tensor、引擎接口与实现、Parameter、Layer、Loss、Optimizer | 引擎执行原语，算法组件组合原语表达公式 |
| L3 模型组织 | Sequential、LinearSpec | 组合网络层、管理训练缓存、收集参数和梯度 |
| L4 领域构建 | 模型工厂、数据集适配与批次准备 | 组装具体任务所需的模型和数据 |
| L5 用户入口 | 示例、训练和推理程序 | 选择配置，驱动训练循环，输出日志与评估结果 |

层级是职责划分，不要求与目录一一对应。可以跨越中间层使用必要的公开接口，但不能穿透私有存储或形成循环依赖。

## 计算路径

前向计算的目标路径为：用户入口调用 Model，Model 调用 Layer，Layer 使用引擎原语，引擎实现调用具体计算内核。

- Matrix 管理 CPU 数据。L1 算法通过其公开访问接口计算；优化内核隐藏在后端内部。
- Tensor 提供形状、类型和设备信息。公共 CPU 引擎负责存储访问和跨上下文复制。
- `CpuEngine` 校验上下文与布局，处理视图重叠并分配输出。[内部计算函数](../../include/neuralforge/engine/detail) 通过只读访问器或 `std::span` 完成分类统计、归一化指数、交叉熵和原地累加，不依赖存储句柄。
- Layer、Loss、Optimizer 不读取 Tensor 的 CPU 数组，不自行启动线程或调用 GPU API。
- 引擎接口不包含具体后端头文件。入口负责选择并构造后端，算法组件依赖接口契约。
- 同一个层的数学公式应复用于不同后端。ReLU、交叉熵、Adam 等语义属于算法组件。

## 泛型与对象组织

元素类型、数值 traits 和通用算法优先使用模板、concepts 与 `if constexpr`。形状保持运行期确定，不为每一种 batch 大小产生新的类型。

引擎优先探索模板参数与 concept 约束，需要运行期设备选择时，再在统一入口考虑类型擦除或虚接口。`Sequential<T>` 接受 `LinearSpec`、已有的 `Linear<T>`、`ReLU<T>` 和 `Softmax<T>`。创建时统一检查层间特征数和已有参数的引擎上下文。

[Storage 与引擎草案](../components/storage.md) 规定 Tensor 复制布局并共享 allocation。共享同一存储的视图可观察写入，需要独立副本时调用引擎的 `clone`。设备资源持有释放所需的后端上下文。[公共 CPU 引擎](../components/tensor.md) 已实现这一契约，GPU 后端待接入。Matrix 保持深拷贝语义。

## 目录映射

公共头文件根目录为 `include/neuralforge/`。下表列出已有目录和规划中的扩展位置。

| 目录 | 内容 |
| --- | --- |
| `core/` | L0 的类型和错误支持，以及 L1 Matrix、Shape、TensorLayout 和规划中的设备资源契约；各头文件依赖仍须单向 |
| `ops/` | L1 通用矩阵算法 |
| `backend/cpu/`、对应 GPU 后端目录 | L1 设备资源实现和计算内核 |
| `engine/` | L2 Storage、Tensor、引擎契约与适配实现 |
| `nn/`、`optim/` | L2 参数、网络层、损失和优化器 |
| `metrics/` | L2 [分类评估](../components/classification-metrics.md)，由引擎提取类别和计数，Accuracy 累计各批样本数与正确数 |
| `model/` | L3 模型组织，Sequential 支持按规格初始化和从运行时层序列构建 |
| `io/` | [模型交换与权重文件](../components/serialization.md)，使用公开的模型和引擎接口。计算核心不依赖文件格式 |
| `domain/`、`data/` | L4 模型工厂与数据准备，`data/` 已实现 [TensorDataset 与批次遍历](data-layout.md#数据集与批次遍历) 和 [MNIST 加载](../components/mnist.md) |
| 根目录的 `examples/`、后续 `apps/` | L5 使用示例及训练推理入口 |

统一入口规划为 `neuralforge/neuralforge.h`。叶子头文件不得反向包含统一入口。

## 训练流程与实现顺序

训练循环依次准备 batch、清零参数梯度、执行前向、计算损失及其梯度、执行反向、更新参数。参数值和梯度由 Parameter 组织；优化器只依赖参数接口，不依赖具体网络层。

各层手写 `backward`。`Sequential` 按前向顺序收集每个 Linear 的权重和偏置，`g.dparams[i]` 与 `params[i]` 对应。一次前向的缓存只供原模型或共享副本使用。所有依赖同一组参数的反向都完成后，优化器才能更新参数。梯度累积窗口内只清零一次，损失平均规则见[数据布局](data-layout.md)。

开发顺序：Matrix 与通用算子 → CPU/GPU 统一 Storage、Tensor 与引擎契约及后端实现 → Linear、激活、损失、SGD → 小网络训练 → 数据集与模型保存 → 根据测量优化。当前尚无 GPU 后端；统一设计不表示设备实现已经可用。通用自动微分、Transformer、混合精度和融合仍为后续扩展。
