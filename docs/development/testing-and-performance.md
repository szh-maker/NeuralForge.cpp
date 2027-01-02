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

[metal_matmul_plan_test.cpp](../../tests/metal_matmul_plan_test.cpp) 在宿主端模拟不同管线的线程限制，检查分块阈值、尾块、共享输入，以及回退后线程组尺寸和融合操作的选择。关闭 Metal 时也会运行该测试。

在 macOS 上可单独构建并运行资源测试，不需要模型文件或第三方数据集。

```sh
cmake -S . -B build-metal -DNEURALFORGE_ENABLE_METAL=ON -DBUILD_TESTING=ON -DNEURALFORGE_ENABLE_SAFETENSORS=OFF
cmake --build build-metal --target gpu_context_test gpu_engine_test gpu_adapter_link_test metal_matmul_params_test \
    metal_matmul_plan_test metal_buffer_cache_test metal_allocation_test metal_engine_test metal_activation_test \
    metal_batched_matmul_test metal_causal_softmax_test metal_attention_test metal_multi_head_attention_test \
    metal_layer_norm_test metal_gelu_test metal_feed_forward_test metal_transformer_block_test \
    metal_cross_entropy_test metal_classification_test metal_gather_test metal_embedding_test metal_lm_head_test metal_gpt_test metal_adamw_test
ctest --test-dir build-metal -R '^(gpu|metal)_' -V
```

`metal_source_test` 通过 `xcrun` 检查各个独立的 `.metal` 文件和构建目录中的 `metal/embedded.metal`、`metal/embedded_simdgroup.metal`。这两份嵌入源码与运行时传给 Metal 的源码一致。此测试无需 GPU。当 `xcrun` 找不到 Metal Toolchain 时显示 `Skipped`。如果本机有可直接运行的编译器，可在配置时指定 `-DNEURALFORGE_METAL_COMPILER=/path/to/metal`。显式指定的编译器无法运行或源码编译出错时，测试失败。

[metal_allocation_test.cpp](../../tests/metal_allocation_test.cpp) 通过系统默认 GPU 验证真实分配、空资源、容量上限、Storage 归属和释放顺序。[metal_engine_test.cpp](../../tests/metal_engine_test.cpp) 验证跨设备复制、视图读写、空张量、标量和 `f16` 位模式。`write_many` 测试检查重叠区间的位模式，并验证末个目标无效时其余目标保持原值。矩阵测试从 `(37,19) × (19,35)` 开始，依次执行矩阵乘法、列偏置加法和沿列求和，逐步对照 CPU 结果。其他用例覆盖共享存储、转置、负步长、广播、空维度和索引溢出。全连接层用手算值检查 `Linear<float>` 的前向输出及 `dx`、`dw`、`db`。

分块矩阵乘法测试覆盖非整块尺寸和非连续输入，并在尾块检查加偏置和 ReLU 对 NaN、无穷和正零的处理。[命令批处理](../components/storage.md#metal-命令批处理)测试检查同一上下文的引擎副本、独立上下文、临时张量生命周期、宿主读写和标签校验的同步时机，以及嵌套、回调失败和异常退出。

原地更新测试检查偏移、完全重合、错位重叠、互不相交的共享区间以及非连续源。训练测试以相同种子在 CPU 和 GPU 上按尺寸创建全连接层，执行两次梯度累积和一次 SGD 更新，对照更新前后的预测值。

[metal_activation_test.cpp](../../tests/metal_activation_test.cpp) 对照 CPU 检查 ReLU、Softmax 和 MSE 的前向及反向，覆盖极小梯度、非有限值、共享视图和跨多轮的平方差归约。XOR 用例以同一随机种子初始化两个全连接层，比较两种引擎上单次 SGD 更新前后的 MSE，并检查损失下降。

[metal_cross_entropy_test.cpp](../../tests/metal_cross_entropy_test.cpp) 对照 CPU 检查整数标签和软标签的损失与梯度，覆盖共享视图、大批次归约、极端得分、概率和的容差边界和非法标签。[延迟汇总](../components/storage.md#metal-延迟汇总)用例覆盖提前读取、整组和尾批加权，以及跨命令缓冲区阻止非法批次和后续批次的参数更新。连续 17 批用例对照同步执行和延迟汇总的累计损失与最终参数。三分类用例验证一次 SGD 更新后交叉熵下降。

[metal_classification_test.cpp](../../tests/metal_classification_test.cpp) 对照 CPU 检查逐列预测、正确数、跨批准确率和混淆矩阵，覆盖并列得分、非连续视图、无效输入和计数矩阵尺寸溢出。

[metal_gather_test.cpp](../../tests/metal_gather_test.cpp) 检查按索引复制列时的元素位模式、视图布局和索引边界，并验证随机分批和数据集划分保留输入与标签的配对。

没有默认设备时，依赖设备的 `metal_*` 单元测试和 `gpt_training_metal` 返回 77，MNIST 的 Metal 训练和加载测试按程序输出的无设备提示跳过。CTest 将这些情况显示为 `Skipped`。命令队列、缓冲区、计算管线创建失败或计算出错都会导致测试失败。

## 组件验收

| 阶段 | 核心验证 |
| --- | --- |
| 当前 Matrix | 初始化、行主序索引、深拷贝独立性、自赋值、移动后源对象、空矩阵形状 |
| Matrix 扩展 | span 的 const 语义、fill、swap、reshape 成功及失败后状态、生命周期规则 |
| 通用算子 | 手算小矩阵、非方阵、零维度、尾块、覆盖与累加、别名规则 |
| 网络层 | 前向参考值、有限差分梯度检查、多个样本、梯度累加 |
| 训练闭环 | 固定随机种子、小数据拟合、一次参数更新对照、保存加载往返 |
| 新后端 | 用手算值或独立参考算法验证，再对照各后端在相同形状和数值边界下的结果 |

浮点计算使用绝对与相对误差容限；数据复制等预期精确的操作可以精确比较。对含求和的并行算法，不能凭数学结合律承诺浮点结果逐位一致；需要固定求和顺序或明确误差范围。

现有测试覆盖索引越界、尺寸溢出和截断文件等错误。构造异常和内存耗尽仍需专门的故障注入测试。

Shape 和 TensorLayout 的测试各使用两个翻译单元，检查头文件重复定义导致的链接问题。所有权、视图或缓冲区行为变化时，按需使用地址与未定义行为检查工具。

## 因果 Softmax 基准

[`causal_softmax_benchmark`](../../benchmarks/causal_softmax_benchmark.cpp) 分别测量[因果 Softmax](../components/softmax.md#因果-softmax) 的前向和反向。默认参数为 `B = 2`、`H = 4`、`T = 128`、`D = 64`。`--batch` 接受 `BxH`，`--seq-len` 决定得分张量的两个末轴，`--head-dim` 决定缩放系数 `1 / sqrt(D)`。

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DNEURALFORGE_BUILD_BENCHMARKS=ON
cmake --build build-bench --target causal_softmax_benchmark
./build-bench/benchmarks/causal_softmax_benchmark --backend cpu --threads 8 --batch 2x4 --seq-len 128 --head-dim 64 --warmup 20 --iterations 31 --ops-per-sample 8
```

在 macOS 上配置时加上 `-DNEURALFORGE_ENABLE_METAL=ON`，使用 `--backend both` 对照 CPU 与 Metal。单独测 Metal 时省略 `--threads`。也可试用 `--seq-len 513` 检查较长的非对齐序列。

前向从已准备好的原始得分开始计时，反向从已保存的前向概率和上游梯度开始计时。两者均不包含矩阵乘法、输入上传或结果校验。每次采样执行多次运算时，Metal 在一次 `with_command_batch` 中编码，等待完成后按调用次数折算为毫秒。最后一组的全部输出逐元素与独立双精度结果比较，报告最大绝对误差 `max_abs`。未来位置要求精确为零。

## 注意力基准

[`attention_benchmark`](../../benchmarks/attention_benchmark.cpp) 测量[因果缩放点积注意力](../components/attention.md)。它沿用因果 Softmax 基准的参数，这里 Q、K、V 和上游梯度均为 `[B,H,T,D]`。计时从已分头的张量开始，不包含线性投影或后续的头合并。

通过 `--layout` 选择 Q、K、V 的存储方式。省略该参数时使用独立张量，保持原有输出格式。显式指定时表格末尾会显示 `layout` 列。

| 取值 | 输入存储 |
| --- | --- |
| `separate` | 三个独立的连续张量 |
| `packed` | 同一块 `[B,T,H,3D]` 存储，每个头依次存放 Q、K、V。通过轴置换与切片得到共享视图 |
| `all` | 在每个后端依次测量上述两种布局，复用相同输入数据和双精度参考结果 |

打包、上传和创建输入视图均在计时前完成。两种布局的上游梯度均为独立连续张量。比较相同后端、相同操作的 `median_ms`，同时用 `max_abs` 检查两种布局的数值误差。

| 操作 | 计时范围 | `max_abs` |
| --- | --- | --- |
| `forward` | 两次批量矩阵乘法和一次因果 Softmax | 注意力输出相对于双精度参考的最大绝对误差 |
| `backward` | 复用计时前保存的训练记录，执行四次批量矩阵乘法和一次因果 Softmax 反向 | `dQ`、`dK`、`dV` 三者中的最大绝对误差 |

已启用 Metal 和 Benchmark 的 Release 构建可直接执行以下命令。

```sh
cmake --build build-metal-release --target attention_benchmark
./build-metal-release/benchmarks/attention_benchmark --backend both --layout all --threads 8 --batch 2x4 --seq-len 128 --head-dim 64 --warmup 20 --iterations 31 --ops-per-sample 8
./build-metal-release/benchmarks/attention_benchmark --backend both --layout all --threads 8 --batch 2x4 --seq-len 512 --head-dim 64 --warmup 20 --iterations 31 --ops-per-sample 8
```

只测 CPU 时用 `--backend cpu`。Metal 将每个样本中的调用放在同一个命令批次中，即使 `--ops-per-sample 1` 也只在样本末尾等待。多次调用时，耗时按每次完整前向或反向报告。最后一个样本的所有结果在计时结束后读回并逐元素校验。参考实现逐行遍历可见键，独立计算输出和梯度。

对于上面两组尺寸，打包布局的行步长为 `4 × 3 × 64 = 768` 个元素。按[自动选择规则](../components/storage.md#metal-矩阵运算)，支持 SIMD-group 的设备优先用 `shared_simdgroup` 计算共享缓冲区中的 `Q × Kᵀ`，用 `simdgroup` 计算 `P × V` 和四个反向乘积。可用以下命令检查调度、带尾块的视图、强制指定的共享内核和完整注意力结果。

```sh
cmake --build build-metal-release --target metal_matmul_plan_test metal_batched_matmul_test metal_matmul_fusion_test metal_attention_test
ctest --test-dir build-metal-release -R '^metal_(matmul_plan|batched_matmul|matmul_fusion|attention)_test$' --output-on-failure
```

## 多头注意力基准

[`multi_head_attention_benchmark`](../../benchmarks/multi_head_attention_benchmark.cpp) 测量[多头自注意力](../components/multi-head-attention.md) 的完整前向和反向。输入和上游梯度均为 `[B,T,H*D]`。QKV 布局由投影确定，此基准不接受 `--layout`。

| 操作 | 计时范围 | 校验对象 |
| --- | --- | --- |
| `forward` | QKV 投影、分头视图、因果注意力、合头、输出投影 | 输出 |
| `backward` | 复用预先生成的训练记录，计算输出投影梯度、注意力反向、梯度打包和 QKV 投影梯度 | `dx` 及四个参数梯度 |

```sh
cmake --build build-metal-release --target multi_head_attention_benchmark multi_head_attention_test head_layout_test metal_multi_head_attention_test
ctest --test-dir build-metal-release -R '^((metal_)?multi_head_attention|head_layout)_test$' --output-on-failure
./build-metal-release/benchmarks/multi_head_attention_benchmark --backend both --threads 8 --batch 2x4 --seq-len 128 --head-dim 64 --warmup 20 --iterations 31 --ops-per-sample 8
./build-metal-release/benchmarks/multi_head_attention_benchmark --backend both --threads 8 --batch 2x4 --seq-len 512 --head-dim 64 --warmup 20 --iterations 31 --ops-per-sample 8
```

各后端使用相同的单精度输入、权重和偏置，上游梯度按 `1 / sqrt(B*T)` 缩放。计时不含初始化、结果读回和校验。Metal 每次采样使用一个命令批次。`max_abs` 为最后一组结果相对于同一层 CPU 双精度计算的最大绝对误差。独立公式与中心差分由[单元测试](../../tests/multi_head_attention_checks.h) 负责。

## LayerNorm 基准

[`layer_norm_benchmark`](../../benchmarks/layer_norm_benchmark.cpp) 测量 [LayerNorm](../components/layer-norm.md) 处理连续 `[B,T,C]` 输入的耗时。`--batch` 只传批次大小，`--features` 传整个特征轴宽度。与上面的多头注意力对照时，取 `C = H × D = 256`。

```sh
cmake --build build-metal-release --target layer_norm_benchmark layer_norm_test metal_layer_norm_test metal_layer_norm_probe_test
ctest --test-dir build-metal-release -R '^(metal_)?layer_norm(_probe)?_test$' --output-on-failure
./build-metal-release/benchmarks/layer_norm_benchmark --backend both --kernel auto --params-kernel all --threads 8 --batch 2 --seq-len 128 --features 256 --warmup 20 --iterations 31 --ops-per-sample 8
./build-metal-release/benchmarks/layer_norm_benchmark --backend both --kernel auto --params-kernel all --threads 8 --batch 2 --seq-len 512 --features 256 --warmup 20 --iterations 31 --ops-per-sample 8
```

`forward` 计时推理前向。`backward` 复用计时前的训练记录，计算 `dx`、`dgamma`、`dbeta`。两个后端使用相同的单精度数据，参考值由独立的双精度公式计算。`max_abs` 分别报告推理输出的最大绝对误差和三项梯度中的最大绝对误差。训练前向输出在计时外单独校验。

| `--kernel` | Metal 前向和 `dx` 的行归约 |
| --- | --- |
| `auto` | 默认按[特征数和管线能力](../components/storage.md#metal-层归一化)选择，输出实际使用的内核 |
| `threadgroup` | 强制使用共享内存树形归约 |
| `simdgroup` | 强制每行使用一个 SIMD-group，设备或管线不支持时报告错误 |
| `all` | 逐一测量两种实现，回退时省略重复行，CPU 只测一次 |

| `--params-kernel` | Metal 参数梯度归约 |
| --- | --- |
| `auto` | 默认按行数、特征数和管线能力选择 |
| `column` | 每个线程组处理一个特征 |
| `tiled` | 每组用 `8 × 32` 个线程处理相邻 8 个特征，管线不支持时报告错误 |
| `all` | 对比两种实现的完整反向，另加 `params` 行单独测量参数梯度 |

每个样本的所有操作合并到一个 Metal 命令缓冲区。`median_ms` 是包含分配、编码、提交和等待的端到端中位耗时。`gpu_ms` 取同一组正式样本的 GPU 起止时间差的中位数。两列均除以每组操作数，单位为毫秒。CPU 或时间戳不可用时，`gpu_ms` 显示 `-`。

同一后端的反向对照复用同一份自动选择的训练前向缓存。上面的命令固定 `dx` 的行归约，将两种参数梯度实现分别用于 `backward` 和 `params`。后者只计算 `dgamma` 和 `dbeta`，`max_abs` 取两组梯度的最大绝对误差。先核对误差和实际内核，再比较 `params` 的 `gpu_ms` 与 `backward` 的 `median_ms`。两个操作分别采样，无法用中位数之差精确推算 `dx` 的耗时。

要测试所有组合，可用 `--kernel all --params-kernel all`。两种行归约和两种参数梯度归约均可用时，Metal 输出两行前向、四行完整反向和两行独立参数梯度。某种实现不可用时，`all` 省略回退产生的重复行。

## FeedForward 基准

[`feed_forward_benchmark`](../../benchmarks/feed_forward_benchmark.cpp) 测量 [FeedForward](../components/feed-forward.md) 的两次线性投影和中间的 GELU。输入为 `[B,T,C]`，`--features` 指定 C，`--hidden-dim` 指定隐藏宽度 H，默认 H 为 4C。

```sh
cmake --build build-metal-release --target feed_forward_benchmark gelu_test feed_forward_test metal_gelu_test metal_feed_forward_test
ctest --test-dir build-metal-release -R '^(metal_)?(gelu|feed_forward)_test$' --output-on-failure
./build-metal-release/benchmarks/feed_forward_benchmark --backend both --threads 8 --batch 2 --seq-len 128 --features 256 --hidden-dim 1024 --warmup 20 --iterations 31 --ops-per-sample 8
./build-metal-release/benchmarks/feed_forward_benchmark --backend both --threads 8 --batch 2 --seq-len 512 --features 256 --hidden-dim 1024 --warmup 20 --iterations 31 --ops-per-sample 8
```

`forward` 测推理前向。`backward` 复用计时前准备的训练记录，计算输入梯度及四组参数梯度。两个后端使用相同的单精度输入、权重和上游梯度，参考结果由 CPU 双精度计算。表中 `max_abs` 分别取前向输出或全部五个反向结果的最大绝对误差。归一化、残差连接和优化器更新不计入该基准。

## Embedding 基准

[`embedding_benchmark`](../../benchmarks/embedding_benchmark.cpp) 用相同的 ID、单精度参数和上游梯度对比 CPU 与 Metal。[Embedding](../components/embedding.md) 前向逐元素核对查表结果。反向生成完整的 `[V,C]` 梯度，对照独立的双精度求和结果。未使用的行必须严格为零。

```sh
cmake --build build-metal-release --target embedding_benchmark embedding_test metal_embedding_test metal_embedding_plan_test metal_embedding_probe_test
ctest --test-dir build-metal-release -R '^(metal_)?embedding_' --output-on-failure
./build-metal-release/benchmarks/embedding_benchmark --backend both --threads 8 --batch 2 --seq-len 512 --features 256 --vocab-size 4096 --input uniform --ids both --warmup 20 --iterations 31 --ops-per-sample 8
./build-metal-release/benchmarks/embedding_benchmark --backend both --threads 8 --batch 2 --seq-len 512 --features 256 --vocab-size 4096 --input repeated --ids cached --kernel all --warmup 20 --iterations 31 --ops-per-sample 8
for p in 25 50 75; do
    ./build-metal-release/benchmarks/embedding_benchmark --backend metal --batch 2 --seq-len 512 --features 256 --vocab-size 4096 --input hot --hot-percent "$p" --ids cached --kernel all --warmup 20 --iterations 31 --ops-per-sample 8
done
```

`--input uniform` 从整个词表中有放回抽样，`--input repeated` 将所有位置映射到最后一行。`--input hot` 让指定比例的位置引用最后一行，其他位置从其余行抽样，要求词表至少有两行。`--hot-percent` 取 1 到 100 的整数，默认 50，热点位置数向上取整。三种模式均使用种子 5489，改变热点比例时保持上游梯度相同。每个样本保留整组结果，反向至少需要 `4 × V × C × ops_per_sample` 字节存放输出。大词表可减小 `--ops-per-sample`。

`--ids both` 默认依次测量以下两种路径，也可以单独指定其中一种。

- `checked` 直接传入原始 ID，前向和反向都检查取值。Metal 每次操作都要提交命令并等待读回越界标志。
- `cached` 单独测量只读快照的准备时间。前向复用最后一份快照，反向复用该快照生成的训练记录。Metal 同组操作可以合并为一次提交。实际训练若每批更换 ID，每批都要计入准备快照的耗时 `prepare_ids_ms`。

`--kernel` 只控制 Metal 的 `cached` 反向。默认 `auto` 在某个 ID 至少出现 128 次且实际占比达到 50% 时分组。`atomic` 和 `grouped` 分别强制原子累加和分组归约。`all` 用相同数据依次测量这两个内核，分别准备快照，公共前向只测一次。比较 `checked` 与 `cached` 的同步开销时可指定 `--kernel atomic`，让两者使用相同的累加算法。

快照准备独立预热 `--warmup` 次，再按 `--iterations` 采样。每次从相同输入新建一份快照。`prepare_ids_ms` 和 `group_ms` 分别取单份快照的中位数，均不除以 `--ops-per-sample`，也不计入前向或反向的 `median_ms`。

`requested` 表示请求的内核，表中 `kernel` 表示实际执行的内核。`group_ms` 已包含在 `prepare_ids_ms` 中，计入选择、构建索引和上传的耗时。强制 `atomic` 时该项为零。成功建表后还会显示不同 ID 数 `group_count` 和单个 ID 最大出现次数 `max_frequency`。

| 列 | 口径 |
| --- | --- |
| `median_ms` | 每组墙钟耗时除以组内操作数，再取中位数 |
| `gpu_ms` | 逐条累计命令缓冲区的 GPU 执行时间，按操作数摊销后取中位数。时间戳不可用时显示 `-` |
| `wait_ms` | 宿主线程调用 `waitUntilCompleted` 的累计耗时，按操作数摊销后取中位数 |
| `commits`、`waits` | 每个样本实际提交和等待的次数，保留整组计数 |

GPU 执行和宿主等待可能重叠，两列不能相加。反向的 GPU 时间包含梯度表清零。用 `--ops-per-sample 8` 看合并效果，用 `--ops-per-sample 1` 测单次调用延迟。计时统计排除预热、结果读回和数值校验。

## LMHead 基准

[`lm_head_benchmark`](../../benchmarks/lm_head_benchmark.cpp) 使用相同的单精度隐藏状态、词表权重和上游梯度对比 CPU 与 Metal。前向测量 [LMHead](../components/lm-head.md) 的原始得分，反向复用计时前保存的训练记录，同时计算输入和权重梯度。参考值由独立的双精度循环求出。`max_abs` 取前向输出或两项反向结果的最大绝对误差。计时不含交叉熵、查表分支的梯度累加或参数更新。

```sh
cmake --build build-metal-release --target lm_head_test lm_head_training_test metal_lm_head_test lm_head_benchmark
ctest --test-dir build-metal-release -R '^(metal_)?lm_head_' --output-on-failure
./build-metal-release/benchmarks/lm_head_benchmark --backend both --threads 8 --batch 2 --seq-len 128 --features 256 --vocab-size 4096 --warmup 20 --iterations 31 --ops-per-sample 8
./build-metal-release/benchmarks/lm_head_benchmark --backend both --threads 8 --batch 2 --seq-len 512 --features 256 --vocab-size 4096 --warmup 20 --iterations 31 --ops-per-sample 8
```

每个样本保留整组结果。单精度前向输出占 `4 × B × T × V × ops_per_sample` 字节，反向结果占 `4 × (B × T + V) × C × ops_per_sample` 字节。测试大词表时宜先用 `--ops-per-sample 1`。

## GPT 基准

要验证包含数据准备、交叉熵和 AdamW 更新的完整训练流程，可以运行[文本训练程序](../components/gpt.md#用文本文件训练)。CTest 在构建目录生成 137 字节的固定语料，按 123 和 14 字节切分。长度为 8 时，每轮有 15 个训练窗口和 1 个验证窗口。批大小为 4 时，训练的最后一批有 3 个窗口，两轮共更新 8 次。

[`gpt_benchmark`](../../benchmarks/gpt_benchmark.cpp) 测量 [GPT](../components/gpt.md) 的完整前向和参数反向。`--batch BxH` 指定批次与头数，`--head-dim D` 决定每头宽度，特征数为 `C = H × D`。默认两层、隐藏宽度 `4C`、词表大小 4096，位置表长度等于 `--seq-len`。用 `--layers`、`--hidden-dim` 和 `--tie-weights on|off` 改变模型结构。

```sh
cmake --build build-metal-release --target gpt_config_test gpt_test metal_gpt_test gpt_benchmark
ctest --test-dir build-metal-release -R '^(metal_)?gpt_' --output-on-failure
./build-metal-release/benchmarks/gpt_benchmark --backend both --threads 8 --batch 2x4 --seq-len 128 --head-dim 64 --layers 2 --vocab-size 4096 --warmup 20 --iterations 31 --ops-per-sample 8
./build-metal-release/benchmarks/gpt_benchmark --backend both --threads 8 --batch 2x4 --seq-len 512 --head-dim 64 --layers 2 --vocab-size 4096 --warmup 20 --iterations 31 --ops-per-sample 8
```

- `forward` 从整数 ID 开始，计入 ID 校验、位置生成、查表、所有因果块、最终归一化和投影。Metal 在准备下一次前向的 ID 时可能同步之前的命令，一组操作可以发生多次等待。
- `backward` 复用计时前生成的训练记录，计算所有参数梯度，共享模式还会合并词表梯度。两项计时均排除交叉熵、优化器、结果回读和校验。
- 模型初始化和输入数据各自使用种子 5489。上游梯度按 `1 / sqrt(B × T × V)` 缩放。CPU 双精度参考模型的初始参数先舍入到单精度。`max_abs` 是最后一组中所有输出或所有参数梯度相对参考值的最大绝对误差。

每个元素的允许误差为 `1e-5 + 1e-5 × abs(reference)`。特征很少时，部分 token 的特征方差很小，归一化和多层反向可能放大单精度舍入误差。例如 `--batch 2x1 --seq-len 64 --head-dim 4 --vocab-size 31` 在 CPU 上可能触发词表梯度校验失败。报错中的 `gradient[i]` 对应 [GPT 参数顺序](../components/gpt.md#前向和反向约定) 的第 i 项，从 0 开始。可对照 `abs_error` 和 `tolerance` 判断超限幅度。

每组保留全部结果。单精度前向输出占 `4 × B × T × V × ops_per_sample` 字节，反向结果占 `4 × parameter_count × ops_per_sample` 字节。双精度参考值、逐层注意力缓存和临时张量另占内存。大模型可先使用 `--ops-per-sample 1`。

## AdamW 基准

[`adamw_benchmark`](../../benchmarks/adamw_benchmark.cpp) 测量 [AdamW](../components/adamw.md) 更新整组参数一次的耗时。默认使用一个连续 `[1,N]` 张量，`--elements 1048576` 与一张 `[4096,256]` 词表的元素数相同。以下命令使用已启用测试、基准和 Metal 的 Release 构建。

```sh
cmake --build build-metal-release --target adamw_test adamw_formula_test metal_adamw_test metal_adamw_probe_test metal_adamw_kernel_test metal_adamw_fusion_test adamw_benchmark benchmark_test metal_command_probe_test
ctest --test-dir build-metal-release -R '^(benchmark_test$|metal_command_probe_test$|(metal_)?adamw_)' --output-on-failure
./build-metal-release/benchmarks/adamw_benchmark --backend both --threads 8 --kernel all --elements 1048576 --warmup 20 --iterations 31 --ops-per-sample 8
```

- 默认每步直接传入一组预生成的梯度，按固定种子生成的顺序从两组梯度中选取。计时包含整组检查、偏差修正以及参数和两份矩的更新。数据生成、状态分配、最终读回和数值校验均在计时区间外。
- 预热和计时共用同一份状态。上面的命令执行 `(20 + 31) × 8 = 408` 步，计时取后 31 组，每组 8 步。Metal 每组在 `with_command_batch` 结束时等待。输出的时间单位为毫秒每步。将 `--ops-per-sample` 设为 1 可测单步延迟。
- `max_abs` 始终报告完整序列结束后全部参数的最大绝对误差。`original` 和 `precomputed` 的参考计算复用单精度超参数和衰减乘数，以双精度独立递推两个矩、偏差修正和参数值。输入每 257 个元素重复一次，其中一个梯度始终为零。基础容差为 `1e-5 + 1e-5 × abs(reference)`。`memory` 模式要求最终结果完全相同。
- 总步数（含预热）超过 2048 时，基准在基础容差上加入每个权重的单精度舍入误差估计。每步将已有估计乘以衰减系数，再加上 `2⁻²⁴ × (|衰减后的权重| + |更新量| + |新权重|)`。这是针对乘法和减法的估计。所有参数仍须有限。
- 长序列通过上述检查后，基准会恢复初始权重、清零矩和步数，用相同的内核与梯度序列独立重放 257 步，严格按基础容差校验。`replay_abs` 报告这一个梯度周期的最大绝对误差。重放不计入耗时、步数和 Metal 命令统计。`memory` 无需重放。

### 对比 AdamW 多参数更新

固定 `--elements` 总元素数，用 `--params P` 将它均分给 P 个独立分配的连续张量。每次 `step` 更新整组，步数只加一。输入按全局元素下标生成，切分前后权重和梯度逐项相同，读回校验覆盖每个张量。

```sh
./build-metal-release/benchmarks/adamw_benchmark --backend cpu --threads 8 --elements 1048576 --params all --gradients bound --fusion both --warmup 5 --iterations 31 --ops-per-sample 8
./build-metal-release/benchmarks/adamw_benchmark --backend both --threads 8 --elements 1048576 --params all --gradients bound --kernel scalar --threadgroup 256 --fusion both --warmup 5 --iterations 31 --ops-per-sample 8
```

`--params all` 依次运行 1、16、64、256、1024 个张量。总元素数必须能被每一档整除。上述命令每组处理 8 个完整更新步。第一条只测 CPU。第二条在每个参数规模下先测 CPU，再测 Metal。

`--fusion off` 是默认值。`on` 请求融合，`both` 分别测量逐张量与融合更新。末列 `fusion` 由实际执行路径决定。单参数只输出 `off`。融合基准使用 `--formula original`。仅测 CPU 时保留 `--kernel` 和 `--threadgroup` 的默认值。包含 Metal 时可使用 `--kernel auto` 或 `scalar`。

[CPU 融合](../components/adamw.md#cpu-多参数融合)将这 1048576 个元素划分为 512 个任务，8 线程下每步只调度一次线程池。关闭融合时，64 个张量各有 16384 个元素，刚好达到并行阈值，每步需要调度 64 次。256 和 1024 个张量时，单个张量低于阈值，逐张量路径串行执行。可用 `--threads 1` 对照。

下表为 Metal 每组预期的派发次数。每组只提交和等待各一次。设备缺少[融合能力](../components/adamw.md#metal-多参数融合)时，`both` 跳过 Metal 融合行并给出提示，`on` 返回 77。

| `params` | `elems/param` | 逐张量每组 `dispatches` | 融合每组 `dispatches` |
| ---: | ---: | ---: | ---: |
| 1 | 1048576 | 8 | 跳过 |
| 16 | 65536 | 128 | 8 |
| 64 | 16384 | 512 | 8 |
| 256 | 4096 | 2048 | 8 |
| 1024 | 1024 | 8192 | 8 |

两条路径独立初始化参数和矩，均在计时前创建执行计划。对照同一后端、相同张量数和梯度模式的两行，先核对 `max_abs`，再比较 `median_ms`。Metal 还可比较 `dispatches`、`gpu_ms` 和 `encode_ms`。直接传入梯度时，Metal 融合路径的端到端时间还包含每步构建梯度地址表的开销。

选择梯度模式时请留意两种调用的校验成本。

- `--gradients bound` 在计时前写入每个参数的梯度，之后用 `step(engine)` 重复读取。绑定时一次性检查存储重叠，适合观察多次调度的成本。固定梯度下更新方向常接近 ±1，因此基准使用学习率 `1/1024`，减少未融合乘加时逐步累积的舍入偏差。
- `--gradients direct` 是默认模式，使用 `create_direct` 只绑定权重，准备两组梯度，学习率为 `0.001`。每步调用 `step(engine, gradients)`，对 P 个梯度分别查询[可写区间索引](../components/adamw.md#参数与梯度的重叠检查)，整组预检为 O(P log P)。这部分计入端到端时间。

以下命令用于复测直接传入梯度的场景。比较不同版本时固定梯度模式和参数数量。`direct` 与 `bound` 还会影响梯度数据和 Metal 地址表的准备成本，两者的耗时差不能直接作为校验耗时。

```sh
./build-metal-release/benchmarks/adamw_benchmark --backend both --threads 8 --elements 1048576 --params all --gradients direct --kernel scalar --threadgroup 256 --fusion on --warmup 5 --iterations 31 --ops-per-sample 8
```

[CPU 测试](../../tests/adamw_test.cpp) 对照单线程和多线程的两条路径，覆盖跨张量分块、共享梯度、切片偏移、免衰减设置及无效梯度后的重试。

### 对比 AdamW 公式和访存开销

固定元素数、线程组尺寸和每组更新次数，再用 `--formula all` 比较三种计算。每行从相同的参数初值、零矩和步数 0 开始，使用同一梯度序列。以下命令中每行预热 160 步、计时 992 步。

```sh
./build-metal-release/benchmarks/adamw_benchmark --backend both --threads 8 --kernel scalar --threadgroup 256 --formula all --elements 1048576 --warmup 5 --iterations 31 --ops-per-sample 32
```

| `--formula` | `operation` | 每步执行的计算 |
| --- | --- | --- |
| `original` | `step` | 默认值。按训练公式分别修正两个矩 |
| `precomputed` | `step` | 每个张量在宿主端预计算两个系数，逐元素更新由三次除法减为一次 |
| `memory` | `memory` | 保持四读三写，对每个元素同时赋值 `(w, m, v) = (m, v, w + g)`，只保留一次加法 |

设 `c1 = 1 - beta1^t`、`r = sqrt(1 - beta2^t)`，两个 AdamW 版本用相同方法更新一阶矩 `m` 和二阶矩 `v`。预计算将修正项移入学习率和 epsilon。

```text
alpha = learning_rate * r / c1
scaled_epsilon = epsilon * r
w = decay_factor * w - alpha * (m / (sqrt(v) + scaled_epsilon))
```

两个系数用双精度计算，再转为单精度。超出单精度正规数范围时退回原公式。基准会检查实际选择，出现回退时停止报告该组结果。两种公式均对照同一份双精度参考，舍入顺序不同可能导致 `max_abs` 略有变化。

`memory` 只用于衡量相同读写量下的耗时。它复用分块、调度和命令提交逻辑，按单精度独立模拟三份状态轮换，要求最终参数完全一致。比较同一配置下的 `median_ms`，在 Metal 上再看 `gpu_ms`。若两种公式的耗时都接近 `memory`，说明在当前尺寸和调度下，减少除法的潜在收益有限。这个对照无法单独确定物理内存带宽上限。

[CPU 测试](../../tests/adamw_formula_test.cpp) 和 [Metal 测试](../../tests/metal_adamw_kernel_test.cpp) 还核对权重、两个矩和只读梯度，覆盖分块尾部与系数回退。

### 对比 AdamW 的 Metal 内核

`--kernel` 控制基准的 Metal 路径。首行的 `kernel=` 和 `threadgroup=` 显示请求，表格的同名列显示实际执行的内核和每个线程组的线程数。CPU 行的这两列显示 `-`。仅使用 CPU 时保留默认选项。

| 选项 | 行为 |
| --- | --- |
| `auto` | 默认值。当前与常规训练一样使用标量内核，等待不同设备和参数规模的对比数据 |
| `scalar` | 每线程处理一个元素 |
| `float4` | 每线程处理四个元素。最后不足四个元素的线程使用相同的标量公式处理余数 |
| `all` | 每个参数数量、每种公式先测 `scalar`，再测 `float4`。单个张量不足四个元素时只测一次标量。选择 `--backend both` 时 CPU 每种公式每档只测一次 |

逐张量更新时，两个内核使用相同的命令提交方式，每步每个参数派发一次。每次对比都从相同的参数初值、零矩和步数 0 开始。向量入口要求四个张量分别使用独立的缓冲区，起始偏移按 4 个 float 对齐，且至少有 4 个元素。条件不满足时回退到标量入口。基准创建的四个张量都从独立缓冲区的起点开始。

可先比较 `gpu_ms`，再看 `median_ms` 的变化。以下命令用 32 步摊销一次提交和等待，第二组额外覆盖 3 个尾部元素。

```sh
./build-metal-release/benchmarks/adamw_benchmark --backend metal --kernel all --elements 1048576 --warmup 5 --iterations 31 --ops-per-sample 32
./build-metal-release/benchmarks/adamw_benchmark --backend metal --kernel all --elements 1048579 --warmup 5 --iterations 31 --ops-per-sample 32
```

### 对比 AdamW 的线程组尺寸

`--threadgroup auto` 在逐张量更新时使用管线的 `threadExecutionWidth`，融合时使用 256 与管线上限中的较小值。指定 `32`、`64`、`128`、`256` 或 `512` 可固定一维线程组的宽度。`--threads` 控制 CPU 工作线程数，两个选项相互独立。

```sh
./build-metal-release/benchmarks/adamw_benchmark --backend both --threads 8 --kernel all --threadgroup all --elements 1048576 --warmup 5 --iterations 31 --ops-per-sample 32
./build-metal-release/benchmarks/adamw_benchmark --backend metal --kernel float4 --threadgroup 128 --elements 1048579 --warmup 5 --iterations 31 --ops-per-sample 32
```

第一条命令测一次 CPU，再分别对两个内核从小到大测试五档尺寸。每行使用相同的梯度序列，独立预热 160 步、计时 992 步。先在同一内核内比较 `gpu_ms` 和 `median_ms`，再用第二条命令的形式单独复测候选配置。可换用带余数的元素数量检查尾部处理。

每个内核的上限取设备 X 维限制与该管线 `maxTotalThreadsPerThreadgroup` 的较小值。`all` 会跳过超限尺寸并在标准错误中提示。单独指定超限尺寸会在派发前报错。更改基准参数不会修改训练时的选择策略。

[内核选择测试](../../tests/metal_adamw_probe_test.cpp) 在没有 GPU 的环境下也能检查线程组选择、上限和回退条件。[设备测试](../../tests/metal_adamw_kernel_test.cpp) 对照双精度递推，覆盖各档线程组边界、切片和尾部，核对连续四步的权重和两个矩，并检查超限时所有输入保持原值。

### 如何判断 AdamW 的耗时来源

每步读取参数、梯度、一阶矩和二阶矩，写回参数和两份矩。单精度的逻辑读写量为 `7 × 4 × N` 字节，默认形状每步 28 MiB。等效带宽使用十进制 GB/s，按 `28 × N / (耗时毫秒 × 10⁶)` 计算。缓存命中也计入逻辑读写量，实际内存总线流量需要硬件计数器测量。

| 列 | 含义 |
| --- | --- |
| `GB/s` | CPU 和 Metal 使用端到端的每步中位时间 `median_ms` 计算的等效带宽 |
| `gpu_ms` | Metal 命令缓冲区从 GPU 开始到完成的时间，包含组内各次派发及其间隔 |
| `wait_ms` | 宿主在 `waitUntilCompleted()` 内等待的时间，可能与 GPU 执行重叠 |
| `encode_ms` | 宿主从按需创建命令缓冲区到 `endEncoding` 的耗时，包含资源绑定和派发编码，不含管线查找、提交和等待 |
| `dispatches` | 每组实际派发的计算内核数。逐张量更新每步派发 P 次，融合更新每步派发一次，基准逐组核对计数 |
| `commits`、`waits` | 每组实际提交和等待次数。当前合并提交时预期各为 1 |
| `gpu_GB/s` | 使用 `gpu_ms` 计算的设备端等效带宽 |

编码、GPU 执行和宿主等待分别按组累计，除以每组完整优化步数，再取中位数。计数列保留每组的实际次数。等待时间与 GPU 时间存在重叠，不能直接相加。计时组缺少有效 GPU 时间戳时，`gpu_ms` 和 `gpu_GB/s` 显示 `-`，其余列仍可用。CPU 行的 Metal 专属列显示 `-`。

可在相同参数量下比较不同的提交粒度。以下三次运行均预热 160 步、计时 992 步，使用同一梯度序列。

```sh
for n in 1 8 32; do ./build-metal-release/benchmarks/adamw_benchmark --backend metal --elements 1048576 --warmup $((160/n)) --iterations $((992/n)) --ops-per-sample "$n"; done
```

若增大每组步数后 `median_ms` 明显下降而 `gpu_ms` 变化较小，可优先检查提交和同步开销。若两者接近且都趋于稳定，可继续对比内核的访存方式和线程组尺寸。单凭 `wait_ms` 较高无法判断瓶颈。

[共享测试](../../tests/adamw_checks.h) 根据完整的历史梯度计算加权平均，并验证整组预检、免衰减参数和梯度保留。[集成测试](../../tests/adamw_integration_checks.h) 使用两层 GPT 训练 10 步，核对步数与下一词交叉熵。[Metal 测试](../../tests/metal_adamw_test.cpp) 还覆盖同一命令批次内的连续更新，以及延迟校验出错后的重试。[融合测试](../../tests/metal_adamw_fusion_test.cpp) 逐项对照两条路径的结果，检查异形参数、共享梯度、切片偏移和每步派发次数。

## TransformerBlock 基准

[`transformer_block_benchmark`](../../benchmarks/transformer_block_benchmark.cpp) 计时整个 [Pre-LN 因果块](../components/transformer-block.md)，包含两个 LayerNorm、一次多头自注意力、一次前馈网络及两条残差连接。`--batch BxH` 指定批次和头数，`--head-dim D` 指定每头宽度。特征数为 `C = H × D`，隐藏宽度 `--hidden-dim` 默认为 `4C`。

```sh
cmake --build build-metal-release --target transformer_block_benchmark transformer_block_test metal_transformer_block_test
ctest --test-dir build-metal-release -R '^(metal_)?transformer_block_test$' --output-on-failure
./build-metal-release/benchmarks/transformer_block_benchmark --backend both --threads 8 --batch 2x4 --seq-len 128 --head-dim 64 --warmup 20 --iterations 31 --ops-per-sample 8
./build-metal-release/benchmarks/transformer_block_benchmark --backend both --threads 8 --batch 2x4 --seq-len 512 --head-dim 64 --warmup 20 --iterations 31 --ops-per-sample 8
```

`forward` 测量推理前向。`backward` 复用计时前创建的训练记录，包含输入梯度、两条残差的梯度累加和 12 组参数梯度。优化器更新及结果读回在计时范围外。每组保留所有输出，内存紧张时可减小 `--ops-per-sample`。

输入与参数使用固定种子 5489。上游梯度按 `1 / sqrt(B × T)` 缩放。默认 `--input standardized` 在计时前对每个非常量 token 的输入特征做标准化，`--input uniform` 保留原始的均匀随机值。实际模型不会额外执行输入标准化。比较耗时和误差时应固定输入模式。

当 C 只有 2 或 3 时，均匀随机输入中可能出现接近常数的行。LayerNorm 的标准差倒数会放大舍入误差，此时基准的逐元素校验可能失败。CPU 双精度参考使用与单精度后端相同的输入和初始参数。两种模式的误差上限均为 `1e-5 + 1e-5 × abs(reference)`。`max_abs` 取前向输出或全部 13 个反向结果的最大绝对误差。

## 矩阵乘法基准

[`matmul_benchmark`](../../benchmarks/matmul_benchmark.cpp) 比较 `float` 矩阵乘法 `[M,K] × [K,N]`。构建选项 `NEURALFORGE_BUILD_BENCHMARKS` 默认关闭，可独立于示例和单元测试开启。仅测试 CPU 时，省略 Metal 选项并使用 `--backend cpu`。

```sh
cmake -S . -B build-metal-release -DCMAKE_BUILD_TYPE=Release \
    -DNEURALFORGE_ENABLE_METAL=ON -DNEURALFORGE_BUILD_BENCHMARKS=ON
cmake --build build-metal-release --target matmul_benchmark
./build-metal-release/benchmarks/matmul_benchmark --backend both
./build-metal-release/benchmarks/matmul_benchmark --backend both --threads 8 --batch 2x4 --layout transpose-right --shape 128x64x128 --ops-per-sample 8 --iterations 15
./build-metal-release/benchmarks/matmul_benchmark --backend both --threads 8 --batch 2x4 --layout contiguous --shape 128x128x64 --ops-per-sample 8 --iterations 15
./build-metal-release/benchmarks/matmul_benchmark --backend metal --kernel all --ops-per-sample 8
./build-metal-release/benchmarks/matmul_benchmark --backend metal --kernel all --linear --shape 128x784x64 --shape 128x784x128 --shape 128x784x256 --ops-per-sample 8 --iterations 15
./build-metal-release/benchmarks/matmul_benchmark --backend metal --kernel auto --linear --shape 128x784x64 --shape 128x784x128 --shape 128x784x256 --ops-per-sample 8 --iterations 15
./build-metal-release/benchmarks/matmul_benchmark --backend both --threads 8 --shape 33x17x65 --layout all --epilogue all
./build-metal-release/benchmarks/matmul_benchmark --backend metal --kernel auto --shape 128x784x32 --shape 128x784x64 --shape 128x784x128 --shape 128x784x256 --shape 128x784x512 --ops-per-sample 8 --iterations 15
./build-metal-release/benchmarks/matmul_benchmark --backend metal --kernel register_tiled --shape 33x17x65 --layout all
./build-metal-release/benchmarks/matmul_benchmark --backend metal --kernel register_tiled_4x4 --shape 65x17x129 --layout all
./build-metal-release/benchmarks/matmul_benchmark --backend metal --kernel simdgroup --shape 512x768x3072 --ops-per-sample 8
./build-metal-release/benchmarks/matmul_benchmark --backend both --layout all \
    --shape 128x784x64 --shape 128x64x784 --warmup 3 --iterations 11
for group in 1 8; do
    ./build-metal-release/benchmarks/matmul_benchmark --backend both --threads 4 \
        --shape 128x784x64 --shape 512x512x512 --ops-per-sample "$group" --iterations 11
done
```

| 选项 | 用途 |
| --- | --- |
| `--backend` | 默认 `cpu`。指定 `metal` 只测 GPU，指定 `both` 则依次运行 CPU、Metal。启用 Metal 但没有设备时返回 77。 |
| `--profile` | 配合 `--backend metal` 或 `--backend both` 使用，在每条 Metal 结果下显示[分阶段耗时](#metal-分阶段计时)和缓冲区计数。 |
| `--kernel` | 默认 `auto`，由 [MatmulPlan](../../src/backend/metal/matmul_plan.h) 自动选择。使用 `metal` 或 `both` 时可以指定下表中的内核名称或 `all`。 |
| `--batch B`、`--batch BxH` | 选择三维或四维批量乘法。可组合 `--layout`、`--kernel` 和 `--ops-per-sample`，与 `--linear`、`--epilogue` 互斥。 |
| `--shape MxKxN` | 单个矩阵的逻辑尺寸，可重复指定。批量模式默认测 `128x64x128` 和 `128x128x64`。二维模式默认测量 `128x784x64`、边长 256、512、1024、2048 的方阵和 `512x768x3072`。 |
| `--layout` | 默认 `contiguous`。可选 `transpose-left`、`transpose-right`、`strided` 或 `all`。跨步模式从右矩阵的第 1 列起每隔两列取一列，列号从 0 开始。 |
| `--epilogue` | 默认 `none`。可选 `bias`、`bias-relu` 或 `all`。可与任意 `--layout` 组合。 |
| `--linear` | 按前向形状展开下面四项独立测量。与 `--layout` 和 `--epilogue` 互斥。 |
| `--warmup`、`--iterations` | 默认每组预热 2 次，再计时 7 次。预热可为 0，计时次数至少为 1。 |
| `--threads` | [CPU 线程数](../components/tensor.md#cpu-并行矩阵乘法)，包含调用线程，默认 1。在 `both` 模式下仅影响 CPU 行。 |
| `--ops-per-sample` | 每个计时样本执行的矩阵乘法总次数。默认 1，显式指定 `--schedule` 时默认 32。预热和正式计时都以完整样本为单位。 |
| `--schedule` | 配合 `--backend metal` 或 `--backend both` 比较[命令调度](#metal-命令调度对比)。可选 `sync`、`merged`、`async` 和 `all`。省略时沿用每样本一次提交的行为。 |
| `--ops-per-command` | `sync`、`async` 和 `all` 中每个命令缓冲区最多编码的乘法次数，默认取 8 与样本总次数的较小值。取值范围为 1 到样本总次数。 |
| `--max-in-flight` | 限制已提交且尚未回收的命令缓冲区数量。仅接受正整数，配合 `--schedule async` 或 `--schedule all` 使用，只影响 `async` 行。默认上限为一个样本的提交总数，指定更大的值也按这个数量预留槽位。 |
| `--buffer-reuse` | 配合 `--backend metal` 或 `--backend both`，选择 `on`、`off` 或 `both` 对比[跨样本缓冲区复用](#metal-缓冲区复用)。默认分组测量开启复用。未显式设置此选项时，单次运算保持即时执行。 |

`--batch 2x4` 表示每次调用计算 8 对独立矩阵。每个样本和每个头使用不同的输入，双精度参考值逐矩阵计算。`--layout transpose-right` 只转置各个右矩阵的末两轴。基准的左右操作数独立分配，共享存储的 Q、K 由 [Metal 批量乘法测试](../../tests/metal_batched_matmul_test.cpp) 单独覆盖。

在上述批量下，`128x64x128` 右转置和 `128x128x64` 连续输入分别有 128 和 64 个 32 × 32 输出块。两组的 `auto` 都会优先尝试 `simdgroup`。可用 `--kernel all` 对比同一形状的各个内核。`--ops-per-sample` 只控制计时样本内的调用次数，不参与单次派发的选核。

指定 `--linear` 或 `--epilogue` 时，输出增加 `epilogue` 列。给定 `W[M,K]`、`X[K,N]`、`b[M,1]` 和上游梯度 `dY[M,N]`，`--linear` 按下表设置逻辑尺寸和输入视图。

| 运算 | 输出中的 M × K × N | layout | epilogue |
| --- | --- | --- | --- |
| Linear 前向 `W × X + b` | M × K × N | `contiguous` | `bias` |
| Linear 与 ReLU 前向 `max(0, W × X + b)` | M × K × N | `contiguous` | `bias-relu` |
| 输入梯度 `dX = Wᵀ × dY` | K × M × N | `transpose-left` | `none` |
| 权重梯度 `dW = dY × Xᵀ` | M × N × K | `transpose-right` | `none` |

两种前向分别调用 [Linear](../../include/neuralforge/nn/linear.h) 的层接口。Metal 在一次派发中完成乘法、偏置和可选的 ReLU。CPU 依次执行相同运算，计时包含中间张量开销。两个梯度用例独立生成输入，计时前创建转置视图。这四项不包含偏置梯度、ReLU 反向或参数更新，不能相加估算训练时间。

`--kernel all` 对每个形状、布局和运算依次测量下表中的内核。`--backend both` 下同一项运算的各内核共用一行 CPU 结果。输入分别分配，所以不会测量只用于共享存储的入口。

| 内核 | 计算方式 | 每个线程组覆盖的输出 |
| --- | --- | --- |
| `naive` | 每线程 1 个元素 | 由管线执行宽度、线程数上限和矩阵行数决定 |
| `tiled` | 每线程 1 个元素，共享输入分块 | 16 × 16 |
| `register_tiled` | 每线程 2 行 × 2 列 | 32 × 32 |
| `register_tiled_4x4` | 每线程 4 行 × 4 列 | 64 × 64 |
| `simdgroup` | 4 个 SIMD-group 各计算 16 × 16 个元素 | 32 × 32 |

`auto` 使用[正式后端的选择规则](../components/storage.md#metal-矩阵运算)。在支持 SIMD-group 且管线容量足够的设备上，连续输入的普通乘法 `128×784×N` 的 N 依次取 32、64、128、256、512 时，预期内核依次为 `tiled`、`tiled`、`register_tiled`、`simdgroup`、`simdgroup`。对于同一层的 `--linear --kernel auto`，可按下表核对实际执行的 `kernel` 列。

| 前向形状 | bias | bias-relu | dX | dW |
| --- | --- | --- | --- | --- |
| 128×784×64 | `register_tiled` | `tiled` | `simdgroup` | `simdgroup` |
| 128×784×128 | `register_tiled` | `register_tiled` | `simdgroup` | `simdgroup` |
| 128×784×256 | `simdgroup` | `simdgroup` | `simdgroup` | `simdgroup` |

`tiled` 和两种寄存器分块内核需要 16 × 16 个线程，`simdgroup` 需要 128 个线程且管线执行宽度为 32。强制选择时会派发完整的线程组，边缘补零。管线创建失败或不满足执行条件会报错，避免将回退结果计入指定内核。

根据 [Apple Metal 特性表](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) 的 SIMD-scoped matrix multiply 要求，基准程序检查默认设备是否支持 Apple7 系列能力。未通过检查时，`--kernel all` 跳过 `simdgroup` 并继续测试其余内核，单独指定 `--kernel simdgroup` 则返回 77。

端到端计时使用 [`steady_clock`](../../benchmarks/benchmark.h)，包括输出分配、计算以及 Metal 的命令提交和等待，排除线程创建、输入准备、上传、结果读回、数值校验和结果析构。

- 默认 `latency` 测一次同步运算从调用到结果可用的时间。
- `--ops-per-sample 8` 启用 `throughput` 模式。两端都用相同输入连续执行 8 次独立乘法。CPU 在每次乘法内部按配置并行，Metal 默认在一次 `with_command_batch` 中编码整组并在退出时等待完成。每组总耗时除以 8 得到每次运算的摊销耗时，单位为 ms/op。
- 每组保留全部输出，单精度结果占用约 `4 × B × H × M × N × 每组次数` 字节（缺省轴取 1），另有输入和参考值。测量大矩阵时可减小每组次数。要评估算子融合和参数更新的影响，请同时测量 [MNIST 训练吞吐量](../components/mnist.md#比较训练吞吐量)。

- `mean_ms`、`median_ms`、`min_ms` 分别表示平均、中位和最短耗时。一次乘加计两次浮点运算，`GFLOP/s = 2 × B × H × M × K × N / (median_ms × 10⁶)`。批量模式中的一次运算覆盖全部矩阵，缺省轴取 1。偏置和激活计入耗时，吞吐量的分子统一使用矩阵乘法的运算量。双后端模式下，Metal 行的 `vs_cpu` 为同组 CPU 中位耗时除以 Metal 中位耗时。
- `kernel` 显示实际执行的 Metal 内核。[计时探针](../../src/backend/metal/matmul_probe.h) 在命令完成后读取 `GPUStartTime` 和 `GPUEndTime`，逐个相加得到每个样本的 GPU 执行时长。排除预热后取中位数，再按每个样本的运算次数均摊得到 `gpu_ms`。`gpu_gflops` 使用该时间计算吞吐量。若任一正式样本中有命令缺少有效时间戳，两项 GPU 统计均显示 `-`。CPU 行的这三列也显示 `-`。
- 固定种子 5489，各后端和布局使用相同的逻辑输入。左矩阵按 `1 / sqrt(K)` 缩放。每个形状独立计算双精度参考矩阵，按需逐行加上随机偏置并应用 ReLU，逐元素检查最后一组的所有输出。`max_abs` 为最大绝对误差。非有限值、形状错误或超出容差都会导致进程失败。
- 校验采用 `max(1e-5, float_epsilon × sqrt(K)) + 1e-5 × abs(reference)`。这是针对上述随机输入的经验门限，给超长点积留出累加误差。默认六组的绝对容差均为 `1e-5`。

启用测试后，`benchmark_test` 检查分组统计、预热和结果验证次数。[CPU 并行测试](../../tests/cpu_parallel_test.cpp) 检查实际并发、嵌套回退、引擎副本并发调用以及浮点累加顺序。小矩阵测试覆盖四种布局、分块边界和非法尺寸。同时开启 Metal 和基准时，[融合内核测试](../../tests/metal_matmul_fusion_test.cpp) 逐个强制选择可用内核，检查负步长偏置、NaN、无穷大和 ReLU 输出的正零。CTest 不设置速度门限。

### Metal 命令调度对比

比较同一个 Q × Kᵀ 工作负载的三种提交方式。以下命令的每次乘法都处理 2 个样本、每个样本 4 个头。每个计时样本执行 32 次这样的乘法，CPU 基准只测一遍，三个 Metal 模式共用相同的输入值和双精度参考结果。

```sh
./build-metal-release/benchmarks/matmul_benchmark --backend both --threads 8 --schedule all --profile --batch 2x4 --shape 128x64x128 --layout transpose-right --ops-per-sample 32 --ops-per-command 8 --warmup 20 --iterations 31
```

| `schedule` | 提交方式 | 每样本 `commits` | 每样本 `waits` |
| --- | --- | ---: | ---: |
| `sync` | 每编码 8 次就提交并等待，完成后再编码下一组 | 4 | 4 |
| `merged` | 把 32 次乘法合并到一个命令缓冲区 | 1 | 1 |
| `async` | 每编码 8 次就提交，继续编码下一组，最后统一等待 | 4 | 1 |

`--schedule all` 按上表顺序测量。使用 `--ops-per-sample 7 --ops-per-command 3` 时，`sync` 和 `async` 分别提交含 3、3、1 次乘法的命令，`merged` 仍只提交一次。探针逐样本校验运算次数、提交和等待次数。所有模式保留全部输出，最后一个计时样本的每个输出都会逐元素校验。

先对比 `sync` 与 `async` 的 `median_ms`，观察在相同提交次数下推迟等待的效果。再对比 `merged` 与 `async`，观察提前提交部分工作是否值得额外的命令开销。每个计时样本独立完成，没有跨样本流水线。调度选项只作用于基准程序。

若要观察在途上限对吞吐量的影响，保持每个样本 32 次乘法、每条命令 8 次乘法，将上限设为 2。

```bash
./build-metal-release/benchmarks/matmul_benchmark --backend both --threads 8 --schedule all --profile --batch 2x4 --shape 128x64x128 --layout transpose-right --max-in-flight 2 --warmup 20 --iterations 31
```

此时 `async` 在提交第 3、4 条命令前分别等待第 1、2 条，样本结束时等待第 4 条，并检查所有剩余命令的状态。结果应为 `commits=4`、`waits=3`。上限为 1 时，`async` 仍可在等待前编码下一条命令，`sync` 则在提交后立即等待。两者的等待次数相同，耗时可能不同。在途上限只约束命令缓冲区，基准仍保留样本的全部输出。

### Metal 分阶段计时

以下两条命令分别测量注意力的 Q × Kᵀ 和 P × V。每次调用处理 2 个样本、每个样本 4 个头，每个计时样本提交一次包含 8 次调用的命令缓冲区。

```sh
./build-metal-release/benchmarks/matmul_benchmark --backend both --threads 8 --profile --batch 2x4 --shape 128x64x128 --layout transpose-right --ops-per-sample 8 --iterations 15
./build-metal-release/benchmarks/matmul_benchmark --backend both --threads 8 --profile --batch 2x4 --shape 128x128x64 --ops-per-sample 8 --iterations 15
```

`profile mean_us/op` 行用微秒报告每次调用的**平均耗时**。所有阶段均排除预热，累计时间除以 `iterations × ops_per_sample`。命令调度对比中，`commit` 和 `wait` 分别累计样本内的所有提交和等待。用 `--ops-per-sample 1` 对照可观察分组对各项均摊开销的影响。

| 字段 | 计时范围 |
| --- | --- |
| `alloc` | 获取 Metal 输出缓冲区，包括缓存查找、新建资源及其持有对象 |
| `plan` | 选择内核、查询计算管线及回退。预热为 0 时可能包含首次编译 |
| `encode` | 按需创建命令缓冲区、创建编码器、绑定资源、编码派发，直到 `endEncoding` |
| `commit` | 调用 `commit` 到返回 |
| `wait` | 宿主在 `waitUntilCompleted` 上的等待时间 |
| `other` | 端到端时间扣除上述五项的余量，包括形状校验、张量封装、分组管理及计时本身的开销 |
| `total` | 端到端平均耗时，等于主表的 `mean_ms × 1000` |
| `gpu` | 每个样本内各命令缓冲区的 GPU 时长之和，按每次调用取平均值。主表 `gpu_ms` 使用中位数 |
| `gap` | 同批样本的 `total − gpu`。GPU 执行可能与宿主编码、提交或等待重叠。多条命令的时长之和排除了命令间的空闲时间，若执行区间重叠也会重复计入重叠部分。`gap` 不能直接视为同步开销 |

任一样本缺少有效 GPU 时间戳时，`gpu` 和 `gap` 显示 `-`，宿主计时仍然有效。分阶段计时会增加时钟读取开销，比较最终吞吐量时可去掉 `--profile` 再跑一遍。

`new_buffers` 和 `reused_buffers` 是当前结果行全部正式样本中成功新建和命中缓存的缓冲区**总次数**。分组测试保留每个输出到组结束，在计时外释放。上述命令预热后通常各复用 120 次。该计数只描述基准中的输出分配，训练时的临时张量生命周期不同。

### Metal 缓冲区复用

使用同一组输入，保持调度方式和在途上限不变，比较跨样本复用对分配耗时和吞吐量的影响。

```sh
./build-metal-release/benchmarks/matmul_benchmark --backend both --threads 8 --batch 2x4 --shape 128x64x128 --layout transpose-right --schedule async --ops-per-sample 64 --ops-per-command 8 --max-in-flight 4 --buffer-reuse both --profile --warmup 20 --iterations 31
```

每条 Metal 结果都从空缓存开始，预热计入缓存准备，排除在正式统计之外。`off` 保留样本内的缓存逻辑，样本结束后清空。`on` 允许下一样本复用已完成且没有外部持有者的缓冲区。`both` 对同一调度依次测量两种模式，CPU 行只测一次。显式设置此选项后，即使每个样本只有一次乘法，两种模式也都走批处理路径。

本例每个输出占 512 KiB，64 个输出正好达到[普通批处理缓存上限](../components/storage.md#metal-命令批处理)。预热充分且设备内存充足时，两行均应有 8 次提交、5 次等待。`off` 预计新建 1,984 次，`on` 预计复用 1,984 次。若将预热设为 0，`on` 的首个样本也需要新建 64 个缓冲区。先检查 `max_abs` 和分配计数，再对比 `alloc` 和 `median_ms`。宿主分配可与 GPU 执行重叠，端到端收益需要实测。

## 优化顺序

用 [MNIST 训练吞吐量对照](../components/mnist.md#比较训练吞吐量)测量端到端训练耗时。CPU 和 Metal 分别与各自改动前的 Release 版本比较，保持数据、种子、批大小和编译选项一致。对照两个后端时使用同一版程序，区分首次编译和预热后的计算开销。

[CPU 矩阵乘法测试](../../tests/cpu_engine_test.cpp)用独立的 `ops::matmul` 对照转置、反向切片、广播和不完整的分块。另用已知结果的消去运算验证多块累加顺序、单列输入和 `f16` 的累加精度。

1. 保留简单、可对照的正确实现，记录输入形状和元素类型。
2. 测量时间与分配，先定位重复复制、初始化或临时对象。
3. 根据瓶颈加入输出缓冲复用、缓存分块和向量化。
4. 计算量足够时再引入线程调度；GPU、混合精度和算子融合另行验证。

比较不同版本时保存基准输出首行中的构建类型、编译器、架构、种子和重复次数，另记硬件型号和额外编译选项。不要直接沿用参考项目的分块大小、并行阈值或速度数据。

默认不启用会改变 NaN、Inf 或浮点运算语义的激进选项。性能优化必须同时说明数值影响；没有测量依据时，不增加手写 SIMD、内存池或复杂模板策略。
