# MNIST 数据加载和训练

[训练示例](../../examples/mnist_training.cpp) 使用单精度浮点数和整数类别标签，支持 CPU 和 Metal。它从本地读取训练集和独立测试集。默认构建与单元测试都可以在没有真实 MNIST 文件时运行。

## 训练和评估

按[数据目录说明](../../datasets/mnist/README.md)准备四个文件后，在项目根目录执行以下命令。

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DNEURALFORGE_BUILD_EXAMPLES=ON
cmake --build build-release --target mnist_training --parallel
./build-release/mnist_training --backend cpu --data datasets/mnist --batch-size 64 --epochs 10
```

`--backend` 默认为 `cpu`。默认使用一个线程，可加 `--threads 4` 启用 [CPU 并行矩阵乘法](tensor.md#cpu-并行矩阵乘法)。线程数包含调用线程，与批大小及参数更新次数独立。在 macOS 上可单独构建 Metal 版本。以下命令用 GPU 训练一轮并保存权重，然后用 CPU 加载同一份权重进行评估。

```sh
cmake -S . -B build-metal-release -DCMAKE_BUILD_TYPE=Release -DNEURALFORGE_BUILD_EXAMPLES=ON \
    -DNEURALFORGE_ENABLE_METAL=ON -DNEURALFORGE_ENABLE_SAFETENSORS=ON
cmake --build build-metal-release --target mnist_training --parallel
./build-metal-release/mnist_training --backend metal --epochs 1 --save build-metal-release/mnist.safetensors
./build-metal-release/mnist_training --backend cpu --load build-metal-release/mnist.safetensors
```

加载时也可指定 `--backend metal`。如果构建时未启用 Metal 或系统没有可用设备，显式选择 Metal 会报错退出，不会自动切换到 CPU。

`--data` 默认使用当前工作目录下的 `datasets/mnist`。批大小和轮数必须是正整数。仅训练和评估时可在配置阶段传入 `-DNEURALFORGE_ENABLE_SAFETENSORS=OFF`，跳过 Safetensors 权重读写功能。

网络依次执行 `Linear(784, 128) → ReLU → Linear(128, 64) → ReLU → Linear(64, 10)`。最后一层输出原始得分，直接用于计算[交叉熵](cross-entropy-loss.md#批次训练接口)。SGD 学习率为 0.1，初始化种子为 42，跨轮次复用的打乱随机流种子为 5489。

训练时将得分梯度传给 [`model.backward_parameters`](sequential.md#训练与推理) 计算各层参数梯度，跳过首层的输入梯度。每批直接调用 `sgd.step(engine, param, gradient)` 更新参数，省去梯度清零和累加。

默认网络在 Metal 上执行一次非空前向时，两组 `Linear → ReLU` 和末层 `Linear` 各调用一次[融合内核](storage.md#metal-矩阵运算)，内核调度总数由 8 次降至 3 次。

与 [Linear 基准](../development/testing-and-performance.md#矩阵乘法基准) 对照时，首层训练前向对应 `bias-relu`。训练批次通过 `gather_columns` 得到连续输入，评估批次则直接使用转置后的切片视图。训练调用 `backward_parameters`，首层跳过输入梯度 `dX`，保留权重梯度 `dW` 和偏置梯度。批大小为 B 时，首层 `dW` 的矩阵乘法对应 `transpose-right` 的 `128×B×784`。

Metal 后端在 [`gpu.with_deferred_metrics`](storage.md#metal-延迟汇总) 的回调中完成一轮训练。每批调用 `loss.backward_deferred` 取得梯度，损失和正确数留在设备上，分组读回。引擎按每 4 条统计记录切分命令，每 16 条汇总一组，轮末处理余下批次。

默认批大小为 64，60,000 个训练样本分为 938 批。正常训练过程中没有额外的宿主读取，58 个完整组加上最后 10 批，共提交 235 次，分 59 组等待。这些次数按执行路径计算，实际[训练吞吐量](#比较训练吞吐量)需在设备上测量。

CPU 逐批调用 `loss.forward_backward` 和 [`accuracy.update(batch)`](classification-metrics.md#跨批次计算准确率)。两个后端的训练指标均来自各批更新前的预测。宿主按实际样本数对各批损失求加权平均值，并用总正确数除以总样本数计算准确率。

评估时固定模型参数，单独遍历测试集。每批只读回一张 [10 × 10 混淆矩阵](classification-metrics.md#读取混淆矩阵)，行是真实类别，列是预测类别。宿主逐项累加各批计数，再将主对角线之和除以测试样本数得到准确率。

以下是一次完整 CPU Release 运行的结果节选，省略了计时信息。具体数值会随工具链和随机数实现变化。

```text
MNIST train 60000  test 10000  batch size 64
epoch 1/10  train cross entropy 0.336203  accuracy 90.11%
epoch 10/10  train cross entropy 0.027934  accuracy 99.17%
test accuracy 97.78%  correct 9778/10000
```

## 比较训练吞吐量

评估一次优化时，分别记录 CPU 和 Metal 在改动前后的吞吐量。对照两个后端时使用同一个 Release 程序和同一份数据，先测默认批大小 64，再测 256 和 512。

```sh
for batch in 64 256 512; do
    for backend in cpu metal; do
        echo "backend=$backend batch=$batch"
        ./build-metal-release/mnist_training --backend "$backend" --batch-size "$batch" --epochs 4
    done
done
```

每轮输出耗时（秒）和吞吐量（`samples/s`）。计时包括打乱、取批、前向、训练指标、反向和参数更新，排除读盘和测试集评估。两个后端都用第一轮预热，取第 2 至 4 轮吞吐量的中位数。Metal 首轮还包含着色器编译和管线创建。

比较后端时保持批大小一致。增大批次会减少每轮参数更新次数，可能改变收敛速度，选择批大小时也要检查损失和测试准确率。

## 模型读写

```sh
./build-release/mnist_training --save build-release/mnist.safetensors
./build-release/mnist_training --load build-release/mnist.safetensors
```

用 `--save` 在训练完成后保存参数。用 `--load` 时，示例只读取测试集并运行推理，可以调整 `--batch-size`。这个模式不接受 `--epochs` 或 `--save`。

Safetensors 需要相同的网络结构。启用 `-DNEURALFORGE_ENABLE_ONNX=ON` 后，可将上面两个命令中的扩展名换成 `.onnx`，让文件同时保存网络和参数。自定义 ONNX 模型需兼容[顺序网络导入约定](serialization.md)，接收 784 个特征并输出 10 个类别得分。

## 在自己的程序中加载

```cpp
#include <neuralforge/data/mnist.h>
#include <neuralforge/engine/cpu_engine.h>

neuralforge::IOResult<neuralforge::TensorDataset<float, int>> load_training_data(const neuralforge::CpuEngine& cpu) {
    return neuralforge::load_mnist(cpu, "datasets/mnist", neuralforge::MnistSplit::train);
}
```

[`load_mnist<T>`](../../include/neuralforge/data/mnist.h) 默认使用 `float`，也可指定其他满足 `TrainingValue` 的类型。将 `MnistSplit::train` 换为 `MnistSplit::test` 可单独读取测试集。

只需要原始字节时，可直接调用 [`read_mnist_idx(directory, split)`](../../include/neuralforge/io/mnist_idx.h)。它在 IO 层校验文件，返回逐样本排列的图像字节和标签，无需创建引擎。`load_mnist` 再完成像素归一化、张量构造和转置。

- 输入形状为 `[784, N]`。每张 28 × 28 的图像按行展开，像素值除以 255。引擎按文件顺序生成 `[N, 784]` 张量，再创建转置视图。顺序分批共享存储，随机分批按列复制当前批次。
- 标签形状为 `[1, N]`，类型为 `int`，类别范围为 0 到 9。返回的 [TensorDataset](../architecture/data-layout.md#数据集与批次遍历) 持有输入与标签的存储，文件关闭后仍然可用。
- 支持非空子集。训练集最多 60,000 张，测试集最多 10,000 张。图像和标签文件必须具有相同的样本数。加载器在分配缓冲区前核对文件剩余字节数与头部声明的长度。
- 文件缺失或无法读取时返回 `io_error`。IDX 类型、维度、长度、样本数或标签非法时返回 `invalid_format`。引擎错误直接向调用方返回。

[离线测试](../../tests/mnist_test.cpp) 使用临时目录构造小型 IDX 文件，覆盖字节序、像素顺序、不同精度、打乱后配对、尾批和损坏输入。

开启 `BUILD_TESTING` 后，`mnist_training_cpu` 用小型 IDX 数据运行一轮训练。启用 Metal 时还会注册 `mnist_training_metal`。启用 Safetensors 后，每个已启用的后端还会通过 `mnist_reload_cpu` 或 `mnist_reload_metal` 加载并评估刚保存的权重。
