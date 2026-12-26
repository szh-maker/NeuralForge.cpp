# MNIST 数据加载和训练

[训练示例](../../examples/mnist_training.cpp) 使用 CPU、单精度浮点数和整数类别标签。它从本地读取训练集和独立测试集。默认构建与单元测试都可以在没有真实 MNIST 文件时运行。

## 训练和评估

按[数据目录说明](../../datasets/mnist/README.md)准备四个文件后，在项目根目录执行以下命令。

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DNEURALFORGE_BUILD_EXAMPLES=ON
cmake --build build-release --target mnist_training --parallel
./build-release/mnist_training --data datasets/mnist --batch-size 64 --epochs 10
```

`--data` 默认使用当前工作目录下的 `datasets/mnist`。批大小和轮数必须是正整数。仅训练和评估时可在配置阶段传入 `-DNEURALFORGE_ENABLE_SAFETENSORS=OFF`，跳过 Safetensors 权重读写功能。

网络依次执行 `Linear(784, 128) → ReLU → Linear(128, 64) → ReLU → Linear(64, 10)`。最后一层的原始得分直接传给 [CrossEntropyLoss](cross-entropy-loss.md)。SGD 学习率为 0.1，初始化种子为 42，跨轮次复用的打乱随机流种子为 5489。

每轮显示的训练指标来自各批更新前的预测。每批平均损失按实际样本数加权，包含最后一个不足整批的批次。所有轮次结束后，示例固定模型参数，单独遍历测试集，输出准确率和 [10 × 10 混淆矩阵](classification-metrics.md)，行是真实类别，列是预测类别。

一次完整 CPU Release 运行的输出节选如下，具体数值会随工具链和随机数实现变化。

```text
MNIST train 60000  test 10000  batch size 64
epoch 1/10  train cross entropy 0.336203  accuracy 90.11%
epoch 10/10  train cross entropy 0.027934  accuracy 99.17%
test accuracy 97.78%  correct 9778/10000
```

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
