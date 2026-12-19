# NeuralForge.cpp

NeuralForge.cpp 是一个用 C++26 编写的纯头文件神经网络框架。你可以从一个四样本的 XOR 例子开始，跟踪每一层的前向计算、手写反向传播和 SGD 权重更新。

当前可用的计算后端是 CPU。模型通过 `Sequential` 组合 `Linear` 和 `ReLU`，由 `CpuEngine` 执行张量运算。GPU 后端还在设计中。

## 快速开始

需要 CMake 3.30 或更高版本、支持 C++26 模式的编译器，以及提供 `std::expected` 的标准库。XOR 示例自带训练数据，无需下载数据集。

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

可以运行 `./build/xor_training 42` 比较不同初始化的效果。更换种子后，相同步数下的分类结果可能不同。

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
| 张量形状、广播和梯度 | [数据布局](docs/architecture/data-layout.md) |
| He、Xavier 初始化与随机数复现 | [参数初始化](docs/components/initializer.md) |
| 计算引擎、网络层与模型的职责 | [架构分层](docs/architecture/overview.md) |
| 更多组件、开发规范和测试方法 | [开发文档索引](docs/README.md) |
