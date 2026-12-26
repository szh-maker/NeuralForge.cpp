# 参数初始化

[Linear](../../include/neuralforge/nn/linear.h) 和 [Sequential](sequential.md) 可以按特征数创建。层先分配权重和偏置。训练时调用一次 `make_parameters`，为每个参数分配独立的零梯度。只做推理时可以省略这一步。

## 按尺寸创建模型

下例创建一个 `2 → 4 → 1` 网络。第一层权重采用 He 正态分布，输出层权重采用 Xavier 均匀分布，两层偏置都为零。完整训练循环见 [XOR 示例](../../examples/xor_training.cpp)。

```cpp
#include <cstddef>
#include <cstdio>
#include <random>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/relu.h>

int main() {
    using namespace neuralforge;
    auto engine = CpuEngine::create();
    if (!engine) {
        return 1;
    }
    const auto& cpu = *engine;
    std::mt19937_64 rng{5489};
    auto model = Sequential<float>::create(
        cpu, rng, LinearSpec{2, 4}, ReLU<float>{}, LinearSpec{4, 1});
    if (!model) {
        return 1;
    }
    auto params = model->make_parameters(cpu);
    if (!params) {
        return 1;
    }
    std::size_t count = 0;
    for (const auto& param : *params) {
        count += param.value().layout().shape().numel();
    }
    std::printf("%zu parameters\n", count);  // 17
}
```

单独创建全连接层时，可以选择下列任一形式。每个接口都返回 `EngineResult`，使用前要检查结果。

```cpp
auto hidden = Linear<float>::create(cpu, 2, 4);
auto seeded = Linear<float>::create(cpu, 2, 4, rng);
auto output = Linear<float>::create(cpu, 4, 1, XavierUniform{}, Zeros{}, rng);
```

单独按尺寸创建的 `Linear` 默认使用 `HeNormal{}` 和 `Zeros{}`。`Sequential` 对每个 `LinearSpec{in, out}` 根据紧接着的层选择权重策略。下一层是 ReLU 时用 `HeNormal{}`，其余情况包括末层和连续的全连接层都用 `XavierUniform{}`。偏置均为零，输入与输出特征数均须为正。

要指定某一层的初始化策略，可以把创建好的 `Linear<T>` 传给 `Sequential<T>::create`，替换对应位置的 `LinearSpec`。已有权重和偏置时，先用 `Linear<T>::create(cpu, weight, bias)` 绑定张量。模型复用这些层的存储，保留已有值。

## 分布与形状

[initializer.h](../../include/neuralforge/nn/initializer.h) 定义了以下策略。权重布局为 `[fan_out, fan_in]`，即每行连接一个输出单元，每列对应一个输入特征。记 `I = fan_in`，`O = fan_out`。

| 策略 | 初始化规则 |
| --- | --- |
| `Zeros{}`、`Ones{}` | 全零或全一 |
| `Uniform{low, high}` | 均匀分布，默认区间为 [0, 1) |
| `Normal{mean, stddev}` | 正态分布，默认均值 0，标准差 1 |
| `HeNormal{}` | 均值 0，标准差 √(2 / I) |
| `HeUniform{}` | 关于零对称，界限为 ±√(6 / I) |
| `XavierNormal{}` | 均值 0，标准差 √(2 / (I + O)) |
| `XavierUniform{}` | 关于零对称，界限为 ±√(6 / (I + O)) |

He 和 Xavier 要求非空二维矩阵。前者常用于后接 ReLU 的层，后者同时考虑输入和输出宽度。以 `Linear(2, 4)` 为例，权重形状为 `[4, 2]`，He 正态的标准差为 1。用零偏置时，随机权重使隐藏单元从不同的方向开始学习。

## 存储和梯度

- `initialize<T>(engine, shape, policy, rng)` 创建独立的连续张量。非零策略通过 [generate](tensor.md) 直接写入新建存储。传入 `GpuEngine` 时，同一个宿主生成器按相同顺序取样，结果直接写入 Metal 共享缓冲区。
- `Parameter<T>::initialize(cpu, shape, policy, rng)` 同时创建参数值和零梯度。[Parameter::from_matrix](../../include/neuralforge/nn/parameter.h) 共享已有连续矩阵的值，并创建新梯度。
- `layer.make_parameters(cpu)` 返回权重和偏置两个参数。`model.make_parameters(cpu)` 按前向顺序为每个 Linear 收集权重和偏置，跳过 ReLU。上例得到 `W1, b1, W2, b2` 四个参数张量，共 17 个标量。每次调用都会分配新梯度，通常将结果保存在训练循环外。复制已创建的 Parameter 会共享值和梯度。
- 模型的 `backward` 返回当次梯度。训练循环调用 `params[i].accumulate_grad(cpu, g.dparams[i])`，完成整次反向后再调用 SGD。更新共享的参数值会立即影响下一次前向计算。

## 随机流和复现

各层按顺序使用传入的 `std::mt19937_64&`。用相同种子新建生成器并保持调用顺序相同，即可在相同环境下复现实验。省略生成器时，每个线程使用自己的默认生成器，初始种子都为 5489。若并行创建多个独立模型，请为它们分配不同的显式种子。

实现取随机数的高 53 位生成均匀样本，通过 Box–Muller 变换成对产生正态样本。单个张量用完后丢弃剩余的备用样本。常量和空张量不消耗随机数。分布计算采用 double，写入 f16 时经 float 舍入。目标精度的舍入可能让样本等于区间上界。不同平台数学函数的浮点末位可能不同。

非法区间、非有限分布参数、非正标准差或样本超出目标类型的有限范围返回 `invalid_argument`。不兼容的权重形状返回 `shape_mismatch`。绑定非连续矩阵作为可更新参数返回 `unsupported_layout`。初始化中途失败时，之前已消耗的随机数不会回退。

## 验证

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --target initializer_test initialized_layers_test xor_training
ctest --test-dir build -R '^(initializer_test|initialized_layers_test|xor_training)$' --output-on-failure
./build/xor_training
./build/xor_training 42
```

[分布测试](../../tests/initializer_test.cpp) 在非方阵上检查均值、方差、取值范围和随机流重放。[层测试](../../tests/initialized_layers_test.cpp) 检查形状、梯度独立性和原地更新。[XOR 训练](sequential.md) 对比了两个种子在相同训练步数下的结果。
