# Sequential 与 XOR 训练

[`Sequential<T>`](../../include/neuralforge/model/sequential.h) 按传入顺序组合 [Linear](../../include/neuralforge/nn/linear.h)、[ReLU](../../include/neuralforge/nn/relu.h) 和 [Softmax](softmax.md)。每层的输出是下一层的输入，反向传播沿相反方向执行。

## 创建模型

下例构造 [XOR 示例](../../examples/xor_training.cpp) 使用的网络。两个全连接层直接复合仍是仿射变换。中间的 ReLU 让不同输入激活不同的隐藏单元，模型因此能学习 XOR。

```cpp
#include <random>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/relu.h>

using namespace neuralforge;

EngineResult<Sequential<double>> make_xor(const CpuEngine& cpu) {
    std::mt19937_64 rng{5489};
    return Sequential<double>::create(
        cpu, rng, LinearSpec{2, 4}, ReLU<double>{}, LinearSpec{4, 1});
}
```

也可以省略 `rng`，调用 `Sequential<double>::create(cpu, LinearSpec{2, 4}, ReLU<double>{}, LinearSpec{4, 1})` 使用线程默认随机流。

- `LinearSpec{in, out}` 的两个宽度都必须为正。下一层是 ReLU 时权重用 `HeNormal{}`，其余情况用 `XavierUniform{}`。偏置均为零。分布与随机流见[参数初始化](initializer.md)。
- 可将任何 `LinearSpec` 换成已创建的 `Linear<T>`。例如先用 `Linear<T>::create(cpu, w, b)` 绑定已有张量，检查结果后将该层传给模型。权重的两个维度都须为正，输入的批大小可以为零。模型共享这组参数的存储，保留原值。
- 模型至少需要一层。创建时先检查已有层的上下文和层间连接，再初始化新层。可以连续放置多个 Linear。相邻两个 Linear 的输出和输入宽度须匹配，即使中间有 ReLU 或 Softmax 也一样。只含激活层的模型也合法，参数列表为空。

## 运行时构建

`Sequential<T>::from_layers(engine, layers)` 接受 `std::span<const Sequential<T>::Layer>`。每个元素是一个已经构造好的 Linear、ReLU 或 Softmax。模型验证引擎和层间尺寸，复制层对象并共享已有参数，不消耗初始化随机数。ONNX 导入按图中顺序构建这一层序列。

`model.layers()` 返回只读层视图。最后一个共享该网络的模型销毁时，视图失效。移动后的源模型返回空视图。

## 训练与推理

所有操作都返回 [`EngineResult`](../../include/neuralforge/engine/engine_result.h)。使用 CPU 的程序需显式包含 `<neuralforge/engine/cpu_engine.h>`。下表使用检查成功后取出的值。

| 调用 | 成功时的结果 |
| --- | --- |
| `model.make_parameters(cpu)` | `params` 共享模型的参数值，每次调用分配独立的零梯度 |
| `model.parameter_values(cpu)` | 按相同顺序返回共享参数值的 Tensor 句柄，保留原布局，供[权重保存与加载](serialization.md)使用 |
| `model.forward(cpu, x)` | 推理输出张量 |
| `model.forward_train(cpu, x)` | `pass.output` 为预测，`pass` 同时保存本批次反向所需的张量 |
| `model.backward(cpu, pass, dy)` | `g.dx` 为输入梯度，`g.dparams` 为本次参数梯度，`dy` 与预测同形 |
| `model.backward_parameters(cpu, pass, dy)` | 只返回与 `g.dparams` 顺序相同的参数梯度列表，跳过首个 Linear 的输入梯度和更早的激活层反传 |

`Linear::make_parameters` 和 `Sequential::make_parameters` 要求同一组参数的值连续且互不重叠。同一存储中的相邻切片可以分别训练。两个位置共享部分或全部元素时，单独执行 SGD 会重复更新共享元素，所以绑定返回 `overlapping_write`。推理和 `parameter_values` 仍支持共享权重。

`forward_train` 的成功结果是只能移动的 `SequentialTrainingPass<T>`，`backward` 的成功结果是 `SequentialGradients<T>`。也可以继续使用 `Sequential<T>::TrainingPass` 和 `Sequential<T>::Gradients` 这两个别名。

引擎支持[融合原语](storage.md#metal-矩阵运算)时，`Sequential` 可用 `Linear::forward_relu` 一次计算相邻的 Linear 和 ReLU。训练时，隐藏层的 ReLU 输出保留正值和 NaN 的位置，既作下一层输入，也用于反向传播。若 ReLU 是末层，训练时分开执行两层，保证改写 `pass.output` 不影响反向缓存。推理时末层也可融合。融合保持 `model.layers()` 的层序列、参数顺序和梯度公式不变。

把训练缓存移动到另一对象后，只有目标对象可用于反向传播。对缓存自身做移动赋值会保留原值。即使模型只包含激活层，`make_parameters` 也要求引擎有效，否则返回 `invalid_engine`。

**参数和梯度都按前向顺序排列。** 每个 Linear 依次贡献权重和偏置，ReLU 和 Softmax 不占参数位置。XOR 模型的 `params` 顺序为 `[W₁, b₁, W₂, b₂]`，对应的 `g.dparams` 为 `[dW₁, db₁, dW₂, db₂]`。训练前创建一次 `params`，按需选择 [SGD](../../include/neuralforge/optim/sgd.h) 的更新方式。

- 每批更新一次时，将 `backward_parameters` 返回的列表记为 `grads`，逐个调用 `sgd.step(cpu, params[i], grads[i])`。`params[i].grad()` 保持原值。
- 累积多个批次时，先调用 `params[i].zero_grad(cpu)`，每批反向后调用 `params[i].accumulate_grad(cpu, g.dparams[i])`，全部完成后调用 `sgd.step(cpu, params[i])`。

**每次训练前向持有独立缓存。** 只有原模型及其共享副本可使用对应的 `pass` 反传。重新创建的同形模型不能使用这份缓存。缓存共享输入存储，在相关反向都结束前，调用方须保持输入和参数值不变。若要提前覆写输入缓冲，可先用 `cpu.clone(x)` 制作独立副本，再将副本交给训练前向。

## XOR 的前向与反向

每列一个样本。示例有 `I = 2` 个输入特征、`H = 4` 个隐藏单元和 `O = 1` 个线性输出。`B` 是当前批次的实际样本数，默认一次使用全部四个样本。训练时，[MSELoss](../../include/neuralforge/nn/mse_loss.h) 直接比较输出与标签。评估时才用 0.5 划分类别，输出可以小于 0 或大于 1。

```text
X [I,B] → Linear₁ → Z [H,B] → ReLU → A [H,B] → Linear₂ → P [O,B]
  dX    ←           dZ      ←        dA      ←           dP
```

| 运算 | 前向 | 反向 |
| --- | --- | --- |
| 第一层 | Z = W₁X + b₁ | dX = W₁ᵀdZ，dW₁ = dZ Xᵀ，db₁ 是 dZ 的每行之和 |
| 激活 | A = max(0, Z) | Z > 0 时透传 dA，Z ≤ 0 时取正零，Z 为 NaN 时传播 NaN |
| 第二层 | P = W₂A + b₂ | dA = W₂ᵀdP，dW₂ = dP Aᵀ，db₂ 是 dP 的每行之和 |
| 示例的损失 | L = Σ(P − Y)² / (O × B) | dP = 2(P − Y) / (O × B) |

`W₁[H,I]`、`b₁[H,1]`、`W₂[O,H]`、`b₂[O,1]` 共包含 `H × I + H + O × H + O = 17` 个标量。第二层用 A 计算 dW₂，ReLU 用 Z 选择梯度，第一层用 X 计算 dW₁。损失已按全部输出元素平均，模型和优化器不再除以批大小。空批次保留矩阵形状，参数梯度为零。MSE 对空输入返回 `empty_reduction`。

## 手算第一次更新

示例按 `00、01、10、11` 排列输入列，四个标签为 `[0, 1, 1, 0]`。用[初始化器](initializer.md)和种子 `5489` 生成权重。下表保留部分小数位。

```text
P            [0,  0.039080, -0.405450, -0.135447]
dP           [0, -0.480460, -0.702725, -0.067724]
Z 第一行     [0,  1.758186, -0.005306,  1.752880]
dZ 第一行    [0, -0.021730,  0,        -0.003063]
```

四个预测的初始 MSE 约为 `0.72925`。第二层连接第一个隐藏单元的权重约为 0.045227，所以 dA 第一行约为 0.045227 × dP。第一列的 Z 为零，第三列为负，这两处的 dZ 取 0。将 dZ 第一行与 X 第一行 `[0, 0, 1, 1]` 做点积，得到 `dW₁[0,0] ≈ -0.003062924`。学习率为 0.25，第一次更新得到 `-0.005306343 − 0.25 × (−0.003062924) ≈ -0.004540612`。

这个梯度对应 `g.dparams[0]` 的第一个元素。更新共享参数后，下一次前向会直接读取新值。上述手算结果适用于默认的全批量训练。

## 小批量训练

训练命令为 `xor_training [seed [batch_size]] [--shuffle shuffle_seed] [--save file]`。另有独立的推理命令 `xor_training --load file`，会跳过训练并评估已保存的参数。使用 `.safetensors` 读写权重，启用 ONNX 后可用 `.onnx` 读写网络结构和权重。详见[文件格式和运行方法](serialization.md)。

[TensorDataset](../architecture/data-layout.md#数据集与批次遍历) 将输入和标签配对。默认每轮调用一次 `for_each_batch` 顺序分批。传入 `--shuffle` 和种子后，每轮调用一次 [`for_each_shuffled_batch`](../architecture/data-layout.md#随机分批)。权重初始化和样本打乱各用一个独立的随机数生成器。

训练固定为 200 轮，每批执行一次 SGD 更新。日志中的 `step` 记录更新次数，MSE 用同一组参数在整个数据集上评估。下表记录顺序分批的结果。

| 批大小 | 每轮的批次 | 更新次数 | 种子 5489 下的 CPU 实测正确数 |
| --- | --- | ---: | ---: |
| 4（默认） | 4 | 200 | 4/4 |
| 2 | 2 + 2 | 400 | 4/4 |
| 3 | 3 + 1 | 400 | 3/4 |

批大小为 3 时，尾批单独更新一次，其 MSE 梯度按该批实际输出元素数计算。即使参数更新次数相同，不同的样本分组也会改变训练结果。

## 运行与验证

在项目根目录用 C++26 工具链构建。独立头文件检查包含 `model/sequential.h`。

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --target neuralforge_header_check sequential_test initialized_layers_test batch_test tensor_dataset_test shuffle_test xor_training
ctest --test-dir build -R '^(sequential_test|initialized_layers_test|batch_test|tensor_dataset_test|shuffle_test|xor_training.*)$' --output-on-failure
./build/xor_training
./build/xor_training 42
./build/xor_training 5489 2
./build/xor_training 5489 3
./build/xor_training 5489 2 --shuffle 42
```

[模型测试](../../tests/sequential_test.cpp) 验证前向、反向、梯度顺序和缓存归属。[初始化测试](../../tests/initialized_layers_test.cpp) 验证参数形状、随机流重放及更新后的共享值。

所有训练配置都会核对更新次数和最终损失的有限性。初始化种子为 `5489` 时，示例还会核对初始 MSE。使用该种子且按顺序训练时，全批量模式会检查首个权重的梯度和首次更新，全批量和每批两个样本这两种配置都要求最终 MSE 小于 `1e-8` 且四个样本全部分类正确。[随机分批测试](../../tests/shuffle_test.cpp) 独立验证各轮顺序、输入与标签配对、尾批和错误传播。
