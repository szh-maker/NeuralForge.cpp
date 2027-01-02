# GPT

[`GPT<T>`](../../include/neuralforge/model/gpt.h) 把一批词 ID 转成每个位置的下一词得分。每个样本的注意力只看当前位置和之前的词。CPU 支持 `f16`、`float` 和 `double`，Metal 支持 `float`。

```text
词 ID [B,T] → 词嵌入   [B,T,C] ─┐
                                + → L 个因果块 → LayerNorm → LMHead → 原始得分 [B,T,V]
位置 0…T-1 → 位置嵌入 [B,T,C] ─┘
```

## 配置与初始化

[`GPTConfig`](../../include/neuralforge/model/gpt_config.h) 只包含模型结构。调用 `GPT<float>::create(engine, config, rng)` 时，模型先校验配置，再依次初始化两张嵌入表、各个 [TransformerBlock](transformer-block.md)、最后的 [LayerNorm](layer-norm.md) 和 [LMHead](lm-head.md)。每个块独立初始化。复制模型会共享已有参数。

| 字段 | 含义与约束 |
| --- | --- |
| `vocab_size` | 词表行数 V，词 ID 范围为 `[0,V)` |
| `block_size` | 可学习位置表的行数 S，输入长度满足 `1 ≤ T ≤ S` |
| `num_layers` | 因果块数量 L |
| `num_heads` | 注意力头数 H |
| `embed_dim` | 特征宽度 C，必须能被 H 整除 |
| `hidden_dim` | 前馈隐藏宽度 D，默认值 0 会展开成 `4C` |
| `tie_weights` | 默认为 `true`，词嵌入和输出投影共享一张 `[V,C]` 表 |

前五项均须为正。创建后可通过 `config()` 读取实际配置。`parameter_count()` 返回独立的可训练标量数。共享词表时，参数总数为 `(V + S) × C + L × (4C² + 2CD + 9C + D) + 2C`。使用独立投影时再加 `V × C`。

## 用文本文件训练

[`gpt_training`](../../examples/gpt_training.cpp) 从本地文件训练 `GPT<float>`。从项目根目录运行，下面的命令沿用已有的 `build-metal-release` 构建目录。CPU 构建也可以使用同一程序，替换成自己的构建路径即可。

```sh
cmake --build build-metal-release --target gpt_training -j 8
./build-metal-release/gpt_training --data README.md --threads 4 --epochs 3
```

按[数据说明](../../datasets/tiny-shakespeare/README.md)准备语料后，可以用相同配置比较 CPU 和 Metal。

```sh
./build-metal-release/gpt_training --backend cpu --threads 8 --epochs 3
./build-metal-release/gpt_training --backend metal --epochs 3
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--data` | `datasets/tiny-shakespeare/input.txt` | [按原始字节读取](../../include/neuralforge/io/text.h)，保留换行和内嵌零字节 |
| `--backend` | `cpu` | `metal` 需要构建时开启 `NEURALFORGE_ENABLE_METAL` 和可用设备 |
| `--threads` | 1 | 仅 CPU 可指定 |
| `--epochs` | 1 | 完整遍历训练集的轮数 |
| `--batch-size` | 8 | 每批最多包含的窗口数 |
| `--block-size` | 64 | 每个窗口预测的字节数 T，同时决定位置表长度 |
| `--layers`、`--heads`、`--embed-dim` | 2、4、64 | 嵌入宽度须能被头数整除，前馈层隐藏宽度为嵌入宽度的四倍 |
| `--learning-rate` | 0.001 | AdamW 使用的正有限学习率 |
| `--seed` | 5489 | 用同一种子分别初始化模型和窗口乱序的随机数生成器，允许 0 |

程序用 [ByteTokenizer 和 LanguageModelDataset](language-model-dataset.md) 将末尾 10% 的字节留作验证集，验证长度向上取整。两段都需要至少 T+1 个字节。每段从头开始，按步长 T 生成完整窗口，训练时每轮打乱窗口顺序，验证时按原顺序遍历。未满一批的完整窗口仍参与计算。长度为 N 的分段实际预测 `floor((N-1)/T)*T` 个位置。

词表固定为 256 项，输入嵌入与输出投影共享权重。训练和续训都使用 AdamW 的 `step(engine, gradients)` 直接消费本批梯度，省去常驻的累计梯度。程序请求多参数融合，每个训练批次更新一次，所有参数都使用默认权重衰减。每轮结束后用当前权重执行验证前向。默认不写入权重文件。

- `step` 是累计更新次数，`train tokens` 和 `val tokens` 是当轮参与损失计算的位置数。
- `train loss` 汇总各批更新前的交叉熵，`val loss` 衡量轮末模型在留出文本上的交叉熵。两者均按实际预测的字节数加权，以自然对数计算。
- `tokens/s` 只统计训练部分，含窗口乱序、组批、前反向、参数更新及后端等待。首次运行可能包含 Metal 管线创建时间。

## 保存模型与独立推理

默认启用的 Safetensors 适配器支持把结构和训练好的权重写在同一个文件中。以下命令先用 Metal 训练并保存，再启动新进程从文件加载。两次使用同一提示词和采样种子，便于核对结果。

```sh
./build-metal-release/gpt_training --backend metal --data README.md --epochs 3 --save build-metal-release/gpt.safetensors --prompt "NeuralForge" --temperature 0.8 --top-k 20 --sample-seed 42
./build-metal-release/gpt_training --backend metal --load build-metal-release/gpt.safetensors --prompt "NeuralForge" --temperature 0.8 --top-k 20 --sample-seed 42
```

也可以在 CPU 上读取同一文件，更换提示词或采样方式。

```sh
./build-metal-release/gpt_training --backend cpu --threads 4 --load build-metal-release/gpt.safetensors --prompt "GPT" --temperature 0 --max-new-tokens 32
```

- `--save` 在最后一次验证后执行，成功写入后替换同名文件。训练时可以省略提示词。
- `--load` 需要非空的 `--prompt`，直接使用文件中的结构，不读语料，不创建 AdamW。不要同时传入 `--save`、`--data`、训练选项或模型尺寸。此时 `--seed` 只提供默认采样种子。
- 示例使用 F32 权重和 256 项字节词表。[文件格式与库接口](serialization.md#gpt-模型文件)支持恢复共享或独立的输出投影。文件不含优化器状态、训练进度或随机状态，无法从上一次更新精确续训。
- 关闭 `NEURALFORGE_ENABLE_SAFETENSORS` 后，训练和训练后的直接生成仍可用，模型读写与断点续训会关闭。

## 断点续训

`--checkpoint` 在每轮训练和验证成功后保存一次[训练断点](serialization.md#gpt-训练断点)。例如先用 Metal 训练 3 轮，退出程序后再训练 3 轮，并导出推理模型。

```sh
./build-metal-release/gpt_training --backend metal --data README.md --epochs 3 --checkpoint build-metal-release/train.safetensors
./build-metal-release/gpt_training --backend metal --data README.md --resume build-metal-release/train.safetensors --epochs 3 --checkpoint build-metal-release/train.safetensors --save build-metal-release/gpt-6.safetensors
./build-metal-release/gpt_training --backend metal --load build-metal-release/gpt-6.safetensors --prompt "NeuralForge" --temperature 0.8 --top-k 20 --sample-seed 42
```

- `--resume` 从最后一个完整轮次恢复。`--epochs` 指本次追加的轮数，默认追加 1 轮。上面的第二条命令从 `epoch 4/6` 开始，AdamW 步数继续累加。若在一轮中途退出，该轮需要重跑。
- 模型尺寸、批大小、学习率、初始化种子和洗牌状态从断点恢复。续训时省略 `--layers`、`--heads`、`--embed-dim`、`--block-size`、`--batch-size`、`--learning-rate` 和 `--seed`。可以指定 `--backend`、CPU 的 `--threads`，也可以用 `--sample-seed` 控制训练结束后的续写。
- `--data` 仍按训练时的规则选择文本。可以移动语料，内容须保持一致。程序核对原始字节的 64 位 FNV-1a 指纹和训练窗口数，换行或验证集变化也会影响指纹。用 README 做实验时，续训前请保留相同版本。
- 只有显式传入 `--checkpoint` 才写断点。可与 `--resume` 指向同一文件以保留最新进度，也可以换一个路径保留旧断点。推理模型 `--save` 需要单独的路径。每轮耗时和吞吐量不计验证与写盘。

同一后端、同一标准库和确定性计算条件下，可以用[跨进程回归测试](../../tests/gpt_resume_test.cmake)验证连续 6 轮与分两次各 3 轮的结果。测试比较每轮损失、完整断点及推理模型文件。切换后端可能改变浮点归约顺序，跨标准库时随机引擎状态格式或洗牌算法也可能不同。

```sh
ctest --test-dir build-metal-release -R '^(gpt_resume_cpu|gpt_checkpoint_test|metal_gpt_checkpoint_test)$' --output-on-failure
```

## 自回归生成

指定非空的 `--prompt` 后，程序使用训练好或从文件加载的模型续写一条序列。省略 `--load` 和 `--resume` 时从初始化开始训练。

提示可以写成 `--prompt TEXT` 或 `--prompt=TEXT`，每次运行只能指定一次。若文本以 `--` 开头，请用等号形式，例如 `--prompt="-- 这是 SQL 注释"`。

```sh
./build-metal-release/gpt_training --backend metal --data README.md --epochs 3 --prompt "NeuralForge" --max-new-tokens 64 --temperature 0.8 --top-k 20 --sample-seed 42
```

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--prompt` | 无 | 按字节编码提示文本，打印结果时保留整个提示 |
| `--max-new-tokens` | 64 | 新增的字节数，设为 0 只回显提示 |
| `--temperature` | 1 | 0 表示贪心，正数越小越偏向高分项，必须有限 |
| `--top-k` | 0 | 0 使用整个词表，1 表示贪心，2 到 256 保留得分最高的 K 项 |
| `--sample-seed` | 与 `--seed` 同值 | 独立地控制采样随机流，不影响模型初始化和窗口乱序 |

[`generate`](../../include/neuralforge/inference/generation.h) 接收单条 ID 序列，返回原始提示和续写 ID。每一步取最后 `min(当前长度, block_size)` 个 ID，将位置从 0 重新编号，调用 `GPT::forward_last` 并采出一个新 ID。模型仍会重算当前窗口的 Transformer 块，尚未使用 KV 缓存。张量前向可在 CPU 或 Metal 上执行，每步只把最后一个位置的 V 个得分读到宿主端。

提示中的所有 ID 都要在词表范围内，包括窗口外的部分。Metal 生成新 ID 时会自行开启命令批次。请在 `with_command_batch` 和 `with_deferred_metrics` 之外调用 `generate`，嵌套调用会返回 `invalid_argument`。

[`sample_token`](../../include/neuralforge/inference/sampling.h) 接受一行未归一化得分。贪心和 Top-K 截断遇到并列分数时优先选择较小的 ID。随机模式在候选集合中以 `exp((得分 - 最高分) / 温度)` 为权重抽样。负无穷表示屏蔽，NaN、正无穷和全被屏蔽的输入会报错。贪心不会消耗随机数，生成失败时保留调用方的随机状态。

命令行会转义控制符和无效的 UTF-8 字节。一个 token 对应一个字节，生成长度与可见字符数可能不同。用很少的文本训练几轮只适合验证流程，输出可能含有零散字符。

在启用测试的构建中，可以用重复的 `abcdefgh` 语料做一次短验证。窗口长度 7 与重复周期 8 错开，让模型看到不同起点。下面的 CPU 命令从 `abc` 开始生成 24 个字节，回归测试检查完整结果 `abcdefghabcdefghabcdefghabc`。

```sh
./build-metal-release/gpt_training --data build-metal-release/gpt_fixture/input.txt --block-size 7 --batch-size 4 --layers 1 --heads 2 --embed-dim 16 --epochs 30 --learning-rate 0.01 --prompt abc --temperature 0 --max-new-tokens 24
```

## 下一词训练

先将每个样本的输入和目标错开一个位置，再按样本顺序展平目标。比如两个样本分别为 `[0,1,2,4]` 和 `[2,1,3,0]`，输入为 `[[0,1,2],[2,1,3]]`，目标为 `[[1,2,4,1,3,0]]`。每个样本的位置都从 0 开始。

下面的 CPU 示例将一行文本按字节编码成 13 个 token，用[语言模型数据集](language-model-dataset.md)生成 3 个长度为 4 的窗口。示例用 [AdamW](adamw.md) 在同一批上训练 10 步，打印每次更新前的损失。

```cpp
#include <cstdio>
#include <random>
#include <utility>

#include <neuralforge/data/byte_tokenizer.h>
#include <neuralforge/data/language_model_dataset.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/model/gpt_config.h>
#include <neuralforge/nn/cross_entropy_loss.h>
#include <neuralforge/optim/adamw.h>

int main() {
    using namespace neuralforge;
    auto cpu = CpuEngine::create();
    auto tokens = ByteTokenizer::encode("hello world!\n");
    if (!cpu || !tokens) {
        return 1;
    }
    const auto data = LanguageModelDataset::create(std::move(*tokens), 4, 4);
    if (!data) {
        return 1;
    }
    const auto samples = data->batch(*cpu, 0, data->size());
    std::mt19937_64 rng{19};
    GPTConfig config{.vocab_size = ByteTokenizer::vocab_size, .block_size = data->block_size(),
                     .num_layers = 2, .num_heads = 2, .embed_dim = 16};
    auto model = GPT<float>::create(*cpu, config, rng);
    if (!model || !samples) {
        return 1;
    }
    auto values = model->parameter_values(*cpu);
    if (!values) {
        return 1;
    }
    auto optimizer = AdamW<float>::create_direct(*cpu, *values, {.learning_rate = 0.003});
    if (!optimizer) {
        return 1;
    }
    const CrossEntropyLoss<float> loss;
    for (int step = 1; step <= 10; ++step) {
        auto pass = model->forward_train(*cpu, samples->inputs);
        if (!pass) {
            return 1;
        }
        auto scores = model->logits_view(*cpu, pass->output);
        if (!scores) {
            return 1;
        }
        auto batch = loss.forward_backward(*cpu, *scores, samples->targets);
        if (!batch) {
            return 1;
        }
        auto grads = model->backward_columns(*cpu, *pass, batch->gradient);
        if (!grads || !optimizer->step(*cpu, *grads)) {
            return 1;
        }
        std::printf("step %d  loss %.6f\n", step, batch->loss);
    }
}
```

## 前向和反向约定

- `forward(engine, ids)` 只返回连续的 `[B,T,V]` 得分。`forward_train` 还保存每层的训练记录和 ID 快照。调用方可以复用原始 ID 存储或移走 `pass.output`。需要同一份记录的所有反向计算都应在参数更新前完成。
- `forward_last(engine, ids)` 接收同样的输入，只对各序列的最后一个位置做最终归一化和词表投影，返回连续的 `[B,1,V]` 得分。
- `parameter_values(engine)` 按 `make_parameters` 的顺序返回共享存储的参数张量，不分配梯度。修改这些张量也会改变模型。
- `logits_view` 将得分转成与原输出共享存储的 `[V,B*T]` 视图。[交叉熵](cross-entropy-loss.md) 对全部位置取平均，`backward_columns` 直接接受它的列布局梯度。已有连续的 `[B,T,V]` 上游梯度时调用 `backward`。
- 两种反向入口只返回参数梯度。顺序为词嵌入、位置嵌入、从第一层到最后一层各 12 项、最后归一化的缩放和平移、可选的独立投影权重。与 `make_parameters` 一一对应。共享模式共 `12L + 4` 项，第一项已合并查表和投影梯度。独立模式共 `12L + 5` 项。
- 输入须为同一引擎上下文的连续 `Tensor<std::size_t>`，允许非零偏移。无效词 ID 返回 `invalid_argument`，空序列返回 `empty_reduction`，超过位置表长度返回 `shape_mismatch`。空批次保留空输出并产生零参数梯度，计算平均交叉熵需要非空批次。

[模型测试](../../tests/gpt_checks.h) 对照手动组合的两层双精度网络，逐个参数进行中心差分。可运行 [GPT 基准](../development/testing-and-performance.md#gpt-基准) 比较 CPU 和 Metal 的前向、反向耗时与误差。
