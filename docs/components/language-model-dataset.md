# 字节编码与下一词数据集

[`ByteTokenizer`](../../include/neuralforge/data/byte_tokenizer.h) 在宿主端把文本转换为 ID 序列。[`LanguageModelDataset`](../../include/neuralforge/data/language_model_dataset.h) 持有序列，按需为 CPU 或 Metal 生成训练批次。[GPT 训练示例](gpt.md#下一词训练) 展示了从一行文本到参数更新的完整过程。

## 按字节编码

`ByteTokenizer::encode(text)` 接收 `std::string_view`，每个字节直接映射为 0 到 255 的整数。将 `GPTConfig::vocab_size` 设为 `ByteTokenizer::vocab_size` 即可。没有预留特殊 ID，零字节也参与预测。

`ByteTokenizer::decode(ids)` 按原顺序还原字节，遇到词表外 ID 返回 `invalid_argument`。空输入、内嵌零字节和非 UTF-8 数据都可以往返。一个中文字符通常占多个 token，单个窗口可能只包含某个字符的一部分。显示时应先拼接完整的字节序列。

## 滑动窗口

`LanguageModelDataset::create(std::move(tokens), T, stride)` 接收 `std::vector<std::size_t>`。转移向量可复用原存储，传入左值会复制。数据集也能接收其他编码器产生的 ID，模型和交叉熵负责校验各自的词表范围。

长度为 N 的序列必须满足 `N > T > 0`，步长必须为正，默认是 1。第 i 个窗口从 `i * stride` 开始，需要连续的 T+1 个 token。`size()` 返回完整窗口数 `1 + (N - T - 1) / stride`，`token_count()` 返回 N。末尾不足一个窗口的部分不补齐。

例如序列为 `abcdefg`，T 为 3，步长为 2。下表用字符表示对应的字节 ID。

| 窗口 | 起点 | 输入 | 目标 |
| --- | ---: | --- | --- |
| 0 | 0 | a b c | b c d |
| 1 | 2 | c d e | d e f |

`batch(engine, 0, 2)` 取这两个窗口。输入为连续的 `[2,3]`，目标按行展平成 `[1,6]`，内容依次为 `b c d d e f`。目标的第 `b*T+t` 列对应 `GPT::logits_view` 的同一列。两个张量均为 `Tensor<std::size_t>`。

## 切分和遍历

- `data.split(validation_tokens)` 从原始序列末尾留出指定数量的 token，返回训练集和验证集。两段分别从自己的起点开窗，输入和目标均不会跨越切分位置。每段至少要有 T+1 个 token。
- `data.batch(engine, start, count)` 连续取 count 个窗口。`data.gather(engine, indices)` 按给定窗口下标取样，支持重复。空批或越界均返回 `invalid_argument`。
- `for_each_batch(engine, data, batch_size, fn)` 顺序遍历。`for_each_shuffled_batch(engine, data, batch_size, rng, fn)` 每轮用 `std::mt19937_64` 打乱窗口下标，保留窗口内顺序。两种方式都保留最后一个不足整批的批次。
- 回调接收输入和目标的常量引用，返回 `EngineResult<void>`。回调失败后立即停止，已完成的更新和随机流不会回滚。当前轮次固定使用开始遍历时的数据区间。

数据集副本和切分结果共享只读序列。每批只生成 B×T 个输入和同样数量的目标，复制张量可以保留该批数据。乱序遍历另需一份窗口下标。步长小于 T 时，同一预测位置可能在不同窗口中多次出现。验证时若希望每个完整区块中的位置只计一次，可用步长 T。
