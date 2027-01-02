# Tiny Shakespeare

训练示例默认读取 [char-rnn 的 Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) 中的 `input.txt`。从项目根目录运行以下命令下载语料。已经有文件时会保留原文件。

```sh
test -e datasets/tiny-shakespeare/input.txt || curl -fL --remove-on-error https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o datasets/tiny-shakespeare/input.txt
wc -c datasets/tiny-shakespeare/input.txt
```

原始语料共 1,115,394 字节。保留原始换行，避免改变样本数量和训练集边界。Git 忽略本地语料，构建和测试均无需联网。

也可以从[原始文件](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)手动下载，或用 `--data FILE` 指定自己的文本。训练命令、切分方式和输出指标见 [GPT 文本训练](../../docs/components/gpt.md#用文本文件训练)。
