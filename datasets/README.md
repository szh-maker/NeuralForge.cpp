# 训练与测试数据集

训练示例和测试共用项目根目录下的 `datasets/`。每个数据集单独建一个子目录，训练集和测试集放在同一个数据集目录中，保留原始文件名和目录结构。

| 数据集 | 本地目录 | 文件说明 |
| --- | --- | --- |
| MNIST 手写数字 | `datasets/mnist/` | [MNIST 文件清单](mnist/README.md) |
| Tiny Shakespeare 文本 | `datasets/tiny-shakespeare/` | [语料下载和 GPT 训练](tiny-shakespeare/README.md) |

新增数据集时，在这里创建同级目录，例如 `datasets/fashion-mnist/`。如果需要共享放置说明，添加该目录的 `README.md`，并在上表中补充链接。

Git 默认忽略本地数据和压缩包，只跟踪本页与各数据集目录下的 `README.md`。现有单元测试无需下载数据集。
