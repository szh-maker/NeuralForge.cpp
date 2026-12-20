# MNIST 手写数字

将解压后的四个 IDX 文件放在 `datasets/mnist/` 下。下表链接指向 [Torchvision 使用的 MNIST 镜像](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)，下载得到的 `.gz` 文件需要先解压。

| 用途 | 图像文件 | 标签文件 |
| --- | --- | --- |
| 训练 | [`train-images-idx3-ubyte`](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz) | [`train-labels-idx1-ubyte`](https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz) |
| 测试 | [`t10k-images-idx3-ubyte`](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz) | [`t10k-labels-idx1-ubyte`](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz) |

从项目根目录执行 `./build/mnist_training` 开始训练。用 `--load` 评估已保存模型时，只需要两个测试文件。详见[训练与评估说明](../../docs/components/mnist.md)。

其他数据集即使使用相同的文件名，也应放在[各自的目录](../README.md)中。
