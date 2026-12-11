# NumPy CNN 教学项目

项目使用 NumPy 从零实现一个 MNIST 手写数字 CNN：卷积、ReLU、最大池化、全连接、Softmax、反向传播和 Adam 更新都在 `main2.py` 中完成。TensorFlow、scikit-learn 和 OpenCV 均不参与训练或推理。

`openpyxl` 仅用于生成 Excel 推理演示文件，不参与 CNN 计算。MNIST 首次运行时会通过 Python 标准库下载到用户缓存目录。

## 安装和运行

```powershell
py -m pip install -r requirements.txt
py main2.py
```

默认训练 5 个 epoch，保存 `mnist_numpy_cnn.npz` 和 `mnist_numpy_cnn.xlsx`。首次运行需要网络连接以下载 MNIST。

快速教学/冒烟运行：

```powershell
py main2.py --epochs 1 --max-train-samples 512 --output demo.xlsx
```

可调参数：

```powershell
py main2.py --epochs 10 --batch-size 64 --learning-rate 0.001
```

## 网络结构

```text
14×14×1
  -> Conv 3×3, 8 channels, SAME
  -> ReLU -> MaxPool 2×2
  -> Conv 3×3, 16 channels, SAME
  -> ReLU -> MaxPool 2×2
  -> Flatten (3×3×16 = 144)
  -> Dense 64 -> ReLU
  -> Dense 10 -> Softmax
```

训练集和测试集沿用 MNIST 官方划分。图像缩放通过对每个 2×2 像素块取平均完成，不调用图像处理库。

## Excel 文件

- `MNIST_CNN_Calculator` 的 `A1:N14` 是输入区，灰度按值渐变：0 白、0.5 灰、1 黑。
- `A17` 显示预测数字，`B17` 显示置信度。
- `Conv1`、`Pool1`、`Conv2`、`Pool2`、`Dense64` 和 `Output` 展示推理中间值。
- `Parameters` 保存 NumPy 训练出的权重和偏置。

## 教学重点

- 卷积被改写为 `sliding_window_view + 矩阵乘法`。
- 最大池化反向传播把梯度只传回池化窗口中的最大值。
- Softmax 与交叉熵合并求导，梯度为 `probabilities - one_hot(labels)`。
- Adam 的一阶、二阶动量通过 NumPy 数组逐参数更新。
