"""使用 NumPy 从零实现 CNN 的 MNIST 教学程序。

训练和推理只依赖 NumPy；openpyxl 只负责把模型结构导出成 Excel 公式。
张量统一使用 NHWC 布局：
N=batch 数量，H=图像高度，W=图像宽度，C=通道数。
"""

import argparse
import urllib.request
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import ColorScaleRule, DataBarRule
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter


SEED = 42
# MNIST 官方数据集压缩包；首次运行时会下载，之后使用本地缓存。
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
# 防止计算 log(0) 时出现无穷大。
EPSILON = 1e-8
# 默认缓存路径。也可通过 --dataset 指定其他 NPZ 文件。
MINIST_CACHE_PATH = ".cache/mnist.npz"


def set_seed(seed=SEED):
    """固定 NumPy 随机数种子，便于复现实验结果。"""
    np.random.seed(seed)


def load_mnist(path=None):
    """读取 MNIST 的官方训练集/测试集；文件缺失时先下载一次。

    返回的图像仍是 uint8 的 28×28 像素，标签是 0~9 的整数。
    """
    dataset_path = Path(path) if path else Path(MINIST_CACHE_PATH)
    if not dataset_path.is_file():
        # 先建好父目录，urlretrieve 才能把压缩包写到指定位置。
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MNIST to {dataset_path}...")
        urllib.request.urlretrieve(MNIST_URL, dataset_path)

    # allow_pickle=False：数据集是纯数值数组，不需要反序列化任意 Python 对象。
    with np.load(dataset_path, allow_pickle=False) as data:
        return (
            data["x_train"],
            data["y_train"].astype(np.int64),
            data["x_test"],
            data["y_test"].astype(np.int64),
        )


def resize_to_14x14(images):
    """通过 2×2 区块平均，把 28×28 图像缩为 14×14。

    输入形状：(样本数, 28, 28)，输出形状：(样本数, 14, 14)。
    先除以 255，把像素转换到 0~1 浮点数范围；再重排维度，使每组
    相邻两个行像素、两个列像素成为一个小块，最后对小块求平均。
    """
    images = images.astype(np.float32) / 255.0
    # reshape 后形状为 (N, 14, 2, 14, 2)；axis=(2, 4) 正是两个块内维度。
    return images.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))


def prepare_mnist_14x14(path=None):
    """读取并预处理官方训练/测试集，附加单通道维度。

    CNN 后续期望 NHWC 输入，所以图像最终形状是 (N, 14, 14, 1)。
    官方 train/test 划分保留不变，测试集不参与训练。
    """
    x_train, y_train, x_test, y_test = load_mnist(path)
    return (
        resize_to_14x14(x_train)[..., np.newaxis],
        y_train,
        resize_to_14x14(x_test)[..., np.newaxis],
        y_test,
    )


def conv2d_forward(images, weights, bias):
    """执行步长为 1、SAME 填充的二维卷积。

    images: (N, H, W, Cin)
    weights: (Kh, Kw, Cin, Cout)
    bias: (Cout,)
    输出: (N, H, W, Cout)

    教学实现将每个图像位置周围的 Kh×Kw 小窗口展开成一行，然后把
    卷积改写为矩阵乘法。这与逐个像素手写多层循环等价，但更适合 NumPy。
    """
    batch, height, width, channels = images.shape
    kernel_h, kernel_w, _, output_channels = weights.shape
    pad_h, pad_w = kernel_h // 2, kernel_w // 2
    # SAME 填充：在边缘补 0，使输出的高宽保持与输入相同。
    padded = np.pad(
        images,
        ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)),
    )
    # sliding_window_view 只创建窗口视图，避免先复制出所有小窗口。
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_h, kernel_w), axis=(1, 2)
    )
    # 将窗口排列成 (N*H*W, Kh*Kw*Cin)，每一行代表一个输出位置的输入片段。
    columns = windows.transpose(0, 1, 2, 4, 5, 3).reshape(
        batch * height * width, kernel_h * kernel_w * channels
    )
    # 卷积就是“窗口向量 · 滤波器向量”；同时乘全部滤波器并加偏置。
    output = columns @ weights.reshape(-1, output_channels) + bias
    output = output.reshape(batch, height, width, output_channels)
    # 反向传播需要前向时的窗口和形状，先缓存起来避免重新生成。
    cache = (columns, images.shape, weights.shape, pad_h, pad_w)
    return output, cache


def conv2d_backward(gradient, weights, cache):
    """卷积层反向传播，计算输入、滤波器和偏置的梯度。

    gradient 是损失对卷积输出的偏导；通过链式法则向前一层传播。
    一个共享滤波器会应用在每个空间位置，因此权重梯度要把各位置贡献相加。
    """
    columns, input_shape, weight_shape, pad_h, pad_w = cache
    batch, height, width, channels = input_shape
    kernel_h, kernel_w, _, output_channels = weight_shape
    gradient_rows = gradient.reshape(-1, output_channels)
    # dW = 输入窗口矩阵转置 × 输出梯度矩阵。
    weight_gradient = (
        columns.T @ gradient_rows
    ).reshape(weight_shape)
    # 同一个偏置加到所有空间位置，因此对 batch 和空间位置求和。
    bias_gradient = gradient_rows.sum(axis=0)

    # dX = dY × W.T，再把每个窗口的梯度累加回原图对应区域。
    column_gradient = (
        gradient_rows @ weights.reshape(-1, output_channels).T
    ).reshape(batch, height, width, kernel_h, kernel_w, channels)
    padded_gradient = np.zeros(
        (batch, height + 2 * pad_h, width + 2 * pad_w, channels),
        dtype=gradient.dtype,
    )
    for row in range(kernel_h):
        for col in range(kernel_w):
            # 不同卷积窗口可能覆盖相同输入像素，所以这里必须累加，而非覆盖。
            padded_gradient[
                :, row:row + height, col:col + width, :
            ] += column_gradient[:, :, :, row, col, :]
    input_gradient = padded_gradient[
        :, pad_h:pad_h + height, pad_w:pad_w + width, :
    ]
    return input_gradient, weight_gradient, bias_gradient


def max_pool2x2_forward(values):
    """2×2 最大池化：空间尺寸减半，每个窗口保留最大响应。

    输入为偶数高宽的 NHWC 数组；argmax 记录最大值在小窗口中的位置，
    反向传播时会用它把梯度送回产生最大值的那个输入。
    """
    batch, height, width, channels = values.shape
    out_height, out_width = height // 2, width // 2
    # 取不重叠窗口：切片步长为 2，只保留每个 2×2 区域的左上角起点。
    windows = np.lib.stride_tricks.sliding_window_view(
        values, (2, 2), axis=(1, 2)
    )[:, :out_height * 2:2, :out_width * 2:2]
    windows = windows.transpose(0, 1, 2, 4, 5, 3)
    flattened = windows.reshape(batch, out_height, out_width, 4, channels)
    # 把每个 2×2 小块展平为 4 个候选值，逐通道记录最大值下标。
    argmax = flattened.argmax(axis=3)
    output = np.take_along_axis(
        flattened, argmax[:, :, :, np.newaxis, :], axis=3
    )[:, :, :, 0, :]
    return output, (values.shape, argmax)


def max_pool2x2_backward(gradient, cache):
    """最大池化的反向传播：只有前向最大值位置接收梯度。

    池化的前向操作是 max；除最大位置外，其他位置对输出没有影响，
    因此对应梯度为 0。
    """
    input_shape, argmax = cache
    _, height, width, _ = input_shape
    out_height, out_width = gradient.shape[1:3]
    batch, _, _, channels = gradient.shape
    expanded = np.zeros(
        (batch, out_height, out_width, 4, channels), dtype=gradient.dtype
    )
    for index in range(4):
        # 将上游梯度放回 argmax 对应的四个位置之一。
        expanded[:, :, :, index, :] = (
            gradient * (argmax == index)
        )
    expanded = expanded.reshape(batch, out_height, out_width, 2, 2, channels)
    expanded = expanded.transpose(0, 1, 3, 2, 4, 5)
    input_gradient = np.zeros(input_shape, dtype=gradient.dtype)
    input_gradient[:, :out_height * 2, :out_width * 2, :] = expanded.reshape(
        batch, out_height * 2, out_width * 2, channels
    )
    return input_gradient


class NumpyCNN:
    """教学用 CNN：卷积/池化两组，最后连接两个全连接层。

    尺寸变化：
      14×14×1 -> Conv(8) -> Pool -> 7×7×8
      7×7×8   -> Conv(16) -> Pool -> 3×3×16
      3×3×16=144 -> Dense(64) -> Dense(10) -> Softmax

    网络不含 BatchNorm/Dropout，目的是让前向和反向传播更容易逐层讲解。
    """

    def __init__(self, seed=SEED):
        """初始化参数及 Adam 优化器的动量缓存。

        权重用 He 方差初始化，适用于 ReLU 网络；偏置从 0 开始。
        卷积权重轴顺序为 (滤波器行, 滤波器列, 输入通道, 输出通道)。
        """
        rng = np.random.default_rng(seed)
        self.parameters = {
            "conv1_w": rng.normal(0, np.sqrt(2 / 9), (3, 3, 1, 8)).astype(np.float32),
            "conv1_b": np.zeros(8, dtype=np.float32),
            "conv2_w": rng.normal(0, np.sqrt(2 / 72), (3, 3, 8, 16)).astype(np.float32),
            "conv2_b": np.zeros(16, dtype=np.float32),
            "fc_w": rng.normal(0, np.sqrt(2 / 144), (144, 64)).astype(np.float32),
            "fc_b": np.zeros(64, dtype=np.float32),
            "output_w": rng.normal(0, np.sqrt(1 / 64), (64, 10)).astype(np.float32),
            "output_b": np.zeros(10, dtype=np.float32),
        }
        # Adam 为每个参数保存一阶动量 m（梯度均值）和二阶动量 v（平方梯度均值）。
        self._adam_m = {
            name: np.zeros_like(value) for name, value in self.parameters.items()
        }
        self._adam_v = {
            name: np.zeros_like(value) for name, value in self.parameters.items()
        }
        self._adam_step = 0

    @staticmethod
    def _softmax(logits):
        """把每类原始分数转换为总和为 1 的概率。

        先减去每行最大值是数值稳定技巧：平移 logits 不改变 softmax，
        却能避免 exp(很大数) 溢出。
        """
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / exp_values.sum(axis=1, keepdims=True)

    def forward(self, images, return_cache=False):
        """执行一次完整前向传播；可选返回训练反传所需的中间值。

        单张图片可传 (14,14)、(14,14,1)，批量输入为 (N,14,14,1)。
        """
        images = np.asarray(images, dtype=np.float32)
        # 统一输入形状：单张二维图补 batch 和 channel 维，批次补 channel 维。
        if images.ndim == 2:
            images = images[np.newaxis, :, :, np.newaxis]
        elif images.ndim == 3:
            if images.shape == (14, 14, 1):
                images = images[np.newaxis, ...]
            elif images.shape[1:] == (14, 14):
                images = images[..., np.newaxis]
        if images.ndim != 4 or images.shape[1:] != (14, 14, 1):
            raise ValueError("Expected image shape (14, 14), (14, 14, 1), or (N, 14, 14, 1)")

        # 第 1 组卷积：滤波器把局部像素组合成特征图；ReLU 将负响应截为 0。
        p = self.parameters
        conv1, conv1_cache = conv2d_forward(images, p["conv1_w"], p["conv1_b"])
        relu1 = np.maximum(conv1, 0)
        # 最大池化保留局部最强响应，减少后续计算量。
        pool1, pool1_cache = max_pool2x2_forward(relu1)
        # 第 2 组卷积从第一组的特征图中组合更高层的视觉模式。
        conv2, conv2_cache = conv2d_forward(pool1, p["conv2_w"], p["conv2_b"])
        relu2 = np.maximum(conv2, 0)
        pool2, pool2_cache = max_pool2x2_forward(relu2)
        # 全连接层需要向量输入：(N, 3, 3, 16) 展平为 (N, 144)。
        flattened = pool2.reshape(pool2.shape[0], -1)
        dense_pre = flattened @ p["fc_w"] + p["fc_b"]
        dense = np.maximum(dense_pre, 0)
        logits = dense @ p["output_w"] + p["output_b"]
        # logits 是每个数字类别的原始分数，softmax 把它转换为概率。
        probabilities = self._softmax(logits)
        if not return_cache:
            return probabilities
        # 这些前向中间结果用于反向传播，缓存可避免重复计算。
        cache = {
            "conv1": conv1,
            "conv1_cache": conv1_cache,
            "pool1_cache": pool1_cache,
            "conv2": conv2,
            "conv2_cache": conv2_cache,
            "pool2": pool2,
            "pool2_cache": pool2_cache,
            "flattened": flattened,
            "dense_pre": dense_pre,
            "dense": dense,
            "probabilities": probabilities,
        }
        return probabilities, cache

    def loss_gradients_and_input(self, images, labels):
        """计算损失、参数梯度和输入像素梯度，供训练及反向传播演示使用。"""
        probabilities, cache = self.forward(images, return_cache=True)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        batch = labels.size
        # 交叉熵只取正确类别概率的负对数，再对批次取平均。
        loss = -np.log(
            np.maximum(probabilities[np.arange(batch), labels], EPSILON)
        ).mean()

        p = self.parameters
        # Softmax plus cross-entropy simplifies to probability minus one-hot.
        d_logits = probabilities.copy()
        d_logits[np.arange(batch), labels] -= 1
        d_logits /= batch

        # 从输出层开始用链式法则向前传播梯度。
        gradients = {}
        gradients["output_w"] = cache["dense"].T @ d_logits
        gradients["output_b"] = d_logits.sum(axis=0)
        d_dense = d_logits @ p["output_w"].T
        # ReLU 导数：前向输入大于 0 时为 1，否则为 0。
        d_dense *= cache["dense_pre"] > 0
        gradients["fc_w"] = cache["flattened"].T @ d_dense
        gradients["fc_b"] = d_dense.sum(axis=0)

        # 把全连接层梯度还原回池化后的特征图形状。
        d_flattened = d_dense @ p["fc_w"].T
        d_pool2 = d_flattened.reshape(cache["pool2"].shape)
        d_relu2 = max_pool2x2_backward(d_pool2, cache["pool2_cache"])
        # 反向经过 ReLU 时，同样用前向激活前的符号屏蔽负值位置。
        d_conv2 = d_relu2 * (cache["conv2"] > 0)
        d_pool1, gradients["conv2_w"], gradients["conv2_b"] = conv2d_backward(
            d_conv2, p["conv2_w"], cache["conv2_cache"]
        )
        d_relu1 = max_pool2x2_backward(d_pool1, cache["pool1_cache"])
        d_conv1 = d_relu1 * (cache["conv1"] > 0)
        input_gradient, gradients["conv1_w"], gradients["conv1_b"] = conv2d_backward(
            d_conv1, p["conv1_w"], cache["conv1_cache"]
        )
        return float(loss), gradients, input_gradient

    def loss_and_gradients(self, images, labels):
        """返回损失和参数梯度，供优化器更新模型权重。"""
        loss, gradients, _ = self.loss_gradients_and_input(images, labels)
        return loss, gradients

    def loss_gradient_wrt_input(self, images, labels):
        """返回损失对输入像素的梯度，用于解释哪些像素影响分类。"""
        _, _, input_gradient = self.loss_gradients_and_input(images, labels)
        return input_gradient

    def train_batch(self, images, labels, learning_rate=0.001):
        """用一个 mini-batch 做一次 Adam 参数更新。"""
        loss, gradients = self.loss_and_gradients(images, labels)
        self._adam_step += 1
        # Adam 超参数：梯度和平方梯度的指数移动平均衰减率。
        beta1, beta2 = 0.9, 0.999
        for name, gradient in gradients.items():
            self._adam_m[name] *= beta1
            self._adam_m[name] += (1 - beta1) * gradient
            self._adam_v[name] *= beta2
            self._adam_v[name] += (1 - beta2) * gradient * gradient
            # 偏差修正补偿动量在训练初期从 0 开始带来的低估。
            m_hat = self._adam_m[name] / (1 - beta1 ** self._adam_step)
            v_hat = self._adam_v[name] / (1 - beta2 ** self._adam_step)
            self.parameters[name] -= (
                learning_rate * m_hat / (np.sqrt(v_hat) + 1e-7)
            )
        return loss

    def predict(self, images, batch_size=256):
        """分批预测，避免一次性处理整份数据集占用过多内存。"""
        images = np.asarray(images, dtype=np.float32)
        if images.ndim == 2 or (images.ndim == 3 and images.shape == (14, 14, 1)):
            return self.forward(images)
        return np.concatenate([
            self.forward(images[start:start + batch_size])
            for start in range(0, len(images), batch_size)
        ])

    def evaluate(self, images, labels, batch_size=256):
        """返回平均交叉熵和分类准确率（正确样本数 / 总样本数）。"""
        labels = np.asarray(labels, dtype=np.int64)
        probabilities = self.predict(images, batch_size=batch_size)
        loss = -np.log(
            np.maximum(probabilities[np.arange(len(labels)), labels], EPSILON)
        ).mean()
        accuracy = float((probabilities.argmax(axis=1) == labels).mean())
        return float(loss), accuracy

    def save(self, path):
        """只保存推理所需权重；Adam 动量不影响部署预测。"""
        np.savez_compressed(path, **self.parameters)

    @classmethod
    def load(cls, path):
        """从 NPZ 文件恢复权重；可推理，也可用新优化器状态继续训练。"""
        model = cls()
        with np.load(path, allow_pickle=False) as data:
            for name in model.parameters:
                model.parameters[name][...] = data[name]
        return model

    def layer_data(self):
        """整理为 Excel 导出器需要的层名、权重和偏置结构。"""
        p = self.parameters
        return {
            "conv1": {"weights": p["conv1_w"], "bias": p["conv1_b"]},
            "conv2": {"weights": p["conv2_w"], "bias": p["conv2_b"]},
            "fc": {"weights": p["fc_w"], "bias": p["fc_b"]},
            "output": {"weights": p["output_w"], "bias": p["output_b"]},
        }


def build_excel_friendly_cnn(seed=SEED):
    return NumpyCNN(seed=seed)


def numpy_forward_pass(model, sample):
    return model.predict(np.asarray(sample, dtype=np.float32))


def excel_number(value):
    return repr(float(value))


def create_parameter_store(workbook, layer_data):
    """把全部网络参数逐行写到 Parameters 工作表，并建立单元格引用。"""
    ws = workbook.create_sheet("Parameters")
    ws.sheet_view.showGridLines = False
    ws.append(["Parameter", "Value"])
    ws["A1"].font = ws["B1"].font = Font(bold=True)
    refs = {}

    def store(name, value):
        # 公式会使用这里返回的跨工作表地址，而不是重复写死参数数值。
        ws.append([name, float(value)])
        refs[name] = f"'Parameters'!B{ws.max_row}"

    for layer_name in ("conv1", "conv2"):
        weights = layer_data[layer_name]["weights"]
        for row in range(weights.shape[0]):
            for col in range(weights.shape[1]):
                for input_channel in range(weights.shape[2]):
                    for output_channel in range(weights.shape[3]):
                        store(
                            f"{layer_name}_w[{row},{col},{input_channel},{output_channel}]",
                            weights[row, col, input_channel, output_channel],
                        )
        for index, value in enumerate(layer_data[layer_name]["bias"]):
            store(f"{layer_name}_b[{index}]", value)

    for layer_name in ("fc", "output"):
        weights = layer_data[layer_name]["weights"]
        for input_index in range(weights.shape[0]):
            for output_index in range(weights.shape[1]):
                store(
                    f"{layer_name}_w[{input_index},{output_index}]",
                    weights[input_index, output_index],
                )
        for index, value in enumerate(layer_data[layer_name]["bias"]):
            store(f"{layer_name}_b[{index}]", value)

    ws.freeze_panes = "A2"
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 18
    return refs


def add_feature_map_heatmap(sheet, channel, map_size, block_width):
    """为一张通道特征图加热力色阶，激活越大颜色越深。"""
    first_col = channel * block_width + 1
    sheet.conditional_formatting.add(
        f"{get_column_letter(first_col)}2:"
        f"{get_column_letter(first_col + map_size - 1)}{map_size + 1}",
        ColorScaleRule(
            start_type="min",
            start_color="FFFFFF",
            end_type="max",
            end_color="2F75B5",
        ),
    )


def export_excel(
    model,
    filename,
    sample=None,
    val_accuracy=None,
    sample_label=None,
):
    """导出网络的逐层 Excel 公式，方便观察前向推理过程。

    Excel 公式只负责推理；训练过程仍由 NumPy 完成。
    """
    layer_data = model.layer_data()
    workbook = Workbook()
    ws = workbook.active
    ws.title = "MNIST_CNN_Calculator"
    ws.sheet_view.showGridLines = False

    image = np.zeros((14, 14), dtype=np.float32)
    if sample is not None:
        image = np.asarray(sample, dtype=np.float32).reshape(14, 14)
    if sample_label is None:
        sample_label = int(model.predict(image).argmax())
    sample_loss, parameter_gradients, input_gradient = (
        model.loss_gradients_and_input(image, [sample_label])
    )
    input_gradient = input_gradient.reshape(14, 14)
    probabilities = model.predict(image)[0]
    _, feature_cache = model.forward(image, return_cache=True)
    conv1_activations = np.maximum(feature_cache["conv1"][0], 0)
    demo_conv_row, demo_conv_col, demo_conv_channel = np.unravel_index(
        int(np.argmax(conv1_activations)), conv1_activations.shape
    )
    pool1_activations, _ = max_pool2x2_forward(conv1_activations[np.newaxis, ...])
    demo_pool_row, demo_pool_col, demo_pool_channel = np.unravel_index(
        int(np.argmax(pool1_activations[0])), pool1_activations[0].shape
    )
    for row in range(14):
        for col in range(14):
            cell = ws.cell(row + 1, col + 1, float(image[row, col]))
            cell.number_format = "0.000"
            cell.alignment = Alignment(horizontal="center", vertical="center")
    # 三色条件格式将像素强度直接映射为灰度：0 白、0.5 灰、1 黑。
    ws.conditional_formatting.add(
        "A1:N14",
        ColorScaleRule(
            start_type="num", start_value=0, start_color="FFFFFF",
            mid_type="num", mid_value=0.5, mid_color="808080",
            end_type="num", end_value=1, end_color="000000",
        ),
    )
    # 数据验证限制用户输入，避免超出模型像素的 [0,1] 范围。
    validation = DataValidation(
        type="decimal",
        operator="between",
        formula1="0",
        formula2="1",
        allow_blank=False,
    )
    validation.errorTitle = "像素值超出范围"
    validation.error = "请输入0到1之间的灰度值。"
    validation.promptTitle = "像素灰度"
    validation.prompt = "输入0到1之间的灰度值：0为白色，1为黑色。"
    ws.add_data_validation(validation)
    validation.add("A1:N14")
    for row in range(1, 15):
        ws.row_dimensions[row].height = 24
    for col in range(1, 15):
        ws.column_dimensions[get_column_letter(col)].width = 5

    ws["A16"], ws["B16"] = "预测数字", "置信度"
    ws["A16"].font = ws["B16"].font = Font(bold=True)
    ws["A17"] = "=MATCH(MAX(Output!A2:J2),Output!A2:J2,0)-1"
    ws["B17"] = '=TEXT(MAX(Output!A2:J2),"0.0000%")'
    ws["A17"].font = ws["B17"].font = Font(size=16, bold=True)
    ws.merge_cells("A20:N20")
    ws["A20"] = "使用说明"
    ws["A20"].font = Font(bold=True)
    instructions = [
        "1. 在A1:N14输入14×14像素灰度值（0为背景，1为笔画）。",
        "2. 输入区颜色随数值变化：0白、0.5灰、1黑。",
        "3. 修改输入后，Excel公式会重新计算整条推理链。",
        "4. Conv1、Pool1、Conv2、Pool2、Dense64和Output显示中间计算。",
        "5. ConvDemo、PoolDemo展示卷积和池化的局部运算。",
        "6. Backprop展示示例标签对应的输入梯度快照。",
        "7. Decision展示各类别概率和分类柱状图。",
        "8. Parameters工作表存放NumPy训练得到的权重和偏置。",
    ]
    for row, text in enumerate(instructions, start=21):
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=14)
        ws.cell(row, 1, text)
        ws.cell(row, 1).alignment = Alignment(wrap_text=True, vertical="center")
    if val_accuracy is not None:
        ws.merge_cells("A30:N30")
        ws["A30"] = f"验证集准确率: {val_accuracy:.4%}"

    refs = create_parameter_store(workbook, layer_data)
    # Conv1 每个通道占 14 列宽的一块；边缘缺少的像素按 SAME 规则视为 0。
    conv1 = workbook.create_sheet("Conv1")
    conv1.sheet_view.showGridLines = False
    for channel in range(8):
        start_col = channel * 15 + 1
        conv1.cell(1, start_col, f"Conv1通道{channel + 1}").font = Font(bold=True)
        for row in range(14):
            for col in range(14):
                terms = []
                for kr in range(3):
                    image_row = row + kr - 1
                    if not 0 <= image_row < 14:
                        continue
                    for kc in range(3):
                        image_col = col + kc - 1
                        if 0 <= image_col < 14:
                            pixel = (
                                f"'MNIST_CNN_Calculator'!"
                                f"{get_column_letter(image_col + 1)}{image_row + 1}"
                            )
                            weight = refs[f"conv1_w[{kr},{kc},0,{channel}]"]
                            terms.append(f"{pixel}*{weight}")
                formula = "+".join(terms) or "0"
                formula += f"+{refs[f'conv1_b[{channel}]']}"
                conv1.cell(row + 2, start_col + col, f"=MAX(0,{formula})")
        add_feature_map_heatmap(conv1, channel, 14, 15)

    # 每个池化输出对应 Conv1 中一个 2×2 区域。
    pool1 = workbook.create_sheet("Pool1")
    pool1.sheet_view.showGridLines = False
    for channel in range(8):
        start_col = channel * 8 + 1
        pool1.cell(1, start_col, f"Pool1通道{channel + 1}").font = Font(bold=True)
        conv_col = channel * 15 + 1
        for row in range(7):
            for col in range(7):
                first_row, first_col = row * 2 + 2, conv_col + col * 2
                area = (
                    f"'Conv1'!{get_column_letter(first_col)}{first_row}:"
                    f"{get_column_letter(first_col + 1)}{first_row + 1}"
                )
                pool1.cell(row + 2, start_col + col, f"=MAX({area})")
        add_feature_map_heatmap(pool1, channel, 7, 8)

    # Conv2 会把 Pool1 的 8 个输入通道都与对应滤波器相乘并求和。
    conv2 = workbook.create_sheet("Conv2")
    conv2.sheet_view.showGridLines = False
    for channel in range(16):
        start_col = channel * 8 + 1
        conv2.cell(1, start_col, f"Conv2通道{channel + 1}").font = Font(bold=True)
        for row in range(7):
            for col in range(7):
                terms = []
                for kr in range(3):
                    pool_row = row + kr - 1
                    if not 0 <= pool_row < 7:
                        continue
                    for kc in range(3):
                        pool_col = col + kc - 1
                        if not 0 <= pool_col < 7:
                            continue
                        for input_channel in range(8):
                            input_col = input_channel * 8 + pool_col + 1
                            pool_ref = (
                                f"'Pool1'!{get_column_letter(input_col)}{pool_row + 2}"
                            )
                            weight_ref = refs[
                                f"conv2_w[{kr},{kc},{input_channel},{channel}]"
                            ]
                            terms.append(f"{pool_ref}*{weight_ref}")
                formula = "+".join(terms) or "0"
                formula += f"+{refs[f'conv2_b[{channel}]']}"
                conv2.cell(row + 2, start_col + col, f"=MAX(0,{formula})")
        add_feature_map_heatmap(conv2, channel, 7, 8)

    # 第二次池化得到 3×3×16 特征图，与 NumPy 网络的输出形状一致。
    pool2 = workbook.create_sheet("Pool2")
    pool2.sheet_view.showGridLines = False
    for channel in range(16):
        start_col = channel * 4 + 1
        pool2.cell(1, start_col, f"Pool2通道{channel + 1}").font = Font(bold=True)
        conv_col = channel * 8 + 1
        for row in range(3):
            for col in range(3):
                first_row, first_col = row * 2 + 2, conv_col + col * 2
                area = (
                    f"'Conv2'!{get_column_letter(first_col)}{first_row}:"
                    f"{get_column_letter(first_col + 1)}{first_row + 1}"
                )
                pool2.cell(row + 2, start_col + col, f"=MAX({area})")
        add_feature_map_heatmap(pool2, channel, 3, 4)

    # 展平后的 144 个特征分别连接到 64 个神经元。
    dense = workbook.create_sheet("Dense64")
    dense.sheet_view.showGridLines = False
    dense["A1"] = "ReLU(Dense)"
    dense["A1"].font = Font(bold=True)
    for output_index in range(64):
        terms = []
        for row in range(3):
            for col in range(3):
                for channel in range(16):
                    pool_col = channel * 4 + col + 1
                    pool_ref = f"'Pool2'!{get_column_letter(pool_col)}{row + 2}"
                    flat_index = (row * 3 + col) * 16 + channel
                    terms.append(
                        f"{pool_ref}*{refs[f'fc_w[{flat_index},{output_index}]']}"
                    )
        formula = "+".join(terms) + f"+{refs[f'fc_b[{output_index}]']}"
        dense.cell(output_index + 2, 1, f"=MAX(0,{formula})")

    # 最后一层先算 logits，再用稳定 softmax 转成 10 个概率。
    output = workbook.create_sheet("Output")
    output.sheet_view.showGridLines = False
    for class_index in range(10):
        terms = [
            f"'Dense64'!A{index + 2}*{refs[f'output_w[{index},{class_index}]']}"
            for index in range(64)
        ]
        output.cell(
            1, class_index + 1,
            f"={'+'.join(terms)}+{refs[f'output_b[{class_index}]']}",
        )
    max_logit = "MAX($A$1:$J$1)"
    denominator = [
        f"EXP({get_column_letter(index + 1)}1-{max_logit})"
        for index in range(10)
    ]
    output["K1"] = "=" + "+".join(denominator)
    for index in range(10):
        col = get_column_letter(index + 1)
        output.cell(2, index + 1, f"=EXP({col}1-{max_logit})/$K$1")

    # 用一个卷积位置演示“取局部像素 × 卷积核，再求和并加偏置”。
    conv_demo = workbook.create_sheet("ConvDemo")
    conv_demo.sheet_view.showGridLines = False
    for cell, title in (
        ("A1", "输入 3×3 区域"),
        ("E1", f"Conv1 第 {demo_conv_channel + 1} 个卷积核"),
        ("I1", "逐元素乘积"),
    ):
        conv_demo[cell] = title
        conv_demo[cell].font = Font(bold=True)
    demo_row, demo_col = int(demo_conv_row), int(demo_conv_col)
    for row in range(3):
        for col in range(3):
            input_row = demo_row + row - 1
            input_col = demo_col + col - 1
            if 0 <= input_row < 14 and 0 <= input_col < 14:
                input_ref = (
                    f"'MNIST_CNN_Calculator'!"
                    f"{get_column_letter(input_col + 1)}{input_row + 1}"
                )
                conv_demo.cell(row + 2, 1 + col, f"={input_ref}")
            else:
                conv_demo.cell(row + 2, 1 + col, 0)
            weight_ref = refs[
                f"conv1_w[{row},{col},0,{demo_conv_channel}]"
            ]
            conv_demo.cell(row + 2, 5 + col, f"={weight_ref}")
            conv_demo.cell(
                row + 2,
                9 + col,
                f"={get_column_letter(1 + col)}{row + 2}"
                f"*{get_column_letter(5 + col)}{row + 2}",
            )
    conv_demo["I6"] = "=SUM(I2:K4)"
    conv_demo["I7"] = (
        f"=I6+{refs[f'conv1_b[{demo_conv_channel}]']}"
    )
    conv_demo["I8"] = "=MAX(0,I7)"
    conv_demo["H6"] = "乘积求和"
    conv_demo["H7"] = "加偏置"
    conv_demo["H8"] = "ReLU 输出"
    conv_demo["H10"] = "对应 Conv1"
    conv_demo["I10"] = (
        f"='Conv1'!"
        f"{get_column_letter(demo_conv_channel * 15 + demo_conv_col + 1)}"
        f"{demo_conv_row + 2}"
    )
    conv_demo["H11"] = "窗口位置"
    conv_demo["I11"] = (
        f"通道 {demo_conv_channel + 1}，"
        f"第 {demo_conv_row + 1} 行、第 {demo_conv_col + 1} 列"
    )
    conv_demo.conditional_formatting.add(
        "A2:C4",
        ColorScaleRule(
            start_type="min", start_color="FFFFFF",
            end_type="max", end_color="000000",
        ),
    )
    conv_demo.conditional_formatting.add(
        "E2:G4",
        ColorScaleRule(
            start_type="min", start_color="FCE4D6",
            mid_type="num", mid_value=0, mid_color="FFFFFF",
            end_type="max", end_color="C65911",
        ),
    )

    # 展示一个池化窗口怎样从 2×2 个激活中选出最大值。
    pool_demo = workbook.create_sheet("PoolDemo")
    pool_demo.sheet_view.showGridLines = False
    pool_demo["A1"] = f"Conv1 通道 {demo_pool_channel + 1} 的 2×2 池化窗口"
    pool_demo["A1"].font = Font(bold=True)
    pool_demo["A2"] = "输入激活"
    pool_demo["A5"] = "窗口最大值"
    pool_demo["A6"] = "Pool1 对应输出"
    for row in range(2):
        for col in range(2):
            source_row = demo_pool_row * 2 + row + 2
            source_col = (
                demo_pool_channel * 15 + demo_pool_col * 2 + col + 1
            )
            pool_demo.cell(
                row + 2,
                col + 2,
                f"='Conv1'!{get_column_letter(source_col)}{source_row}",
            )
    pool_demo["B5"] = "=MAX(B2:C3)"
    pool_output_row = demo_pool_row + 2
    pool_output_col = demo_pool_channel * 8 + demo_pool_col + 1
    pool_demo["B6"] = (
        f"='Pool1'!{get_column_letter(pool_output_col)}{pool_output_row}"
    )
    pool_demo["C5"] = "手工窗口最大值"
    pool_demo["C6"] = "池化层公式结果"
    pool_demo.conditional_formatting.add(
        "B2:C3",
        ColorScaleRule(
            start_type="min", start_color="FFFFFF",
            end_type="max", end_color="70AD47",
        ),
    )
    pool_demo.conditional_formatting.add(
        "B2:C3",
        DataBarRule(
            start_type="min", end_type="max", color="70AD47", showValue=True
        ),
    )

    # 反向传播工作表是导出时所用样本/标签的数值快照，不是动态反传公式。
    backprop = workbook.create_sheet("Backprop")
    backprop.sheet_view.showGridLines = False
    backprop.merge_cells("A1:N1")
    backprop["A1"] = "反向传播：损失对输入像素的梯度 dL/dx"
    backprop["A1"].font = Font(bold=True)
    backprop["A2"] = "示例标签"
    backprop["B2"] = int(sample_label)
    backprop["C2"] = "模型预测"
    backprop["D2"] = int(probabilities.argmax())
    backprop["E2"] = "交叉熵损失"
    backprop["F2"] = float(sample_loss)
    backprop["A3"] = "正值：增大该像素会增大损失；负值：增大该像素会降低损失。"
    backprop.merge_cells("A3:N3")
    for row in range(14):
        for col in range(14):
            cell = backprop.cell(row + 5, col + 1, float(input_gradient[row, col]))
            cell.number_format = "0.000000"
    gradient_limit = max(float(np.max(np.abs(input_gradient))), 1e-12)
    backprop.conditional_formatting.add(
        "A5:N18",
        ColorScaleRule(
            start_type="num", start_value=-gradient_limit, start_color="F8696B",
            mid_type="num", mid_value=0, mid_color="FFFFFF",
            end_type="num", end_value=gradient_limit, end_color="63BE7B",
        ),
    )
    backprop["P1"] = "参数梯度 L2 范数"
    backprop["P1"].font = Font(bold=True)
    backprop["P2"], backprop["Q2"] = "层", "||梯度||₂"
    for row, layer_name in enumerate(("conv1", "conv2", "fc", "output"), start=3):
        weight_gradient = parameter_gradients[f"{layer_name}_w"]
        bias_gradient = parameter_gradients[f"{layer_name}_b"]
        backprop.cell(row, 16, layer_name)
        backprop.cell(
            row,
            17,
            float(np.sqrt(np.sum(weight_gradient ** 2) + np.sum(bias_gradient ** 2))),
        )
        backprop.cell(row, 17).number_format = "0.000000"
    backprop["P8"] = "梯度快照基于当前示例图像和示例标签。"
    backprop.merge_cells("P8:V8")

    # 分类决策表将 10 类概率做成条形对比，并生成 Excel 柱状图。
    decision = workbook.create_sheet("Decision")
    decision.sheet_view.showGridLines = False
    decision["A1"], decision["B1"] = "数字类别", "预测概率"
    decision["A1"].font = decision["B1"].font = Font(bold=True)
    for digit in range(10):
        decision.cell(digit + 2, 1, digit)
        decision.cell(
            digit + 2,
            2,
            f"=Output!{get_column_letter(digit + 1)}2",
        )
        decision.cell(digit + 2, 2).number_format = "0.00%"
    decision.conditional_formatting.add(
        "B2:B11",
        DataBarRule(
            start_type="num",
            start_value=0,
            end_type="num",
            end_value=1,
            color="4472C4",
            showValue=True,
        ),
    )
    decision["D1"] = "分类决策"
    decision["D1"].font = Font(bold=True)
    decision["D2"] = "预测数字"
    decision["E2"] = "=INDEX(A2:A11,MATCH(MAX(B2:B11),B2:B11,0))"
    decision["D3"] = "最高概率"
    decision["E3"] = "=MAX(B2:B11)"
    decision["E3"].number_format = "0.0000%"
    chart = BarChart()
    chart.type = "bar"
    chart.style = 10
    chart.title = "10 类预测概率"
    chart.x_axis.title = "概率"
    chart.y_axis.title = "数字类别"
    chart.height = 7
    chart.width = 13
    chart.add_data(
        Reference(decision, min_col=2, min_row=1, max_row=11),
        titles_from_data=True,
    )
    chart.set_categories(Reference(decision, min_col=1, min_row=2, max_row=11))
    decision.add_chart(chart, "D5")

    workbook.calculation.fullCalcOnLoad = True
    workbook.calculation.forceFullCalc = True
    workbook.calculation.calcMode = "auto"
    workbook.save(filename)
    return filename


def train(args):
    """训练入口：读取数据、迭代优化、评估并导出模型与工作簿。"""
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.max_train_samples is not None and args.max_train_samples < 1:
        raise ValueError("--max-train-samples must be positive")
    set_seed(args.seed)
    print("Loading MNIST and averaging each 2x2 pixel block...")
    x_train, y_train, x_test, y_test = prepare_mnist_14x14(args.dataset)
    if args.max_train_samples:
        x_train = x_train[:args.max_train_samples]
        y_train = y_train[:args.max_train_samples]
    model = NumpyCNN(seed=args.seed)

    for epoch in range(1, args.epochs + 1):
        # 每个 epoch 重新打乱样本，降低模型记住固定数据顺序的风险。
        order = np.random.permutation(len(x_train))
        losses = []
        # mini-batch 更新让内存和计算量可控；最后一批可以小于 batch_size。
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            losses.append(
                model.train_batch(
                    x_train[indices],
                    y_train[indices],
                    learning_rate=args.learning_rate,
                )
            )
        # 测试集只在每轮评估时使用，不参加梯度更新。
        val_loss, val_accuracy = model.evaluate(
            x_test, y_test, batch_size=args.batch_size
        )
        print(
            f"Epoch {epoch}/{args.epochs} - "
            f"loss: {np.mean(losses):.4f} - "
            f"val_loss: {val_loss:.4f} - accuracy: {val_accuracy:.4%}"
        )

    # 保存纯 NumPy 权重和示例预测，再生成可交互的 Excel 推理工作簿。
    model.save(args.model)
    sample = x_test[0]
    probability = model.predict(sample)
    print(
        f"Saved NumPy weights: {args.model}\n"
        f"Example prediction: {int(probability.argmax())} "
        f"(confidence {probability.max():.4%})"
    )
    output = args.output or "mnist_numpy_cnn.xlsx"
    export_excel(
        model,
        output,
        sample=sample,
        val_accuracy=val_accuracy,
        sample_label=int(y_test[0]),
    )
    print(f"Saved Excel calculator: {output}")


def parse_args():
    """定义命令行参数，便于课堂演示时缩小数据量或调整训练设置。"""
    parser = argparse.ArgumentParser(
        description="Train a teaching CNN with NumPy and export its Excel inference graph."
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dataset", default=None, help="Path to an MNIST NPZ file.")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional small subset for a quick teaching/demo run.",
    )
    parser.add_argument("--model", default="mnist_numpy_cnn.npz")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
