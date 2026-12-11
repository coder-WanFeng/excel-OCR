"""A small, educational MNIST CNN implemented with NumPy."""

import argparse
import urllib.request
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter


SEED = 42
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
EPSILON = 1e-8
MINIST_CACHE_PATH = ".cache/mnist.npz"

def set_seed(seed=SEED):
    np.random.seed(seed)





def load_mnist(path=None):
    """Load official MNIST train/test arrays; download the public NPZ once."""
    dataset_path = Path(path) if path else Path(MINIST_CACHE_PATH)
    if not dataset_path.is_file():
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MNIST to {dataset_path}...")
        urllib.request.urlretrieve(MNIST_URL, dataset_path)

    with np.load(dataset_path, allow_pickle=False) as data:
        return (
            data["x_train"],
            data["y_train"].astype(np.int64),
            data["x_test"],
            data["y_test"].astype(np.int64),
        )


def resize_to_14x14(images):
    """Average each 2x2 source block to make a 14x14 grayscale image."""
    images = images.astype(np.float32) / 255.0
    return images.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))


def prepare_mnist_14x14(path=None):
    x_train, y_train, x_test, y_test = load_mnist(path)
    return (
        resize_to_14x14(x_train)[..., np.newaxis],
        y_train,
        resize_to_14x14(x_test)[..., np.newaxis],
        y_test,
    )


def conv2d_forward(images, weights, bias):
    """Stride-1 SAME convolution using NumPy window views and matrix multiply."""
    batch, height, width, channels = images.shape
    kernel_h, kernel_w, _, output_channels = weights.shape
    pad_h, pad_w = kernel_h // 2, kernel_w // 2
    padded = np.pad(
        images,
        ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)),
    )
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_h, kernel_w), axis=(1, 2)
    )
    columns = windows.transpose(0, 1, 2, 4, 5, 3).reshape(
        batch * height * width, kernel_h * kernel_w * channels
    )
    output = columns @ weights.reshape(-1, output_channels) + bias
    output = output.reshape(batch, height, width, output_channels)
    cache = (columns, images.shape, weights.shape, pad_h, pad_w)
    return output, cache


def conv2d_backward(gradient, weights, cache):
    columns, input_shape, weight_shape, pad_h, pad_w = cache
    batch, height, width, channels = input_shape
    kernel_h, kernel_w, _, output_channels = weight_shape
    gradient_rows = gradient.reshape(-1, output_channels)
    weight_gradient = (
        columns.T @ gradient_rows
    ).reshape(weight_shape)
    bias_gradient = gradient_rows.sum(axis=0)

    column_gradient = (
        gradient_rows @ weights.reshape(-1, output_channels).T
    ).reshape(batch, height, width, kernel_h, kernel_w, channels)
    padded_gradient = np.zeros(
        (batch, height + 2 * pad_h, width + 2 * pad_w, channels),
        dtype=gradient.dtype,
    )
    for row in range(kernel_h):
        for col in range(kernel_w):
            padded_gradient[
                :, row:row + height, col:col + width, :
            ] += column_gradient[:, :, :, row, col, :]
    input_gradient = padded_gradient[
        :, pad_h:pad_h + height, pad_w:pad_w + width, :
    ]
    return input_gradient, weight_gradient, bias_gradient


def max_pool2x2_forward(values):
    batch, height, width, channels = values.shape
    out_height, out_width = height // 2, width // 2
    windows = np.lib.stride_tricks.sliding_window_view(
        values, (2, 2), axis=(1, 2)
    )[:, :out_height * 2:2, :out_width * 2:2]
    windows = windows.transpose(0, 1, 2, 4, 5, 3)
    flattened = windows.reshape(batch, out_height, out_width, 4, channels)
    argmax = flattened.argmax(axis=3)
    output = np.take_along_axis(
        flattened, argmax[:, :, :, np.newaxis, :], axis=3
    )[:, :, :, 0, :]
    return output, (values.shape, argmax)


def max_pool2x2_backward(gradient, cache):
    input_shape, argmax = cache
    _, height, width, _ = input_shape
    out_height, out_width = gradient.shape[1:3]
    batch, _, _, channels = gradient.shape
    expanded = np.zeros(
        (batch, out_height, out_width, 4, channels), dtype=gradient.dtype
    )
    for index in range(4):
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
    """Conv(8)-ReLU-Pool-Conv(16)-ReLU-Pool-FC(64)-ReLU-Softmax."""

    def __init__(self, seed=SEED):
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
        self._adam_m = {
            name: np.zeros_like(value) for name, value in self.parameters.items()
        }
        self._adam_v = {
            name: np.zeros_like(value) for name, value in self.parameters.items()
        }
        self._adam_step = 0

    @staticmethod
    def _softmax(logits):
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / exp_values.sum(axis=1, keepdims=True)

    def forward(self, images, return_cache=False):
        images = np.asarray(images, dtype=np.float32)
        if images.ndim == 2:
            images = images[np.newaxis, :, :, np.newaxis]
        elif images.ndim == 3:
            if images.shape == (14, 14, 1):
                images = images[np.newaxis, ...]
            elif images.shape[1:] == (14, 14):
                images = images[..., np.newaxis]
        if images.ndim != 4 or images.shape[1:] != (14, 14, 1):
            raise ValueError("Expected image shape (14, 14), (14, 14, 1), or (N, 14, 14, 1)")

        # Each convolution learns local image features; pooling halves the map.
        p = self.parameters
        conv1, conv1_cache = conv2d_forward(images, p["conv1_w"], p["conv1_b"])
        relu1 = np.maximum(conv1, 0)
        pool1, pool1_cache = max_pool2x2_forward(relu1)
        conv2, conv2_cache = conv2d_forward(pool1, p["conv2_w"], p["conv2_b"])
        relu2 = np.maximum(conv2, 0)
        pool2, pool2_cache = max_pool2x2_forward(relu2)
        flattened = pool2.reshape(pool2.shape[0], -1)
        dense_pre = flattened @ p["fc_w"] + p["fc_b"]
        dense = np.maximum(dense_pre, 0)
        logits = dense @ p["output_w"] + p["output_b"]
        probabilities = self._softmax(logits)
        if not return_cache:
            return probabilities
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

    def loss_and_gradients(self, images, labels):
        probabilities, cache = self.forward(images, return_cache=True)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        batch = labels.size
        loss = -np.log(
            np.maximum(probabilities[np.arange(batch), labels], EPSILON)
        ).mean()

        p = self.parameters
        # Softmax plus cross-entropy simplifies to probability minus one-hot.
        d_logits = probabilities.copy()
        d_logits[np.arange(batch), labels] -= 1
        d_logits /= batch

        gradients = {}
        gradients["output_w"] = cache["dense"].T @ d_logits
        gradients["output_b"] = d_logits.sum(axis=0)
        d_dense = d_logits @ p["output_w"].T
        d_dense *= cache["dense_pre"] > 0
        gradients["fc_w"] = cache["flattened"].T @ d_dense
        gradients["fc_b"] = d_dense.sum(axis=0)

        d_flattened = d_dense @ p["fc_w"].T
        d_pool2 = d_flattened.reshape(cache["pool2"].shape)
        d_relu2 = max_pool2x2_backward(d_pool2, cache["pool2_cache"])
        d_conv2 = d_relu2 * (cache["conv2"] > 0)
        d_pool1, gradients["conv2_w"], gradients["conv2_b"] = conv2d_backward(
            d_conv2, p["conv2_w"], cache["conv2_cache"]
        )
        d_relu1 = max_pool2x2_backward(d_pool1, cache["pool1_cache"])
        d_conv1 = d_relu1 * (cache["conv1"] > 0)
        _, gradients["conv1_w"], gradients["conv1_b"] = conv2d_backward(
            d_conv1, p["conv1_w"], cache["conv1_cache"]
        )
        return float(loss), gradients

    def train_batch(self, images, labels, learning_rate=0.001):
        loss, gradients = self.loss_and_gradients(images, labels)
        self._adam_step += 1
        beta1, beta2 = 0.9, 0.999
        for name, gradient in gradients.items():
            self._adam_m[name] *= beta1
            self._adam_m[name] += (1 - beta1) * gradient
            self._adam_v[name] *= beta2
            self._adam_v[name] += (1 - beta2) * gradient * gradient
            m_hat = self._adam_m[name] / (1 - beta1 ** self._adam_step)
            v_hat = self._adam_v[name] / (1 - beta2 ** self._adam_step)
            self.parameters[name] -= (
                learning_rate * m_hat / (np.sqrt(v_hat) + 1e-7)
            )
        return loss

    def predict(self, images, batch_size=256):
        images = np.asarray(images, dtype=np.float32)
        if images.ndim == 2 or (images.ndim == 3 and images.shape == (14, 14, 1)):
            return self.forward(images)
        return np.concatenate([
            self.forward(images[start:start + batch_size])
            for start in range(0, len(images), batch_size)
        ])

    def evaluate(self, images, labels, batch_size=256):
        labels = np.asarray(labels, dtype=np.int64)
        probabilities = self.predict(images, batch_size=batch_size)
        loss = -np.log(
            np.maximum(probabilities[np.arange(len(labels)), labels], EPSILON)
        ).mean()
        accuracy = float((probabilities.argmax(axis=1) == labels).mean())
        return float(loss), accuracy

    def save(self, path):
        np.savez_compressed(path, **self.parameters)

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(path, allow_pickle=False) as data:
            for name in model.parameters:
                model.parameters[name][...] = data[name]
        return model

    def layer_data(self):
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
    ws = workbook.create_sheet("Parameters")
    ws.sheet_view.showGridLines = False
    ws.append(["Parameter", "Value"])
    ws["A1"].font = ws["B1"].font = Font(bold=True)
    refs = {}

    def store(name, value):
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


def export_excel(model, filename, sample=None, val_accuracy=None):
    layer_data = model.layer_data()
    workbook = Workbook()
    ws = workbook.active
    ws.title = "MNIST_CNN_Calculator"
    ws.sheet_view.showGridLines = False

    image = np.zeros((14, 14), dtype=np.float32)
    if sample is not None:
        image = np.asarray(sample, dtype=np.float32).reshape(14, 14)
    for row in range(14):
        for col in range(14):
            cell = ws.cell(row + 1, col + 1, float(image[row, col]))
            cell.number_format = "0.000"
            cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.conditional_formatting.add(
        "A1:N14",
        ColorScaleRule(
            start_type="num", start_value=0, start_color="FFFFFF",
            mid_type="num", mid_value=0.5, mid_color="808080",
            end_type="num", end_value=1, end_color="000000",
        ),
    )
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
        "5. Parameters工作表存放NumPy训练得到的权重和偏置。",
    ]
    for row, text in enumerate(instructions, start=21):
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=14)
        ws.cell(row, 1, text)
        ws.cell(row, 1).alignment = Alignment(wrap_text=True, vertical="center")
    if val_accuracy is not None:
        ws.merge_cells("A27:N27")
        ws["A27"] = f"验证集准确率: {val_accuracy:.4%}"

    refs = create_parameter_store(workbook, layer_data)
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

    workbook.calculation.fullCalcOnLoad = True
    workbook.calculation.forceFullCalc = True
    workbook.calculation.calcMode = "auto"
    workbook.save(filename)
    return filename


def train(args):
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
        order = np.random.permutation(len(x_train))
        losses = []
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            losses.append(
                model.train_batch(
                    x_train[indices],
                    y_train[indices],
                    learning_rate=args.learning_rate,
                )
            )
        val_loss, val_accuracy = model.evaluate(
            x_test, y_test, batch_size=args.batch_size
        )
        print(
            f"Epoch {epoch}/{args.epochs} - "
            f"loss: {np.mean(losses):.4f} - "
            f"val_loss: {val_loss:.4f} - accuracy: {val_accuracy:.4%}"
        )

    model.save(args.model)
    sample = x_test[0]
    probability = model.predict(sample)
    print(
        f"Saved NumPy weights: {args.model}\n"
        f"Example prediction: {int(probability.argmax())} "
        f"(confidence {probability.max():.4%})"
    )
    output = args.output or "mnist_numpy_cnn.xlsx"
    export_excel(model, output, sample=sample, val_accuracy=val_accuracy)
    print(f"Saved Excel calculator: {output}")


def parse_args():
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
