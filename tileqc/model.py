"""小型 CPU 分类器与独立 FP64 参考实现。

分类器是逐像素 MLP（等价 1×1 卷积）：输出只取决于单个像素的灰度，因此同一实体
像素落在任意窗口的任意位置，推理结果都 bit 一致——重叠区的一致性差异只会来自
窗口内容本身，不会来自卷积的边界填充或位置。

网络全程使用 float64；参考实现不依赖 PyTorch，用纯 Python 浮点重算同一组权重。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

MODEL_SEED = 20261209
HIDDEN = 16


class PixelMLP(nn.Module):
    """1 → 16 → 16 → 2 的逐像素分类网络（1×1 卷积实现）。"""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(1, HIDDEN, kernel_size=1, dtype=torch.float64)
        self.fc2 = nn.Conv2d(HIDDEN, HIDDEN, kernel_size=1, dtype=torch.float64)
        self.fc3 = nn.Conv2d(HIDDEN, 2, kernel_size=1, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)  # logits，softmax 在推理处做（稳定版）


def build_classifier(seed: int = MODEL_SEED) -> PixelMLP:
    """构造权重确定的分类器（eval 模式、float64）。"""
    g = torch.Generator().manual_seed(seed)
    model = PixelMLP()
    with torch.no_grad():
        for layer in (model.fc1, model.fc2, model.fc3):
            layer.weight.copy_(torch.empty(layer.weight.shape, dtype=torch.float64).normal_(0.0, 0.6, generator=g))
            layer.bias.copy_(torch.empty(layer.bias.shape, dtype=torch.float64).normal_(0.0, 0.2, generator=g))
    model.eval()
    return model


def _stable_softmax_class1(logits: torch.Tensor) -> torch.Tensor:
    """对通道维做稳定 softmax，返回类别 1 的概率。"""
    m = torch.max(logits, dim=1, keepdim=True).values
    ex = torch.exp(logits - m)
    return ex[:, 1:2] / torch.sum(ex, dim=1, keepdim=True)


def score_canvas(model: PixelMLP, canvas: np.ndarray) -> np.ndarray:
    """对整张画布推理，返回与画布同形的 float64 瑕疵分数图。

    调用方只应采信有效像素盒内的分数；补齐区同样被推理，但不会被归档。
    """
    if canvas.dtype != np.uint8:
        raise ValueError("画布必须是 uint8 灰度图")
    x = torch.from_numpy(canvas.astype(np.float64, copy=True) / 255.0).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        prob = _stable_softmax_class1(logits)
    return prob.squeeze(0).squeeze(0).numpy().astype(np.float64, copy=True)


class FP64Reference:
    """不依赖 PyTorch 的纯 Python FP64 参考，逐像素复现分类器。"""

    def __init__(self, model: PixelMLP) -> None:
        def grab(layer: nn.Conv2d) -> tuple[list[list[float]], list[float]]:
            w = layer.weight.detach().to(torch.float64).reshape(layer.out_channels, layer.in_channels)
            b = layer.bias.detach().to(torch.float64)
            return w.tolist(), b.tolist()

        self.w1, self.b1 = grab(model.fc1)
        self.w2, self.b2 = grab(model.fc2)
        self.w3, self.b3 = grab(model.fc3)

    @staticmethod
    def _linear(x: list[float], w: list[list[float]], b: list[float]) -> list[float]:
        return [bias + sum(wi * xi for wi, xi in zip(row, x)) for row, bias in zip(w, b)]

    def score(self, gray: int) -> float:
        """单个灰度值（0–255）的参考分数。"""
        x = [gray / 255.0]
        h1 = [math.tanh(v) for v in self._linear(x, self.w1, self.b1)]
        h2 = [math.tanh(v) for v in self._linear(h1, self.w2, self.b2)]
        logits = self._linear(h2, self.w3, self.b3)
        m = max(logits)
        e0 = math.exp(logits[0] - m)
        e1 = math.exp(logits[1] - m)
        return e1 / (e0 + e1)
