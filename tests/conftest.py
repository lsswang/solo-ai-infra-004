"""共享测试夹具：小型重叠窗口集与模型。"""

import numpy as np
import pytest

from tileqc.geometry import Window
from tileqc.model import build_classifier
from tileqc.synthetic import build_dataset


@pytest.fixture(scope="session")
def model():
    return build_classifier()


@pytest.fixture(scope="session")
def dataset():
    return build_dataset()


@pytest.fixture()
def overlap_case():
    """两份 6×6 窗口在砖面 (2..5, 2..5) 重叠；另带一份全补齐窗口。"""
    rng = np.random.default_rng(7)
    canvas_a = rng.integers(10, 200, size=(6, 6), dtype=np.uint8)
    canvas_b = rng.integers(10, 200, size=(6, 6), dtype=np.uint8)
    # 让重叠区内容一致：wb 原点 (2,2)，其实体 (ty,tx) 对应画布 (ty-2,tx-2)，
    # 与 wa 的画布 (ty,tx) 对齐；再单独改写一个像素制造争议。
    for ty in range(2, 6):
        for tx in range(2, 5):
            canvas_b[ty - 2, tx - 2] = canvas_a[ty, tx]
    canvas_b[3 - 2, 3 - 2] = np.uint8((int(canvas_b[1, 1]) + 123) % 256)
    # 补齐带：两窗口有效盒各内缩一列，边缘列保持非零旧像素。
    wa = Window(0, 0, 0, 0, 0, (0, 0, 6, 5), 6, 6)
    wb = Window(0, 0, 1, 2, 2, (0, 0, 4, 4), 6, 6)
    pad = Window(0, 0, 99, 0, 0, (0, 0, 0, 0), 4, 4)
    pad_canvas = np.full((4, 4), 200, dtype=np.uint8)
    canvases = {wa.uid: canvas_a, wb.uid: canvas_b, pad.uid: pad_canvas}
    return [wa, wb, pad], canvases
