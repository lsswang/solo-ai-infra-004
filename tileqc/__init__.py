"""tileqc —— 瓷片扫描窗口的本地批推理与复核流程。

核心约定
========
* 实体像素身份 ``(station, tile_id, ty, tx)``：工位和瓷片号共同标识一块瓷片，
  两个工位的同号瓷片是不同实体，绝不能互相归档。
* 每份窗口只把 *有效像素范围* 内的像素映射回砖面坐标；补齐区（旧像素）不产生观测。
* 同一实体像素的多份观测：值一致则合用一份结果；值不一致则该像素进入复核，
  其余像素继续正常出分。
"""

from .geometry import Window, PixelKey, iter_valid_pixels, expected_coverage
from .model import build_classifier, score_canvas, FP64Reference
from .store import PixelState, Store
from .pipeline import run_sequential, run_mixed_batch, run_workers, InferenceTask, InferenceResult

__all__ = [
    "Window",
    "PixelKey",
    "iter_valid_pixels",
    "expected_coverage",
    "build_classifier",
    "score_canvas",
    "FP64Reference",
    "PixelState",
    "Store",
    "InferenceTask",
    "InferenceResult",
    "run_sequential",
    "run_mixed_batch",
    "run_workers",
]
