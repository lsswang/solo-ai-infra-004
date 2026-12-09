"""三条 CPU 推理链路，结果统一回主进程按实体像素归档。

* ``run_sequential``：逐窗口取数 → 推理 → 合并；
* ``run_mixed_batch``：按画布尺寸分组混批推理（批次内一次性前向）；
* ``run_workers``：两个 CPU 工作进程乱序返回，主进程按实际到达顺序归档。

工作进程只做推理，不接触数据库，避免跨进程写库。
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .geometry import Window
from .model import build_classifier, score_canvas
from .store import Store

# 工作进程内懒加载的模型（spawn 后每个进程各自构建同一份确定性权重）。
_WORKER_MODEL = None


def _worker_model():
    global _WORKER_MODEL
    if _WORKER_MODEL is None:
        _WORKER_MODEL = build_classifier()
    return _WORKER_MODEL


def _worker_infer(payload: tuple) -> tuple:
    """子进程入口：输入 (uid, version, 画布, 延迟, 序号)，原样回传并附分数图。"""
    uid, version, canvas, delay, seq = payload
    if delay:
        time.sleep(delay)
    model = _worker_model()
    score_map = score_canvas(model, canvas)
    return uid, version, canvas, score_map, seq


@dataclass(frozen=True)
class InferenceTask:
    window: Window
    canvas: np.ndarray
    delay: float = 0.0  # 仅用于工作进程乱序/迟到演示


@dataclass(frozen=True)
class InferenceResult:
    window: Window
    canvas: np.ndarray
    score_map: np.ndarray
    seq: int


def _find_window(windows: Sequence[Window], uid: tuple[int, int, int], version: int) -> Window:
    for w in windows:
        if w.uid == uid and w.acquisition_version == version:
            return w
    raise KeyError(f"找不到窗口 {uid} v{version}")


def _apply(store: Store, result: InferenceResult) -> dict:
    return store.apply_result(result.window, result.score_map, result.canvas, autocommit=False)


def run_sequential(store: Store, tasks: Sequence[InferenceTask]) -> list[dict]:
    """逐份：一份窗口完整走完取数、推理、归档再处理下一份。"""
    model = build_classifier()
    summaries: list[dict] = []
    for seq, task in enumerate(tasks):
        score_map = score_canvas(model, task.canvas)
        summaries.append(_apply(store, InferenceResult(task.window, task.canvas, score_map, seq)))
    store.commit_batch()
    return summaries


def run_mixed_batch(store: Store, tasks: Sequence[InferenceTask], max_batch: int = 32) -> list[dict]:
    """按画布尺寸混批：同尺寸窗口堆叠成批次一次前向，再逐份归档。"""
    import torch

    model = build_classifier()
    groups: dict[tuple[int, int], list[InferenceTask]] = {}
    for task in tasks:
        groups.setdefault((task.canvas.shape), []).append(task)

    summaries: list[dict] = []
    seq = 0
    for shape in sorted(groups):
        group = groups[shape]
        for start in range(0, len(group), max_batch):
            chunk = group[start:start + max_batch]
            batch = np.stack([t.canvas.astype(np.float64) / 255.0 for t in chunk])
            tensor = torch.from_numpy(batch).unsqueeze(1)  # (N,1,H,W)
            with torch.no_grad():
                logits = model(tensor)
                m = torch.max(logits, dim=1, keepdim=True).values
                ex = torch.exp(logits - m)
                probs = (ex[:, 1:2] / torch.sum(ex, dim=1, keepdim=True)).squeeze(1).numpy()
            for task, score_map in zip(chunk, probs):
                summaries.append(
                    _apply(store, InferenceResult(task.window, task.canvas, score_map, seq))
                )
                seq += 1
    store.commit_batch()
    return summaries


def run_workers(
    store: Store,
    tasks: Sequence[InferenceTask],
    n_workers: int = 2,
    pool: "mp.pool.Pool | None" = None,
) -> list[dict]:
    """两个 CPU 工作进程推理；任务带不同延迟，按完成顺序（乱序）归档。"""
    own_pool = pool is None
    if own_pool:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(processes=n_workers)
    try:
        payloads = [
            (t.window.uid, t.window.acquisition_version, t.canvas, t.delay, i)
            for i, t in enumerate(tasks)
        ]
        summaries: list[dict] = []
        windows = [t.window for t in tasks]
        for uid, version, canvas, score_map, seq in pool.imap_unordered(_worker_infer, payloads):
            window = _find_window(windows, uid, version)
            summaries.append(_apply(store, InferenceResult(window, canvas, score_map, seq)))
    finally:
        if own_pool:
            pool.close()
            pool.join()
    store.commit_batch()
    return summaries


def make_tasks(windows: Sequence[Window], canvases: dict, delay_sampler: Callable[[int], float] | None = None
               ) -> list[InferenceTask]:
    """由窗口与画布构造任务列表；delay_sampler 可给工作进程模式制造乱序。"""
    tasks: list[InferenceTask] = []
    for i, w in enumerate(windows):
        delay = delay_sampler(i) if delay_sampler else 0.0
        tasks.append(InferenceTask(w, canvases[w.uid], delay))
    return tasks
