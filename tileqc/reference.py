"""独立单窗口参考：不使用批处理链路，按实际坐标逐个窗口归档并以纯 FP64 打分。

参考实现不调用任何 pipeline / store 代码，只依赖几何与 FP64Reference，
用于与三条链路的结果做位置、版本、复核集合与分数的精确比对。

内存策略：绝大多数像素是 SCORED/PARTIAL，只存状态与分数；仅 DISPUTE 像素
保留完整来源元组，避免为 14.7 万个像素各自创建来源对象。
"""

from __future__ import annotations

from dataclasses import dataclass

from tileqc.geometry import PixelKey, Window, iter_valid_pixels
from tileqc.model import FP64Reference
from tileqc.store import PixelState


@dataclass(slots=True, frozen=True)
class ReferenceEntry:
    state: PixelState
    score: float | None
    expected_count: int
    # 仅 DISPUTE 非空：(window_id, version, gray, score)
    sources: tuple[tuple[str, int, int, float], ...] = ()


# 兼容旧名称。
ReferencePixel = ReferenceEntry


def build_reference(
    windows: list[Window],
    canvases: dict,
    model,
    accepted_versions: dict[tuple[int, int, int], int] | None = None,
) -> dict[PixelKey, ReferenceEntry]:
    """逐窗口、逐有效像素归档。

    ``accepted_versions`` 给出每个窗口号实际受理的采集版本（用于替换/迟到场景）；
    缺省接受窗口自带版本。全补齐窗口自然贡献空集合。
    """
    ref = FP64Reference(model)
    observations: dict[PixelKey, list[tuple[str, int, int, float]]] = {}
    expected: dict[PixelKey, int] = {}

    for window in windows:
        if accepted_versions is not None:
            accepted = accepted_versions.get(window.uid)
            if accepted is None or accepted != window.acquisition_version:
                continue
        canvas = canvases[window.uid]
        for key, ty, tx, cy, cx in iter_valid_pixels(window):
            expected[key] = expected.get(key, 0) + 1
            gray = int(canvas[cy, cx])
            score = ref.score(gray)
            observations.setdefault(key, []).append(
                (window.window_id, window.acquisition_version, gray, score)
            )

    result: dict[PixelKey, ReferenceEntry] = {}
    for key, obs in observations.items():
        scores = {o[3] for o in obs}
        if len(scores) > 1:
            entry = ReferenceEntry(
                PixelState.DISPUTE, None, expected[key], tuple(sorted(obs))
            )
        elif len(obs) >= expected[key]:
            entry = ReferenceEntry(PixelState.SCORED, obs[0][3], expected[key])
        else:
            entry = ReferenceEntry(PixelState.PARTIAL, obs[0][3], expected[key])
        result[key] = entry
    return result


def compare(store: Store, reference: dict[PixelKey, ReferenceEntry]) -> dict:
    """比对存储与参考，返回差异列表与最大分数偏差。"""
    diffs: list[str] = []
    max_abs = 0.0
    ref_keys = set(reference)
    scored = store.all_scores()
    store_disputes = {p.pixel for p in store.disputes()}

    if set(scored) != {k for k, v in reference.items() if v.state is PixelState.SCORED}:
        diffs.append("SCORED 像素集合不一致")
    if store_disputes != {k for k, v in reference.items() if v.state is PixelState.DISPUTE}:
        diffs.append("DISPUTE 像素集合不一致")

    for key, entry in reference.items():
        view = store.get_pixel(*key)
        if view.state != entry.state:
            diffs.append(f"{key}: 状态 {view.state.value} != 参考 {entry.state.value}")
            continue
        if entry.state is PixelState.SCORED:
            max_abs = max(max_abs, abs(view.score - entry.score))
        if entry.state is PixelState.DISPUTE:
            got = sorted((s.window_id, s.acquisition_version, s.gray, s.score) for s in view.sources)
            want = sorted(entry.sources)
            # 来源身份（窗口、版本、灰度）精确一致；分数按容差（torch vs 纯 FP64 可有 1 ULP）。
            if [(w, v, g) for w, v, g, _ in got] != [(w, v, g) for w, v, g, _ in want]:
                diffs.append(f"{key}: 复核来源不一致")
                continue
            for (_, _, _, gs), (_, _, _, rs) in zip(got, want):
                max_abs = max(max_abs, abs(gs - rs))
    extra = set(store.all_scores()) - ref_keys
    if extra:
        diffs.append(f"存储中出现参考没有的像素: {sorted(extra)[:5]}")
    return {"diffs": diffs, "max_abs_diff": max_abs,
            "n_reference": len(ref_keys), "n_scored": len(scored),
            "n_disputes": len(store_disputes)}
