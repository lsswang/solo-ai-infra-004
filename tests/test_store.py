"""存储状态机、复核与版本治理测试。"""

import numpy as np
import pytest

from tileqc.geometry import PixelKey, Window
from tileqc.model import build_classifier, score_canvas
from tileqc.pipeline import InferenceTask, run_sequential
from tileqc.store import PixelState, StaleResultError, Store


def _register_and_run(windows, canvases):
    store = Store(":memory:")
    store.register_all(windows)
    run_sequential(store, [InferenceTask(w, canvases[w.uid]) for w in windows])
    return store


def test_overlap_consistent_merges_and_dispute_sources(overlap_case, model):
    windows, canvases = overlap_case
    wa, wb, pad_win = windows
    store = _register_and_run(windows, canvases)
    # 一致的重叠像素 (2,2) 只有一份分数；被改写的 (3,3) 进入复核并带两个来源。
    consistent = store.get_pixel(0, 0, 2, 2)
    assert consistent.state in (PixelState.SCORED, PixelState.PARTIAL)
    assert len(consistent.sources) == 2
    assert len({s.score for s in consistent.sources}) == 1

    dispute = store.get_pixel(0, 0, 3, 3)
    assert dispute.state is PixelState.DISPUTE
    assert {s.window_id for s in dispute.sources} == {wa.window_id, wb.window_id}
    assert len({s.score for s in dispute.sources}) == 2

    # 全补齐窗口零归档。
    assert store.conn.execute(
        "SELECT COUNT(*) FROM observations WHERE window_id=?", (pad_win.window_id,)
    ).fetchone()[0] == 0

    # 其余位置继续出分，没有被争议拖累。
    plain = store.get_pixel(0, 0, 0, 0)
    assert plain.state in (PixelState.SCORED, PixelState.PARTIAL)
    assert plain.score is not None


def test_cross_station_identical_tile_id_never_merges():
    model = build_classifier()
    rng = np.random.default_rng(1)
    w0 = Window(0, 5, 0, 0, 0, (0, 0, 4, 4), 4, 4)
    w1 = Window(1, 5, 0, 0, 0, (0, 0, 4, 4), 4, 4)
    c0 = rng.integers(10, 200, (4, 4), dtype=np.uint8)
    c1 = rng.integers(10, 200, (4, 4), dtype=np.uint8)
    store = Store(":memory:")
    store.register_all([w0, w1])
    store.apply_result(w0, score_canvas(model, c0), c0)
    store.apply_result(w1, score_canvas(model, c1), c1)
    v0 = store.get_pixel(0, 5, 1, 1)
    v1 = store.get_pixel(1, 5, 1, 1)
    assert all(s.window_id.startswith("s0_") for s in v0.sources)
    assert all(s.window_id.startswith("s1_") for s in v1.sources)
    assert v0.score != v1.score


def test_version_replace_only_touches_affected_pixels(overlap_case, model):
    windows, canvases = overlap_case
    wa = windows[0]
    store = _register_and_run(windows, canvases)
    before = {k: store.get_pixel(*k) for k in
              (PixelKey(0, 0, y, x) for y in range(6) for x in range(5))}

    new_canvas = canvases[wa.uid].copy()
    new_canvas[1, 1] = np.uint8((int(new_canvas[1, 1]) + 101) % 256)
    new_win = Window(wa.station, wa.tile_id, wa.window_index, wa.origin_y, wa.origin_x,
                     wa.valid_box, wa.canvas_h, wa.canvas_w, acquisition_version=2)
    canvases[new_win.uid] = new_canvas
    store.replace_window(wa, new_win)
    store.apply_result(new_win, score_canvas(model, new_canvas), new_canvas)

    affected = PixelKey(0, 0, 1, 1)
    changed = [k for k, v in before.items()
               if (store.get_pixel(*k).score, store.get_pixel(*k).state) != (v.score, v.state)]
    assert changed == [affected]
    assert store.current_version(wa.uid) == 2

    # 旧版本迟到必须被拒绝，且不能改变任何状态。
    disputes_before = {p.pixel for p in store.disputes()}
    with pytest.raises(StaleResultError):
        store.apply_result(wa, score_canvas(model, canvases[wa.uid]), canvases[wa.uid])
    assert {p.pixel for p in store.disputes()} == disputes_before
    stale = [r for r in store.arrival_log() if r[3] == "STALE_VERSION"]
    assert stale and stale[0][2] == 0


def test_dispute_is_not_overwritten_by_late_result(overlap_case, model):
    windows, canvases = overlap_case
    store = _register_and_run(windows, canvases)
    dispute = store.get_pixel(0, 0, 3, 3)
    assert dispute.state is PixelState.DISPUTE
    # 任意已注册窗口的重复送达（幂等）与迟到旧版本都不能清掉争议。
    wa = windows[0]
    store.apply_result(wa, score_canvas(model, canvases[wa.uid]), canvases[wa.uid])
    assert store.get_pixel(0, 0, 3, 3).state is PixelState.DISPUTE
    with pytest.raises(StaleResultError):
        old = Window(wa.station, wa.tile_id, wa.window_index, wa.origin_y, wa.origin_x,
                     wa.valid_box, wa.canvas_h, wa.canvas_w, acquisition_version=0)
        store.apply_result(old, score_canvas(model, canvases[wa.uid]), canvases[wa.uid])
    assert store.get_pixel(0, 0, 3, 3).state is PixelState.DISPUTE


def test_persistence_reopen(tmp_path, overlap_case):
    windows, canvases = overlap_case
    db = str(tmp_path / "tile.db")
    store = Store(db)
    store.register_all(windows)
    run_sequential(store, [InferenceTask(w, canvases[w.uid]) for w in windows])
    view = store.get_pixel(0, 0, 3, 3)
    assert view.state is PixelState.DISPUTE
    store.close()

    reopened = Store(db)
    again = reopened.get_pixel(0, 0, 3, 3)
    assert again.state is PixelState.DISPUTE
    assert len(again.sources) == 2
    assert reopened.storage_bytes() > 0
    reopened.close()


def test_unknown_window_rejected():
    store = Store(":memory:")
    w = Window(0, 0, 0, 0, 0, (0, 0, 2, 2), 2, 2)
    canvas = np.zeros((2, 2), dtype=np.uint8)
    from tileqc.store import UnknownWindowError
    with pytest.raises(UnknownWindowError):
        store.apply_result(w, np.zeros((2, 2)), canvas)
