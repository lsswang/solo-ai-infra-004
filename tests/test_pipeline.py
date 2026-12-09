"""三条推理链路与独立 FP64 参考的一致性测试。"""

import numpy as np

from tileqc.model import FP64Reference, score_canvas
from tileqc.pipeline import InferenceTask, run_mixed_batch, run_sequential, run_workers
from tileqc.reference import build_reference, compare
from tileqc.store import Store


def test_fp64_reference_matches_torch_pixelwise(model):
    ref = FP64Reference(model)
    for gray in (0, 1, 17, 96, 128, 200, 255):
        canvas = np.full((3, 3), gray, dtype=np.uint8)
        got = float(score_canvas(model, canvas)[1, 1])
        assert abs(got - ref.score(gray)) <= 1e-12


def test_three_modes_match_reference(model, dataset):
    reference = build_reference(dataset.windows, dataset.canvases, model)
    tasks = [InferenceTask(w, dataset.canvases[w.uid]) for w in dataset.windows]

    scored_keys = dispute_keys = None
    scored_values: dict = {}
    for name, runner in (
        ("sequential", lambda s: run_sequential(s, tasks)),
        ("mixed_batch", lambda s: run_mixed_batch(s, tasks)),
        ("workers", lambda s: run_workers(s, tasks, n_workers=2)),
    ):
        store = Store(":memory:")
        store.register_all(dataset.windows)
        runner(store)
        cmp_ = compare(store, reference)
        assert cmp_["diffs"] == [], (name, cmp_["diffs"])
        assert cmp_["max_abs_diff"] <= 1e-8, (name, cmp_["max_abs_diff"])
        keys = set(store.all_scores())
        dkeys = {p.pixel for p in store.disputes()}
        values = dict(store.all_scores())
        if scored_keys is None:
            scored_keys, dispute_keys, scored_values = keys, dkeys, values
        else:
            assert keys == scored_keys
            assert dkeys == dispute_keys
            for k, v in scored_values.items():
                assert abs(values[k] - v) <= 1e-12
        store.close()
        del store


def test_workers_arrival_order_can_differ(model, dataset):
    """带延迟的任务经 imap_unordered 后，归档顺序与提交顺序不同但结果不变。"""
    reference = build_reference(dataset.windows, dataset.canvases, model)
    rng = np.random.default_rng(3)
    delays = rng.permutation(np.linspace(0.0, 0.05, len(dataset.windows)))
    tasks = [InferenceTask(w, dataset.canvases[w.uid], float(d))
             for w, d in zip(dataset.windows, delays)]
    store = Store(":memory:")
    store.register_all(dataset.windows)
    run_workers(store, tasks, n_workers=2)
    order = [row[0] for row in store.arrival_log()]
    submitted = [w.window_id for w in dataset.windows]
    assert order != submitted
    assert sorted(order) == sorted(submitted)
    cmp_ = compare(store, reference)
    assert cmp_["diffs"] == [] and cmp_["max_abs_diff"] <= 1e-8


def test_all_pad_window_contributes_nothing(model, dataset):
    store = Store(":memory:")
    store.register_all(dataset.windows)
    run_sequential(store, [InferenceTask(w, dataset.canvases[w.uid]) for w in dataset.windows])
    for wid in dataset.all_pad_window_ids:
        assert store.conn.execute(
            "SELECT COUNT(*) FROM observations WHERE window_id=?", (wid,)
        ).fetchone()[0] == 0
    counts = store.state_counts()
    assert counts["SCORED"] + counts["DISPUTE"] == 16 * 96 * 96
    assert counts["PARTIAL"] == counts["PENDING"] == 0


def test_injected_disagreements_all_become_disputes(model, dataset):
    store = Store(":memory:")
    store.register_all(dataset.windows)
    run_sequential(store, [InferenceTask(w, dataset.canvases[w.uid]) for w in dataset.windows])
    dispute_keys = {p.pixel for p in store.disputes()}
    injected = {tuple(d["key"]) for d in dataset.disagreements}
    assert injected <= {(k.station, k.tile_id, k.y, k.x) for k in dispute_keys}
    for view in store.disputes():
        assert len({s.window_id for s in view.sources}) >= 2
