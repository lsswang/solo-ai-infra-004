"""复核视图、覆盖面、等待时间与存储量测试。"""

from tileqc.pipeline import InferenceTask, run_sequential
from tileqc.review import coverage_report, describe_pixel, pixel_wait_seconds
from tileqc.store import PixelState, Store


def _populated_store(dataset):
    store = Store(":memory:")
    store.register_all(dataset.windows)
    run_sequential(store, [InferenceTask(w, dataset.canvases[w.uid]) for w in dataset.windows])
    return dataset, store


def test_coverage_report_counts_and_fraction(dataset):
    ds, store = _populated_store(dataset)
    report = coverage_report(store)
    assert report.expected_pixels == 16 * 96 * 96
    assert report.scored_pixels + report.dispute_pixels == report.expected_pixels
    assert report.partial_pixels == report.pending_pixels == 0
    assert report.verified_fraction < 1.0  # 有争议像素，已核不是 100%
    assert report.verified_fraction > 0.99


def test_describe_dispute_lists_sources(dataset):
    ds, store = _populated_store(dataset)
    station, tile_id, y, x = ds.disagreements[0]["key"]
    text = describe_pixel(store, station, tile_id, y, x)
    assert "DISPUTE" in text
    assert "s0_t" in text or "s1_t" in text
    assert text.count("来源") >= 2 or text.count("score=") >= 2


def test_pixel_wait_seconds_non_negative(dataset):
    ds, store = _populated_store(dataset)
    key = ds.disagreements[0]["key"]
    from tileqc.geometry import PixelKey
    wait = pixel_wait_seconds(store, PixelKey(*key))
    assert wait is not None and wait >= 0.0


def test_pending_pixel_lookup():
    store = Store(":memory:")
    view = store.get_pixel(0, 0, 0, 0)
    assert view.state is PixelState.PENDING and view.sources == ()
    assert "暂无有效观测" in describe_pixel(store, 0, 0, 0, 0)


def test_storage_bytes_on_disk(tmp_path, dataset):
    ds = dataset
    path = str(tmp_path / "q.db")
    store = Store(path)
    store.register_all(ds.windows)
    run_sequential(store, [InferenceTask(w, ds.canvases[w.uid]) for w in ds.windows])
    assert store.storage_bytes() > 10_000  # 真实落盘量可查
    store.close()
