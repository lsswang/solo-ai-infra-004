"""几何与身份键测试。"""

import numpy as np
import pytest

from tileqc.geometry import PixelKey, TILE_SIZE, Window, iter_valid_pixels, expected_coverage
from tileqc.synthetic import build_dataset, ALL_PAD_INDEX


def test_pixel_key_roundtrip():
    key = PixelKey(1, 7, 42, 95)
    assert PixelKey.decode(key.encode()) == key
    # 同号瓷片跨工位必须是不同实体。
    assert PixelKey(0, 3, 1, 1).encode() != PixelKey(1, 3, 1, 1).encode()


def test_iter_valid_pixels_skips_padding():
    w = Window(0, 0, 0, 0, 0, (1, 1, 3, 3), 5, 5)
    pts = list(iter_valid_pixels(w))
    assert len(pts) == 4
    coords = {(k.y, k.x) for k, *_ in pts}
    assert coords == {(1, 1), (1, 2), (2, 1), (2, 2)}


def test_all_pad_window_has_no_valid_pixels():
    w = Window(0, 0, ALL_PAD_INDEX, 0, 0, (0, 0, 0, 0), 24, 24)
    assert list(iter_valid_pixels(w)) == []


def test_invalid_box_rejected():
    with pytest.raises(ValueError):
        list(iter_valid_pixels(Window(0, 0, 0, 0, 0, (0, 0, 6, 6), 5, 5)))


def test_synthetic_full_coverage_and_overlap():
    ds = build_dataset()
    covered = expected_coverage(ds.windows)
    assert len(covered) == 2 * 8 * TILE_SIZE * TILE_SIZE
    import collections
    cnt = collections.Counter()
    for w in ds.windows:
        for key, *_ in iter_valid_pixels(w):
            cnt[key] += 1
    assert max(cnt.values()) > 1
    assert any(v > 1 for v in cnt.values())


def test_every_tile_has_at_least_12_windows():
    ds = build_dataset()
    import collections
    per_tile = collections.Counter((w.station, w.tile_id) for w in ds.windows)
    assert min(per_tile.values()) >= 12


def test_padding_is_nonzero():
    ds = build_dataset()
    for w in ds.windows:
        canvas = ds.canvases[w.uid]
        y0, x0, y1, x1 = w.valid_box
        mask = np.ones_like(canvas, dtype=bool)
        mask[y0:y1, x0:x1] = False
        pad = canvas[mask]
        assert pad.size == 0 or pad.min() > 0
