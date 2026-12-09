"""合成扫描数据：8 块 96×96 瓷片 × 2 工位，每块 ≥12 份窗口。

生成特征（对应质检站描述的全部现象）：
* 4×4 窗口网格、步长 24，相邻窗口实质重叠（最小重叠 8 像素）；
* 窗口名义尺寸在 {32, 36} 间轮转，最后一行/列越出砖面的画布尾部是补齐区，
  靠边窗口比中间窗口窄（有效盒在画布内缩）；
* 边缘窗口在朝向邻居的一侧预留 4 像素非零补齐带，被让掉的砖面条带由
  重叠邻居覆盖，保证 96×96 砖面全覆盖；
* 画布补齐区填入非零旧像素（固定图案 + 轻微变化），单看窗口难以与真数据区分；
* 每块砖追加一份全部补齐的窗口（有效盒为空）；
* 每块砖的指定重叠像素注入内容不一致，制造复核；
* 两个工位使用相同瓷片号，但砖面内容互相独立；
* 每个工位 0 号砖都有一个含靠边位置的窗口（工位 0 亮块在有效区、工位 1
  亮块落在补齐带），作为"靠边瑕疵会不会贴到另一块同号瓷片"的对照。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import TILE_SIZE, Window, expected_coverage

TILE_IDS = tuple(range(8))
STATIONS = (0, 1)
GRID = 4
# 网格名义步长 24，窗口名义尺寸轮转；全部 ≥28，保证相邻窗口重叠 4–12 像素。
NOMINAL_SIZES = (32, 36, 32, 36)
PAD_BASE = 123
ALL_PAD_INDEX = 99


@dataclass
class SyntheticDataset:
    """一次合成扫描的全部产物。"""

    tile_images: dict[tuple[int, int], np.ndarray]
    windows: list[Window]
    canvases: dict[tuple[int, int, int], np.ndarray]
    # 注入的重叠不一致：实体像素 -> (窗口号 A, 窗口号 B, 原值, 被改成的值)
    disagreements: list[dict]
    # 同号瓷片对照：工位 0 的边缘瑕疵实体像素，及两个对照窗口
    cross_station_control: dict
    all_pad_window_ids: list[str] = field(default_factory=list)


def _tile_rng(station: int, tile_id: int) -> np.random.Generator:
    return np.random.default_rng(1000 + station * 100 + tile_id)


def _make_tile_image(station: int, tile_id: int) -> np.ndarray:
    rng = _tile_rng(station, tile_id)
    yy, xx = np.mgrid[0:TILE_SIZE, 0:TILE_SIZE]
    base = 40 + 30 * np.sin(xx / 11.0 + tile_id) + 25 * np.cos(yy / 13.0 + station)
    noise = rng.normal(0, 6, (TILE_SIZE, TILE_SIZE))
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    # 两处确定性瑕疵（一块靠边、一块居中）。
    img[4:9, 8:14] = np.clip(img[4:9, 8:14].astype(int) + 110, 0, 255).astype(np.uint8)
    img[60:66, 60:67] = np.clip(img[60:66, 60:67].astype(int) - 45, 0, 255).astype(np.uint8)
    return img


def _pad_canvas(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """非零补齐：确定性斜纹加噪声，保证补齐区没有零像素。"""
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = PAD_BASE + ((yy * 7 + xx * 13) % 37) + rng.integers(0, 9, (h, w))
    return np.clip(pattern, 1, 255).astype(np.uint8)


def _grid_origins() -> list[tuple[int, int]]:
    """4×4 规则网格原点（步长 24）。

    名义尺寸最小 32，相邻窗口至少 8 像素重叠、绝不留缝；最后一行/列从 64
    起步，越出砖面的部分由有效盒交集裁掉，保证 96×96 全覆盖。
    """
    rows = (0, 24, 48, 64)
    return [(rows[gy], rows[gx]) for gy in range(GRID) for gx in range(GRID)]


# 边缘窗口在画布内部预留的补齐带宽（像素），小于最小重叠 8。
EDGE_BAND = 4


def _paint_canvas(tile: np.ndarray, origin_y: int, origin_x: int, h: int, w: int,
                  valid_box: tuple[int, int, int, int], rng: np.random.Generator) -> np.ndarray:
    canvas = _pad_canvas(h, w, rng)
    y0, x0, y1, x1 = valid_box
    for cy in range(y0, y1):
        ty = origin_y + cy
        for cx in range(x0, x1):
            tx = origin_x + cx
            canvas[cy, cx] = tile[ty, tx]
    return canvas


def build_dataset() -> SyntheticDataset:
    windows: list[Window] = []
    canvases: dict[tuple[int, int, int], np.ndarray] = {}
    tile_images: dict[tuple[int, int], np.ndarray] = {}
    disagreements: list[dict] = []
    all_pad_ids: list[str] = []
    origins = _grid_origins()

    for station in STATIONS:
        for tile_id in TILE_IDS:
            tile = _make_tile_image(station, tile_id)
            tile_images[(station, tile_id)] = tile
            rng = np.random.default_rng(9000 + station * 200 + tile_id * 7)

            for idx, (oy, ox) in enumerate(origins):
                gy, gx = divmod(idx, GRID)
                size = NOMINAL_SIZES[idx % len(NOMINAL_SIZES)]
                h = w = size
                # 先取画布矩形与砖面矩形的交集（越界尾部自动成为补齐区）。
                vy0 = vx0 = 0
                vy1, vx1 = min(size, TILE_SIZE - oy), min(size, TILE_SIZE - ox)
                # 边缘窗口在 *朝向邻居* 的一侧把画布内缩 EDGE_BAND 列/行，
                # 内缩部分成为非零补齐带；被让掉的砖面条带落在与邻居的
                # 重叠区内（最小重叠 8 > EDGE_BAND），由邻居窗口覆盖。
                if gy == 0:
                    vy1 -= EDGE_BAND           # 顶边窗：底部补齐带
                if gy == GRID - 1:
                    vy0 += EDGE_BAND           # 底边窗：顶部补齐带
                if gx == 0:
                    vx1 -= EDGE_BAND           # 左边窗：右侧补齐带
                if gx == GRID - 1:
                    vx0 += EDGE_BAND           # 右边窗：左侧补齐带
                origin_y, origin_x = oy, ox
                valid_box = (vy0, vx0, vy1, vx1)
                win = Window(station, tile_id, idx, origin_y, origin_x,
                             valid_box, h, w, acquisition_version=1)
                canvas = _paint_canvas(tile, origin_y, origin_x, h, w, valid_box, rng)
                windows.append(win)
                canvases[win.uid] = canvas

            # 全补齐窗口：有效盒为空，整张画布都是非零旧像素。
            pad_win = Window(station, tile_id, ALL_PAD_INDEX, 0, 0, (0, 0, 0, 0),
                             24, 24, acquisition_version=1)
            pad_canvas = _pad_canvas(24, 24, rng)
            windows.append(pad_win)
            canvases[pad_win.uid] = pad_canvas
            all_pad_ids.append(pad_win.window_id)

            # 在窗口 5 与窗口 6 的重叠区选一个实体像素，改写窗口 6 的对应画布像素。
            w_a = next(w for w in windows if w.uid == (station, tile_id, 5))
            w_b = next(w for w in windows if w.uid == (station, tile_id, 6))
            box_a = w_a.tile_box()
            box_b = w_b.tile_box()
            oy = max(box_a[0], box_b[0]) + 2
            ox = max(box_a[1], box_b[1]) + 2
            assert box_a[0] <= oy < box_a[2] and box_b[0] <= oy < box_b[2]
            assert box_a[1] <= ox < box_a[3] and box_b[1] <= ox < box_b[3]
            canvas_b = canvases[w_b.uid]
            cy = oy - w_b.origin_y
            cx = ox - w_b.origin_x
            original = int(canvas_b[cy, cx])
            changed = int(np.uint8(original + 97 if original < 128 else original - 97))
            canvas_b[cy, cx] = changed
            disagreements.append({
                "key": (station, tile_id, oy, ox),
                "window_a": 5,
                "window_b": 6,
                "gray_a": int(tile[oy, ox]),
                "gray_b": changed,
            })

    # 全覆盖自检：每个工位的每块砖 9216 个实体像素都至少被一份合法窗口覆盖。
    covered = expected_coverage(windows)
    for station in STATIONS:
        for tile_id in TILE_IDS:
            n = sum(1 for k in covered if k.station == station and k.tile_id == tile_id)
            assert n == TILE_SIZE * TILE_SIZE, f"工位{station} 砖{tile_id} 覆盖不全: {n}"

    # 同号瓷片对照：两块 0 号砖各取右上窗口（idx=3）。
    #   - 工位 0：亮瑕疵写在有效区内，映射到靠边实体像素，必须正常出分；
    #   - 工位 1：亮值写在同一窗口的左侧补齐带内，必须零归档、绝不串到
    #     工位 0 的同号瓷片或任何实体像素上。
    w0 = next(w for w in windows if w.uid == (0, 0, 3))
    w1 = next(w for w in windows if w.uid == (1, 0, 3))
    c0 = canvases[w0.uid].copy()
    c1 = canvases[w1.uid].copy()
    valid_y, valid_x = 2, w0.valid_box[1] + 1
    assert w0.valid_box[0] <= valid_y < w0.valid_box[2] and w0.valid_box[1] <= valid_x < w0.valid_box[3]
    pad_y, pad_x = 2, w1.valid_box[1] - 1
    assert pad_x < w1.valid_box[1]  # 确实落在补齐带
    c0[valid_y, valid_x] = 250
    c1[pad_y, pad_x] = 250
    canvases[w0.uid] = c0
    canvases[w1.uid] = c1
    control = {
        "station0_window": w0.window_id,
        "station1_window": w1.window_id,
        "station0_key": (0, 0, w0.origin_y + valid_y, w0.origin_x + valid_x),
        "station1_pad_canvas_xy": (pad_y, pad_x),
    }

    return SyntheticDataset(tile_images, windows, canvases, disagreements, control, all_pad_ids)
