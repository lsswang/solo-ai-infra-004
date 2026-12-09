"""窗口几何：窗口元数据、实体像素身份与有效像素映射。

窗口画布中只有 ``valid_box`` 内的像素来自本次扫描（有效像素），盒外是补齐区，
可能残留旧像素；归档时补齐像素一律忽略。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, NamedTuple

TILE_SIZE = 96
# SQLite 主键编码基数（坐标恒小于 1000）
_KEY_BASE = 1000


class PixelKey(NamedTuple):
    """一块瓷片上的一个实体像素。"""

    station: int
    tile_id: int
    y: int
    x: int

    def encode(self) -> int:
        return ((self.station * _KEY_BASE + self.tile_id) * _KEY_BASE + self.y) * _KEY_BASE + self.x

    @staticmethod
    def decode(code: int) -> "PixelKey":
        x = code % _KEY_BASE
        code //= _KEY_BASE
        y = code % _KEY_BASE
        code //= _KEY_BASE
        tile_id = code % _KEY_BASE
        station = code // _KEY_BASE
        return PixelKey(station, tile_id, y, x)


@dataclass(frozen=True)
class Window:
    """一份扫描窗口的元数据（不含像素数据）。

    Attributes
    ----------
    station, tile_id:
        工位与瓷片号；两者共同确定实体瓷片。
    window_index:
        该瓷片窗口集合内的窗口号（同一物理扫描位置的不同采集版本共用此号）。
    origin_y, origin_x:
        窗口左上角在 96×96 砖面坐标系中的原点；靠边窗口被裁掉时原点可以为负，
        此时画布坐标与砖面坐标存在偏移。
    valid_box:
        ``(y0, x0, y1, x1)``，画布上有效像素的半开区间；盒外为补齐区。
    canvas_h, canvas_w:
        画布尺寸（靠边窗口比中间窗口窄，尺寸不一）。
    acquisition_version:
        采集版本号，单调递增；版本较旧的迟到结果必须被拒绝。
    """

    station: int
    tile_id: int
    window_index: int
    origin_y: int
    origin_x: int
    valid_box: tuple[int, int, int, int]
    canvas_h: int
    canvas_w: int
    acquisition_version: int = 1

    @property
    def uid(self) -> tuple[int, int, int]:
        return (self.station, self.tile_id, self.window_index)

    @property
    def uid_code(self) -> int:
        """窗口号的紧凑整数编码，供存储热路径替代字符串窗口 ID。"""
        return (self.station * _KEY_BASE + self.tile_id) * _KEY_BASE + self.window_index

    @property
    def window_id(self) -> str:
        return uid_code_to_window_id(self.uid_code)

    def tile_box(self) -> tuple[int, int, int, int]:
        """有效像素映射到砖面坐标后的半开区间 ``(ty0, tx0, ty1, tx1)``。"""
        y0, x0, y1, x1 = self.valid_box
        return (
            self.origin_y + y0,
            self.origin_x + x0,
            self.origin_y + y1,
            self.origin_x + x1,
        )


def uid_code_to_window_id(uid_code: int) -> str:
    """``uid_code`` 的逆编码，得到形如 ``s1_t07_w12`` 的窗口标识。"""
    window_index = uid_code % _KEY_BASE
    rest = uid_code // _KEY_BASE
    tile_id = rest % _KEY_BASE
    station = rest // _KEY_BASE
    return f"s{station}_t{tile_id:02d}_w{window_index:02d}"


def iter_valid_pixels(window: Window) -> Iterator[tuple[PixelKey, int, int, int, int]]:
    """遍历窗口的全部有效像素。

    生成 ``(实体像素键, 砖面 y, 砖面 x, 画布 y, 画布 x)``；补齐区像素不会出现。
    """
    y0, x0, y1, x1 = window.valid_box
    # 边界自检：有效盒必须落在画布内（允许空盒：全补齐窗口没有有效像素），
    # 且映射后整体落在 96×96 砖面内。
    if not (0 <= y0 <= y1 <= window.canvas_h and 0 <= x0 <= x1 <= window.canvas_w):
        raise ValueError(f"窗口 {window.window_id} 的有效盒越界: {window.valid_box}")
    ty0, tx0, ty1, tx1 = window.tile_box()
    if not (0 <= ty0 and ty1 <= TILE_SIZE and 0 <= tx0 and tx1 <= TILE_SIZE):
        raise ValueError(f"窗口 {window.window_id} 映射越出砖面: {window.tile_box()}")
    for cy in range(y0, y1):
        ty = window.origin_y + cy
        for cx in range(x0, x1):
            tx = window.origin_x + cx
            yield PixelKey(window.station, window.tile_id, ty, tx), ty, tx, cy, cx


def expected_coverage(windows: list[Window]) -> set[PixelKey]:
    """按实际坐标逐个归档合法窗口，得到应当出分的实体像素集合（单窗口参考口径）。"""
    covered: set[PixelKey] = set()
    for w in windows:
        for key, *_ in iter_valid_pixels(w):
            covered.add(key)
    return covered
