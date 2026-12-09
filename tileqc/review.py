"""复核员视图：重开存储后按实体像素查询，以及等待时间、覆盖面、存储量统计。"""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import PixelKey
from .store import PixelState, Store


@dataclass(frozen=True)
class CoverageReport:
    expected_pixels: int
    scored_pixels: int
    dispute_pixels: int
    partial_pixels: int
    pending_pixels: int
    verified_fraction: float
    storage_bytes: int
    oldest_arrival: float | None
    newest_arrival: float | None

    def as_lines(self) -> list[str]:
        lines = [
            f"期望覆盖实体像素: {self.expected_pixels}",
            f"已核 SCORED: {self.scored_pixels} ({self.verified_fraction:.4%})",
            f"复核 DISPUTE: {self.dispute_pixels}",
            f"等待 PARTIAL: {self.partial_pixels}",
            f"未到 PENDING: {self.pending_pixels}",
            f"实际存储: {self.storage_bytes} 字节",
        ]
        if self.oldest_arrival is not None:
            span = self.newest_arrival - self.oldest_arrival
            lines.append(f"到达时间跨度: {span:.3f}s")
        return lines


def coverage_report(store: Store) -> CoverageReport:
    expected = store.conn.execute("SELECT COUNT(*) FROM expected_coverage").fetchone()[0]
    counts = store.state_counts()
    verified = counts[PixelState.SCORED.value]
    fraction = verified / expected if expected else 0.0
    span = store.conn.execute("SELECT MIN(ts), MAX(ts) FROM arrival_log").fetchone()
    return CoverageReport(
        expected_pixels=expected,
        scored_pixels=verified,
        dispute_pixels=counts[PixelState.DISPUTE.value],
        partial_pixels=counts[PixelState.PARTIAL.value],
        pending_pixels=counts[PixelState.PENDING.value],
        verified_fraction=fraction,
        storage_bytes=store.storage_bytes(),
        oldest_arrival=span[0],
        newest_arrival=span[1],
    )


def pixel_wait_seconds(store: Store, key: PixelKey) -> float | None:
    """该像素从第一份覆盖窗口注册到最后一份观测到达的等待时长。"""
    first_registered = store.conn.execute(
        "SELECT MIN(w.registered_ts) FROM windows w "
        "JOIN observations o USING (station, tile_id, window_index, acquisition_version) "
        "WHERE o.pixel_key=?",
        (key.encode(),),
    ).fetchone()[0]
    last_arrival = store.conn.execute(
        "SELECT MAX(arrival_ts) FROM observations WHERE pixel_key=?", (key.encode(),)
    ).fetchone()[0]
    if first_registered is None or last_arrival is None:
        return None
    return last_arrival - first_registered


def describe_pixel(store: Store, station: int, tile_id: int, y: int, x: int) -> str:
    """复核员按实体像素查询的可读报告。"""
    view = store.get_pixel(station, tile_id, y, x)
    key = view.pixel
    lines = [
        f"实体像素 (station={key.station}, tile={key.tile_id}, y={key.y}, x={key.x})",
        f"状态: {view.state.value}  期望窗口数: {view.expected_count}  已到: {view.arrived_count}",
    ]
    if view.score is not None:
        lines.append(f"当前分数: {view.score:.12f}")
    wait = pixel_wait_seconds(store, key)
    if wait is not None:
        lines.append(f"等待时长: {wait:.3f}s")
    if not view.sources:
        lines.append("来源: （暂无有效观测；若位于补齐区则不应有观测）")
    for s in view.sources:
        lines.append(
            f"  来源 {s.window_id} v{s.acquisition_version} "
            f"gray={s.gray} score={s.score:.12f}"
        )
    return "\n".join(lines)
