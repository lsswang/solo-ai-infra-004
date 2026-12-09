"""SQLite 持久化 + 进程内状态机：实体像素归档、复核来源与到达日志。

设计
----
热路径（每份窗口归档）完全在 Python 内存结构上跑状态机，避免逐像素 SQL 往返；
SQLite 是持久化镜像，在 ``commit`` / ``commit_batch`` 时把本批变更一次性刷盘。
关闭后重新打开，内存状态从 SQLite 完整重建，复核员查询不受影响。

状态机
------
* ``PENDING``  ：尚无任何有效观测；
* ``PARTIAL``  ：已有观测且彼此一致，但覆盖该像素的窗口尚未全部到达；
* ``SCORED``   ：应到窗口全部到达，观测一致，分数确定；
* ``DISPUTE``  ：存在不一致观测，进入复核；复核表逐来源展示，状态不允许被
                 后来的（包括版本更旧的慢结果）覆盖。
"""

from __future__ import annotations

import enum
import os
import sqlite3
import time
from collections.abc import Iterable
from dataclasses import dataclass

from .geometry import PixelKey, Window, iter_valid_pixels, uid_code_to_window_id


class PixelState(str, enum.Enum):
    PENDING = "PENDING"
    PARTIAL = "PARTIAL"
    SCORED = "SCORED"
    DISPUTE = "DISPUTE"


@dataclass(frozen=True)
class ObservationRecord:
    pixel: PixelKey
    score: float
    gray: int
    window_id: str
    acquisition_version: int
    arrival_ts: float


@dataclass(frozen=True)
class PixelView:
    pixel: PixelKey
    state: PixelState
    score: float | None
    expected_count: int
    arrived_count: int
    sources: tuple[ObservationRecord, ...]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS windows (
    station INTEGER NOT NULL,
    tile_id INTEGER NOT NULL,
    window_index INTEGER NOT NULL,
    origin_y INTEGER NOT NULL,
    origin_x INTEGER NOT NULL,
    vy0 INTEGER NOT NULL, vx0 INTEGER NOT NULL, vy1 INTEGER NOT NULL, vx1 INTEGER NOT NULL,
    canvas_h INTEGER NOT NULL, canvas_w INTEGER NOT NULL,
    acquisition_version INTEGER NOT NULL,
    superseded INTEGER NOT NULL DEFAULT 0,
    registered_ts REAL NOT NULL,
    PRIMARY KEY (station, tile_id, window_index, acquisition_version)
);
CREATE TABLE IF NOT EXISTS expected_coverage (
    pixel_key INTEGER PRIMARY KEY,
    station INTEGER NOT NULL, tile_id INTEGER NOT NULL,
    y INTEGER NOT NULL, x INTEGER NOT NULL,
    window_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
    pixel_key INTEGER NOT NULL,
    station INTEGER NOT NULL, tile_id INTEGER NOT NULL,
    y INTEGER NOT NULL, x INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    window_index INTEGER NOT NULL,
    acquisition_version INTEGER NOT NULL,
    gray INTEGER NOT NULL,
    score REAL NOT NULL,
    arrival_ts REAL NOT NULL,
    PRIMARY KEY (pixel_key, window_id, acquisition_version)
);
CREATE TABLE IF NOT EXISTS pixel_state (
    pixel_key INTEGER PRIMARY KEY,
    state TEXT NOT NULL,
    score REAL,
    expected_count INTEGER NOT NULL,
    arrived_count INTEGER NOT NULL,
    updated_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS review (
    pixel_key INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    acquisition_version INTEGER NOT NULL,
    gray INTEGER NOT NULL,
    score REAL NOT NULL,
    arrival_ts REAL NOT NULL,
    PRIMARY KEY (pixel_key, window_id, acquisition_version)
);
CREATE TABLE IF NOT EXISTS review_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pixel_key INTEGER NOT NULL,
    event TEXT NOT NULL,
    detail TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS arrival_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    window_id TEXT NOT NULL,
    acquisition_version INTEGER NOT NULL,
    accepted INTEGER NOT NULL,
    reason TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obs_pixel ON observations(pixel_key);
CREATE INDEX IF NOT EXISTS idx_state_state ON pixel_state(state);
"""


class StaleResultError(RuntimeError):
    """到达的结果对应采集版本已被取代。"""


class UnknownWindowError(RuntimeError):
    """结果对应的窗口未注册。"""


@dataclass(slots=True)
class _Obs:
    score: float
    gray: int
    uid_code: int
    window_index: int
    version: int
    ts: float


class Store:
    """实体像素归档与复核存储；内存权威、SQLite 镜像，可重开查询。"""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or ":memory:"
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

        # ---- 进程内权威状态 ----
        # 像素编码 -> 期望窗口数
        self._expected: dict[int, int] = {}
        # 像素编码 -> 观测列表（按到达顺序）
        self._obs: dict[int, list[_Obs]] = {}
        # 像素编码 -> (状态, 当前分数, 更新时间)
        self._state: dict[int, tuple[PixelState, float | None, float]] = {}
        # (像素编码, 窗口ID, 版本) 幂等集合
        self._seen: set[tuple[int, str, int]] = set()
        self._reload_from_sql()

        # 待刷盘的脏像素、新增观测与到达日志
        self._dirty: set[int] = set()
        self._new_obs: list[tuple] = []
        self._pending_arrivals: list[tuple] = []

    # ------------------------------------------------------------ 重建
    def _reload_from_sql(self) -> None:
        self._expected = {
            code: count for code, count in self.conn.execute(
                "SELECT pixel_key, window_count FROM expected_coverage"
            )
        }
        self._obs = {}
        for code, score, gray, station, tile_id, wi, ver, ts in self.conn.execute(
            "SELECT pixel_key, score, gray, station, tile_id, window_index, "
            "acquisition_version, arrival_ts FROM observations "
            "ORDER BY pixel_key, arrival_ts, window_id"
        ):
            uid_code = (station * 1000 + tile_id) * 1000 + wi
            self._obs.setdefault(code, []).append(_Obs(score, gray, uid_code, wi, ver, ts))
        self._seen = {
            (code, uid_code, ver)
            for code, uid_code, ver in self.conn.execute(
                "SELECT pixel_key, (station*1000+tile_id)*1000+window_index, "
                "acquisition_version FROM observations"
            )
        }
        self._state = {
            code: (PixelState(state), score, ts)
            for code, state, score, _, _, ts in self.conn.execute(
                "SELECT pixel_key, state, score, expected_count, arrived_count, updated_ts "
                "FROM pixel_state"
            )
        }

    def close(self) -> None:
        self.commit_batch()
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------ 注册
    def register_window(self, window: Window) -> None:
        self.register_all([window])

    def register_all(self, windows: Iterable[Window]) -> None:
        now = time.time()
        window_rows, coverage_rows = [], []
        for window in windows:
            window_rows.append(
                (window.station, window.tile_id, window.window_index,
                 window.origin_y, window.origin_x, *window.valid_box,
                 window.canvas_h, window.canvas_w, window.acquisition_version, now)
            )
            coverage_rows.extend(
                (key.encode(), key.station, key.tile_id, key.y, key.x, 1)
                for key, *_ in iter_valid_pixels(window)
            )
        self.conn.executemany(
            "INSERT OR IGNORE INTO windows (station, tile_id, window_index, origin_y, origin_x, "
            "vy0, vx0, vy1, vx1, canvas_h, canvas_w, acquisition_version, superseded, registered_ts) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,?)",
            window_rows,
        )
        self.conn.executemany(
            "INSERT INTO expected_coverage VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(pixel_key) DO UPDATE SET window_count = window_count + 1",
            coverage_rows,
        )
        for code, *_ in coverage_rows:
            self._expected[code] = self._expected.get(code, 0) + 1
        self.conn.commit()

    def current_version(self, uid: tuple[int, int, int]) -> int | None:
        row = self.conn.execute(
            "SELECT MAX(acquisition_version) FROM windows WHERE station=? AND tile_id=? AND window_index=?",
            uid,
        ).fetchone()
        return row[0] if row and row[0] is not None else None

    def replace_window(self, old: Window, new: Window) -> None:
        """用新采集版本替换窗口：旧版本标记取代，只重算它实际影响的像素。"""
        if new.uid != old.uid:
            raise ValueError("替换窗口必须保持同一工位/瓷片/窗口号")
        if new.acquisition_version <= old.acquisition_version:
            raise ValueError("新采集版本必须严格更新")
        now = time.time()
        old_keys = {key for key, *_ in iter_valid_pixels(old)}
        new_keys = {key for key, *_ in iter_valid_pixels(new)}
        self.conn.execute(
            "UPDATE windows SET superseded=1 WHERE station=? AND tile_id=? "
            "AND window_index=? AND acquisition_version=?",
            (*old.uid, old.acquisition_version),
        )
        self.conn.execute(
            "DELETE FROM observations WHERE station=? AND tile_id=? AND window_index=? "
            "AND acquisition_version=?",
            (*old.uid, old.acquisition_version),
        )
        self.conn.execute(
            "INSERT INTO windows (station, tile_id, window_index, origin_y, origin_x, "
            "vy0, vx0, vy1, vx1, canvas_h, canvas_w, acquisition_version, superseded, registered_ts) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,?)",
            (new.station, new.tile_id, new.window_index,
             new.origin_y, new.origin_x, *new.valid_box,
             new.canvas_h, new.canvas_w, new.acquisition_version, now),
        )
        decrement = [key.encode() for key in old_keys - new_keys]
        self.conn.executemany(
            "UPDATE expected_coverage SET window_count = window_count - 1 WHERE pixel_key=?",
            [(c,) for c in decrement],
        )
        added = list(new_keys - old_keys)
        self.conn.executemany(
            "INSERT INTO expected_coverage VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(pixel_key) DO UPDATE SET window_count = window_count + 1",
            [(key.encode(), key.station, key.tile_id, key.y, key.x, 1) for key in added],
        )
        self.conn.execute("DELETE FROM expected_coverage WHERE window_count <= 0")

        # ---- 同步内存状态 ----
        for code in decrement:
            self._expected[code] = self._expected.get(code, 1) - 1
            if self._expected[code] <= 0:
                self._expected.pop(code, None)
        for key in added:
            self._expected[key.encode()] = self._expected.get(key.encode(), 0) + 1
        # 移除旧版本观测与幂等身份。
        old_uid = old.uid_code
        for code, obs_list in list(self._obs.items()):
            kept = [o for o in obs_list
                    if not (o.uid_code == old_uid and o.version == old.acquisition_version)]
            if kept:
                self._obs[code] = kept
            else:
                self._obs.pop(code, None)
        self._seen = {
            identity for identity in self._seen
            if not (identity[1] == old_uid and identity[2] == old.acquisition_version)
        }
        affected_codes = {key.encode() for key in old_keys | new_keys}
        for code in affected_codes:
            self._recompute_in_memory(code, now)
        self._dirty |= affected_codes
        self.conn.execute(
            "INSERT INTO review_log(event, pixel_key, detail, ts) VALUES (?,?,?,?)",
            ("VERSION_REPLACE", -1,
             f"{old.window_id} v{old.acquisition_version} -> v{new.acquisition_version}", now),
        )
        self.conn.commit()

    def _window_pixel_keys(self, window: Window) -> list[PixelKey]:
        return [key for key, *_ in iter_valid_pixels(window)]

    # ------------------------------------------------------------ 归档
    def apply_result(self, window: Window, score_map, canvas, arrival_ts: float | None = None,
                     autocommit: bool = True) -> dict:
        """把一份窗口推理结果按实际坐标归档；返回受理摘要。

        拒绝规则：窗口未注册 / 版本已被取代（慢结果）/ 版本不是当前版本。
        重复送达同一版本且内容一致时幂等受理。
        """
        arrival_ts = time.time() if arrival_ts is None else arrival_ts
        current = self.current_version(window.uid)
        if current is None:
            self._log_arrival(window, False, "UNKNOWN_WINDOW", arrival_ts, flush=True)
            raise UnknownWindowError(window.window_id)
        if window.acquisition_version < current:
            self._log_arrival(window, False, "STALE_VERSION", arrival_ts, flush=True)
            raise StaleResultError(
                f"{window.window_id} v{window.acquisition_version} 已被 v{current} 取代"
            )
        if window.acquisition_version > current:
            self._log_arrival(window, False, "FUTURE_VERSION", arrival_ts, flush=True)
            raise StaleResultError(f"{window.window_id} v{window.acquisition_version} 尚未注册")

        inserted = duplicate_hits = 0
        touched: set[int] = set()
        uid_code = window.uid_code
        wid = window.window_id
        for key, ty, tx, cy, cx in iter_valid_pixels(window):
            gray = int(canvas[cy, cx])
            score = float(score_map[cy, cx])
            code = key.encode()
            touched.add(code)
            identity = (code, uid_code, window.acquisition_version)
            if identity in self._seen:
                duplicate_hits += 1
                continue
            obs = _Obs(score, gray, uid_code, window.window_index,
                       window.acquisition_version, arrival_ts)
            self._obs.setdefault(code, []).append(obs)
            self._seen.add(identity)
            self._new_obs.append((
                code, key.station, key.tile_id, key.y, key.x,
                wid, window.window_index, window.acquisition_version,
                gray, score, arrival_ts,
            ))
            inserted += 1
        for code in touched:
            self._recompute_in_memory(code, arrival_ts)
        self._dirty |= touched
        self._log_arrival(
            window, True, f"INSERTED={inserted} DUP={duplicate_hits}", arrival_ts
        )
        if autocommit:
            self.commit_batch()
        return {"window_id": window.window_id, "version": window.acquisition_version,
                "inserted": inserted, "duplicates": duplicate_hits,
                "pixels": len(touched)}

    def _recompute_in_memory(self, code: int, now: float) -> None:
        obs_list = self._obs.get(code, ())
        expected_count = self._expected.get(code, 0)
        arrived = len(obs_list)
        if not obs_list:
            state, score = PixelState.PENDING, None
        else:
            scores = {o.score for o in obs_list}
            if len(scores) > 1:
                state, score = PixelState.DISPUTE, None
            elif arrived >= expected_count and expected_count > 0:
                state, score = PixelState.SCORED, obs_list[0].score
            else:
                state, score = PixelState.PARTIAL, obs_list[0].score
        prev = self._state.get(code)
        self._state[code] = (state, score, now)
        # 复核开关日志（仅状态跃迁时记录）。
        if prev is None or prev[0] is not state:
            if state is PixelState.DISPUTE:
                self.conn.execute(
                    "INSERT INTO review_log(pixel_key, event, detail, ts) VALUES (?,?,?,?)",
                    (code, "DISPUTE_OPENED", f"{len(scores)} 个不一致分数: {sorted(scores)}", now),
                )
            elif prev is not None and prev[0] is PixelState.DISPUTE:
                self.conn.execute(
                    "INSERT INTO review_log(pixel_key, event, detail, ts) VALUES (?,?,?,?)",
                    (code, "DISPUTE_CLEARED", state.value, now),
                )

    def commit_batch(self) -> None:
        """把本批新增观测、脏像素状态与复核来源一次性刷盘。"""
        if self._new_obs:
            self.conn.executemany(
                "INSERT OR IGNORE INTO observations (pixel_key, station, tile_id, y, x, window_id, "
                "window_index, acquisition_version, gray, score, arrival_ts) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                self._new_obs,
            )
            self._new_obs.clear()
        if self._dirty:
            state_rows, review_rows, review_delete = [], [], set()
            for code in self._dirty:
                state, score, ts = self._state.get(code, (PixelState.PENDING, None, time.time()))
                expected = self._expected.get(code, 0)
                arrived = len(self._obs.get(code, ()))
                state_rows.append((code, state.value, score, expected, arrived, ts))
                if state is PixelState.DISPUTE:
                    review_delete.add(code)
                    review_rows.extend(
                        (code, uid_code_to_window_id(o.uid_code), o.version, o.gray, o.score, o.ts)
                        for o in self._obs.get(code, ())
                    )
                elif self.conn.execute(
                    "SELECT 1 FROM review WHERE pixel_key=? LIMIT 1", (code,)
                ).fetchone():
                    review_delete.add(code)
            self.conn.executemany(
                "INSERT INTO pixel_state VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(pixel_key) DO UPDATE SET state=excluded.state, score=excluded.score, "
                "expected_count=excluded.expected_count, arrived_count=excluded.arrived_count, "
                "updated_ts=excluded.updated_ts",
                state_rows,
            )
            if review_delete:
                ph = ",".join("?" * len(review_delete))
                self.conn.execute(
                    f"DELETE FROM review WHERE pixel_key IN ({ph})", tuple(review_delete)
                )
            if review_rows:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO review VALUES (?,?,?,?,?,?)", review_rows
                )
            self._dirty.clear()
        if self._pending_arrivals:
            self.conn.executemany(
                "INSERT INTO arrival_log(window_id, acquisition_version, accepted, reason, ts) "
                "VALUES (?,?,?,?,?)",
                self._pending_arrivals,
            )
            self._pending_arrivals.clear()
        self.conn.commit()

    def _log_arrival(self, window: Window, accepted: bool, reason: str, ts: float,
                     flush: bool = False) -> None:
        row = (window.window_id, window.acquisition_version, int(accepted), reason, ts)
        if flush:
            self.conn.execute(
                "INSERT INTO arrival_log(window_id, acquisition_version, accepted, reason, ts) "
                "VALUES (?,?,?,?,?)", row,
            )
            self.conn.commit()
        else:
            self._pending_arrivals.append(row)

    # ------------------------------------------------------------ 查询
    def get_pixel(self, station: int, tile_id: int, y: int, x: int) -> PixelView:
        """复核员重开存储后按实体像素查回当前分数/争议与全部窗口来源。"""
        key = PixelKey(station, tile_id, y, x)
        code = key.encode()
        if code not in self._state:
            return PixelView(key, PixelState.PENDING, None, 0, 0, ())
        state, score, _ = self._state[code]
        sources = tuple(
            ObservationRecord(key, o.score, o.gray, uid_code_to_window_id(o.uid_code),
                              o.version, o.ts)
            for o in self._obs.get(code, ())
        )
        return PixelView(key, state, score, self._expected.get(code, 0), len(sources), sources)

    def disputes(self) -> list[PixelView]:
        out: list[PixelView] = []
        for code, (state, _, _) in self._state.items():
            if state is PixelState.DISPUTE:
                key = PixelKey.decode(code)
                out.append(self.get_pixel(*key))
        return sorted(out, key=lambda v: v.pixel)

    def state_counts(self) -> dict[str, int]:
        counts = {s.value: 0 for s in PixelState}
        for state, _, _ in self._state.values():
            counts[state.value] += 1
        return counts

    def all_scores(self) -> dict[PixelKey, float]:
        """SCORED 像素的当前分数。"""
        return {
            PixelKey.decode(code): score
            for code, (state, score, _) in self._state.items()
            if state is PixelState.SCORED
        }

    def arrival_log(self) -> list[tuple]:
        self.commit_batch()
        return list(self.conn.execute(
            "SELECT window_id, acquisition_version, accepted, reason, ts FROM arrival_log ORDER BY id"
        ))

    def storage_bytes(self) -> int:
        """数据库主文件与 WAL 的实际落盘字节数（内存库返回 0）。"""
        if self.path == ":memory:":
            return 0
        self.commit_batch()
        total = os.path.getsize(self.path)
        wal = self.path + "-wal"
        if os.path.exists(wal):
            total += os.path.getsize(wal)
        return total
