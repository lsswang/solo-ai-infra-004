"""计时与进程内存测量。"""

from __future__ import annotations

import os
import resource
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class Timing:
    label: str
    seconds: float


@contextmanager
def timed(label: str):
    start = time.perf_counter()
    box = Timing(label, 0.0)
    try:
        yield box
    finally:
        box.seconds = time.perf_counter() - start


def _read_rss_kb(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return 0
    return 0


def _descendants(root: int) -> set[int]:
    out = {root}
    stack = [root]
    while stack:
        pid = stack.pop()
        try:
            with open(f"/proc/{pid}/task/{pid}/children", encoding="ascii") as f:
                kids = [int(x) for x in f.read().split()]
        except OSError:
            continue
        for kid in kids:
            if kid not in out:
                out.add(kid)
                stack.append(kid)
    return out


class CombinedRssSampler:
    """后台采样：主进程与全部后代进程在 *同一时刻* 的 RSS 合计峰值。

    比 ``RUSAGE_CHILDREN.ru_maxrss``（只是单个最大子进程峰值，且无法判断
    是否与主进程峰值同时出现）更贴近"进程合计峰值 RSS"的口径。
    """

    def __init__(self, interval: float = 0.02) -> None:
        self.interval = interval
        self.root = os.getpid()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_bytes = 0
        self.peak_per_pid: dict[int, int] = {}
        self.samples = 0

    def _run(self) -> None:
        while not self._stop.is_set():
            pids = _descendants(self.root)
            total = 0
            for pid in pids:
                value = _read_rss_kb(pid) * 1024
                total += value
                self.peak_per_pid[pid] = max(self.peak_per_pid.get(pid, 0), value)
            self.peak_bytes = max(self.peak_bytes, total)
            self.samples += 1
            time.sleep(self.interval)

    def start(self) -> "CombinedRssSampler":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return self.peak_bytes


def release_memory() -> int:
    """触发 Python GC 并让 glibc 把空闲 malloc arena 归还操作系统。

    顺序处理多个 Store 时，已释放对象的页若不归还，会虚抬主进程当前 RSS，
    进而在工作进程存活期间把"同刻合计 RSS"顶高。
    """
    import gc

    gc.collect()
    try:
        import ctypes

        return ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        return 0


def peak_rss_bytes() -> int:
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return (self_kb + child_kb) * 1024


def rss_breakdown() -> dict[str, int]:
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {
        "main_peak": self_kb * 1024,
        "largest_child_peak": child_kb * 1024,
        "rusage_conservative_total": (self_kb + child_kb) * 1024,
    }
