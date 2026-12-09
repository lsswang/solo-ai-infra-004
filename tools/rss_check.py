"""单进程内实测 worker 链路的合计峰值 RSS。"""

from __future__ import annotations

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from tileqc.metrics import CombinedRssSampler
from tileqc.pipeline import InferenceTask, run_workers
from tileqc.store import Store
from tileqc.synthetic import build_dataset


def main() -> None:
    ds = build_dataset()
    rng = np.random.default_rng(4242)
    delays = list(rng.permutation(np.linspace(0.0, 0.02, len(ds.windows))).astype(float))
    tasks = [InferenceTask(w, ds.canvases[w.uid], d) for w, d in zip(ds.windows, delays)]
    store = Store(":memory:")
    store.register_all(ds.windows)

    sampler = CombinedRssSampler().start()
    t0 = time.perf_counter()
    run_workers(store, tasks, n_workers=2)
    elapsed = time.perf_counter() - t0
    peak = sampler.stop()

    print(f"wall={elapsed:.2f}s")
    print(f"same-instant combined peak RSS: {peak / 1024 / 1024:.1f} MiB")
    for pid, value in sorted(sampler.peak_per_pid.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  pid {pid} peak {value / 1024 / 1024:.1f} MiB")
    assert peak / 1024 / 1024 < 1024


if __name__ == "__main__":
    main()
