"""按测试节点运行 pytest 并报告墙钟与峰值 RSS。"""
import resource
import subprocess
import sys
import time

if len(sys.argv) < 2:
    raise SystemExit("usage: python scripts_run_tests.py <pytest node> ...")
start = time.perf_counter()
proc = subprocess.run(
    [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *sys.argv[1:]]
)
elapsed = time.perf_counter() - start
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"wall={elapsed:.1f}s child_peak_rss={ru.ru_maxrss / 1024:.1f}MiB exit={proc.returncode}")
sys.exit(proc.returncode)
