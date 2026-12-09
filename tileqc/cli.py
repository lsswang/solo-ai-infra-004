"""复核员命令行：重开持久化数据库按实体像素查询。

用法：
    python -m tileqc.cli pixel <station> <tile_id> <y> <x>
    python -m tileqc.cli disputes
    python -m tileqc.cli coverage
    python -m tileqc.cli arrivals
"""

from __future__ import annotations

import os
import signal
import sys

from .review import coverage_report, describe_pixel
from .store import Store

# 输出被 `head` 等管道关闭时安静退出，而不是抛 BrokenPipeError。
try:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
except (AttributeError, ValueError):
    pass

DEFAULT_DB = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "tileqc_main.db"
)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    db_path = os.environ.get("TILEQC_DB", DEFAULT_DB)
    if not os.path.exists(db_path):
        print(f"数据库不存在: {db_path}（先运行 python -m tileqc.demo）", file=sys.stderr)
        return 2
    if not argv:
        print(__doc__)
        return 0
    command, *args = argv
    with Store(db_path) as store:
        if command == "pixel":
            station, tile_id, y, x = map(int, args)
            print(describe_pixel(store, station, tile_id, y, x))
        elif command == "disputes":
            disputes = store.disputes()
            print(f"争议像素 {len(disputes)} 个：")
            for view in disputes:
                print(f"\n{describe_pixel(store, *view.pixel)}")
        elif command == "coverage":
            print("\n".join(coverage_report(store).as_lines()))
        elif command == "arrivals":
            for window_id, ver, accepted, reason, ts in store.arrival_log():
                flag = "受理" if accepted else "拒绝"
                print(f"{ts:.3f}  {flag}  {window_id} v{ver}  {reason}")
        else:
            print(f"未知命令: {command}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
