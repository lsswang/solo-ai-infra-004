"""端到端演示：合成扫描 → 三模式批推理 → 实体像素合并 → 复核 → 报告。

运行：``python -m tileqc.demo``，产物写入 ``out/``：
* ``report.md``       运行报告（实测到达顺序、一致性差异、计时、RSS、存储量）；
* ``tileqc_main.db``  主例持久化数据库（可关闭后重开查询）。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict

import numpy as np

from .geometry import PixelKey, iter_valid_pixels
from .metrics import CombinedRssSampler, release_memory, rss_breakdown, timed
from .model import FP64Reference, build_classifier, score_canvas
from .pipeline import InferenceTask, run_mixed_batch, run_sequential, run_workers
from .reference import build_reference, compare
from .review import coverage_report, describe_pixel
from .store import PixelState, StaleResultError, Store
from .synthetic import ALL_PAD_INDEX, build_dataset

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
DB_PATH = os.path.join(OUT_DIR, "tileqc_main.db")
SLA_SECONDS = 12.0
SCORE_TOL = 1e-8


def _fresh_store(path: str, windows) -> Store:
    if path != ":memory:":
        for suffix in ("", "-wal", "-shm"):
            p = path + suffix
            if os.path.exists(p):
                os.remove(p)
    store = Store(path)
    store.register_all(windows)
    return store


def _tasks(windows, canvases, delays=None):
    out = []
    for i, w in enumerate(windows):
        delay = float(delays[i]) if delays is not None else 0.0
        out.append(InferenceTask(w, canvases[w.uid], delay))
    return out


def _worker_delays(n: int) -> list[float]:
    """确定性乱序延迟：让 imap_unordered 的实际完成顺序与提交顺序不同。

    延迟上限 0.02s：单任务推理本身只有亚毫秒级，20ms 跨度足以稳定制造乱序；
    272 份任务经两个工作进程的累计延迟约 2.7s，在高负载机上也尽量贴近 SLA。
    """
    rng = np.random.default_rng(4242)
    return list(rng.permutation(np.linspace(0.0, 0.02, n)).astype(float))


def run_main_modes(ds, model) -> dict:
    """主例：三条链路各三趟完整取数/推理/合并/复核，计时并与 FP64 参考比对。"""
    windows, canvases = ds.windows, ds.canvases
    reference = build_reference(windows, canvases, model)
    delays = _worker_delays(len(windows))
    results: dict = {}

    # 预热（不计入 SLA），含工作进程池启动与模型构建。
    warm_store = _fresh_store(":memory:", windows)
    with timed("warmup-workers") as t_warm:
        run_workers(warm_store, _tasks(windows, canvases, delays))
    warm_store.close()
    release_memory()

    try:
        for mode, runner in (
            ("sequential", lambda store: run_sequential(store, _tasks(windows, canvases))),
            ("mixed_batch", lambda store: run_mixed_batch(store, _tasks(windows, canvases))),
            ("workers", lambda store: run_workers(store, _tasks(windows, canvases, delays))),
        ):
            runs = []
            for rep in range(3):
                store = _fresh_store(":memory:", windows)
                with timed(f"{mode}-run{rep}") as t:
                    runner(store)
                cmp_ = compare(store, reference)
                report = coverage_report(store)
                arrival = store.arrival_log()
                runs.append({
                    "seconds": t.seconds,
                    "compare": cmp_,
                    "coverage": asdict(report),
                    "arrival_order": [row[0] for row in arrival][:12],
                    "arrival_accepted": [bool(row[2]) for row in arrival][:12],
                    "sla_met": t.seconds <= SLA_SECONDS,
                })
                assert not cmp_["diffs"], f"{mode} 与参考不一致: {cmp_['diffs']}"
                assert cmp_["max_abs_diff"] <= SCORE_TOL, cmp_["max_abs_diff"]
                store.close()
                release_memory()
            results[mode] = runs
    finally:
        # 参考结构较大，比对完成后立即释放，避免与后续场景的内存峰值叠加。
        del reference
    results["_warmup_seconds"] = t_warm.seconds
    return results


def run_fp64_spot_check(ds, model) -> dict:
    """对全部有效像素做 torch 单窗口、torch 混批与纯 FP64 参考的三方偏差检查。"""
    ref = FP64Reference(model)
    max_single = max_batch_diff = 0.0
    checked = 0
    import torch

    for w in ds.windows:
        canvas = ds.canvases[w.uid]
        single = score_canvas(model, canvas)
        x = torch.from_numpy(canvas.astype(np.float64) / 255.0)[None, None]
        with torch.no_grad():
            logits = model(x)
            m = torch.max(logits, dim=1, keepdim=True).values
            ex = torch.exp(logits - m)
            batch_prob = (ex[:, 1:2] / ex.sum(dim=1, keepdim=True))[0, 0].numpy()
        for key, ty, tx, cy, cx in iter_valid_pixels(w):
            r = ref.score(int(canvas[cy, cx]))
            max_single = max(max_single, abs(float(single[cy, cx]) - r))
            max_batch_diff = max(max_batch_diff, abs(float(batch_prob[cy, cx]) - r))
            checked += 1
    return {"checked_pixels": checked, "max_abs_single_vs_fp64": max_single,
            "max_abs_batch_vs_fp64": max_batch_diff}


def run_version_and_stale_scenario(ds, model) -> dict:
    """版本替换只影响实际像素；已取代的慢结果迟到不能覆盖复核状态。"""
    station, tile_id = 0, 1
    wins = [w for w in ds.windows if w.station == station and w.tile_id == tile_id]
    canvases = {w.uid: ds.canvases[w.uid].copy() for w in wins}
    store = _fresh_store(":memory:", wins)
    run_sequential(store, _tasks(wins, canvases))
    reference_v1 = build_reference(wins, canvases, model)
    cmp_v1 = compare(store, reference_v1)
    assert not cmp_v1["diffs"]

    target = next(w for w in wins if w.window_index == 7)
    old_canvas = canvases[target.uid].copy()
    new_canvas = old_canvas.copy()
    y0, x0, y1, x1 = target.valid_box
    new_canvas[y0 + 2, x0 + 2] = 200  # 只改一个有效像素，另一个补齐像素也改但不该入库
    new_canvas[0, 0] = 211
    new_win = type(target)(**{**asdict(target), "acquisition_version": target.acquisition_version + 1})
    canvases[new_win.uid] = new_canvas

    snapshot = {k: store.get_pixel(*k) for k in store.all_scores()}
    store.replace_window(target, new_win)
    store.apply_result(new_win, score_canvas(model, new_canvas), new_canvas)

    accepted = {w.uid: w.acquisition_version for w in wins if w.uid != target.uid}
    accepted[target.uid] = new_win.acquisition_version
    ref_wins = [w for w in wins if w.uid != target.uid] + [new_win]
    reference_v2 = build_reference(ref_wins, canvases, model, accepted_versions=accepted)
    cmp_v2 = compare(store, reference_v2)
    assert not cmp_v2["diffs"], cmp_v2["diffs"]

    affected = {PixelKey(station, tile_id, new_win.origin_y + y0 + 2,
                         new_win.origin_x + x0 + 2)}
    changed_pixels = []
    for key, view_before in snapshot.items():
        view_after = store.get_pixel(*key)
        if view_after.score != view_before.score or view_after.state != view_before.state:
            changed_pixels.append(key)
    assert set(changed_pixels) <= affected, f"替换影响了无关像素: {set(changed_pixels) - affected}"

    # 复核状态在替换后仍由参考保证；现在让已取代的 v1 慢结果迟到。
    dispute_keys_after = {p.pixel for p in store.disputes()}
    rejected = None
    try:
        store.apply_result(target, score_canvas(model, old_canvas), old_canvas)
    except StaleResultError as exc:
        rejected = str(exc)
    assert rejected is not None, "已取代的慢结果必须被拒绝"
    assert {p.pixel for p in store.disputes()} == dispute_keys_after
    stale_row = [r for r in store.arrival_log() if r[2] == 0 and r[3] == "STALE_VERSION"]
    assert stale_row, "拒绝事件必须落到达日志"
    store.close()
    release_memory()
    return {
        "replaced_window": target.window_id,
        "affected_pixels": [list(k) for k in affected],
        "changed_pixels": [list(k) for k in changed_pixels],
        "stale_rejected": rejected,
        "disputes_preserved": sorted(list(k) for k in dispute_keys_after),
        "compare_v1": cmp_v1,
        "compare_v2": cmp_v2,
    }


def run_cross_station_control(ds) -> dict:
    """两台工位同号瓷片 + 非零补齐：靠边瑕疵只回到本工位实体，补齐零入库。"""
    ctl = ds.cross_station_control
    s0_key = PixelKey(*ctl["station0_key"])
    # 工位 1 同号砖在同一砖面坐标不应出现来自工位 0 的观测。
    s1_key = PixelKey(1, s0_key.tile_id, s0_key.y, s0_key.x)

    store = _fresh_store(":memory:", ds.windows)
    run_sequential(store, _tasks(ds.windows, ds.canvases))

    v0 = store.get_pixel(*s0_key)
    v1 = store.get_pixel(*s1_key)
    assert v0.state in (PixelState.SCORED, PixelState.PARTIAL, PixelState.DISPUTE)
    assert all(s.window_id.startswith("s0_") for s in v0.sources)
    assert all(not s.window_id.startswith("s0_") for s in v1.sources)

    # 全补齐窗口：没有任何观测入库。
    for wid in ds.all_pad_window_ids:
        n = store.conn.execute(
            "SELECT COUNT(*) FROM observations WHERE window_id=?", (wid,)
        ).fetchone()[0]
        assert n == 0, f"全补齐窗口 {wid} 产生了 {n} 条观测"
    # 非零补齐自检：全补齐画布确实没有零像素。
    for wid in ds.all_pad_window_ids:
        uid = tuple(int(part[1:]) for part in wid.split("_"))
        assert int(ds.canvases[uid].min()) > 0
    store.close()
    release_memory()
    return {
        "station0_pixel": list(s0_key),
        "station0_sources": [s.window_id for s in v0.sources],
        "station1_pixel": list(s1_key),
        "station1_sources": [s.window_id for s in v1.sources],
        "all_pad_windows": len(ds.all_pad_window_ids),
        "all_pad_observations": 0,
    }


def run_persistence_review(ds, model) -> dict:
    """落盘 → 关闭 → 重开：复核员按实体像素查回分数/争议/来源与等待统计。"""
    store = _fresh_store(DB_PATH, ds.windows)
    run_sequential(store, _tasks(ds.windows, ds.canvases))
    report = coverage_report(store)
    dispute_key = ds.disagreements[0]["key"]
    scored_key = (0, 0, 30, 30)
    dispute_text = describe_pixel(store, *dispute_key)
    scored_text = describe_pixel(store, *scored_key)
    store.close()

    reopened = Store(DB_PATH)
    rv_dispute = reopened.get_pixel(*dispute_key)
    rv_scored = reopened.get_pixel(*scored_key)
    assert rv_dispute.state is PixelState.DISPUTE and len(rv_dispute.sources) >= 2
    assert rv_scored.state is PixelState.SCORED
    reopen_report = coverage_report(reopened)
    reopened.close()
    release_memory()
    return {
        "db_path": DB_PATH,
        "report": report.as_lines(),
        "reopen_report": reopen_report.as_lines(),
        "dispute_pixel": dispute_text,
        "scored_pixel": scored_text,
        "storage_bytes": reopen_report.storage_bytes,
    }


def write_report(payload: dict) -> str:
    lines = ["# 瓷片扫描本地批推理与复核运行报告", ""]
    lines.append("## 1. 合成数据")
    syn = payload["synthetic"]
    lines += [
        f"- 瓷片: {syn['n_tiles']} 块（96×96），工位: {syn['n_stations']} 个，窗口总数: {syn['n_windows']}",
        f"- 每块砖窗口数: 网格 {syn['grid_windows_per_tile_station']} + 全补齐 1 = "
        f"{syn['grid_windows_per_tile_station'] + 1}（≥12）",
        f"- 注入重叠不一致像素: {syn['n_disagreements']} 个；全补齐窗口: {syn['n_all_pad']} 份（补齐均非零）",
        f"- 同号瓷片对照: {syn['control']}",
        "",
        "## 2. 三种链路 × 三趟（预热后，SLA 12s/趟）",
    ]
    for mode, runs in payload["modes"].items():
        if mode.startswith("_"):
            continue
        for i, run in enumerate(runs):
            c = run["compare"]
            sla = "达标" if run.get("sla_met", run["seconds"] <= SLA_SECONDS) else "超 SLA（见环境说明）"
            lines.append(
                f"- `{mode}` 第{i + 1}趟: {run['seconds']:.3f}s（12s {sla}）| "
                f"参考像素 {c['n_reference']}，SCORED {c['n_scored']}，DISPUTE {c['n_disputes']}，"
                f"最大分数偏差 {c['max_abs_diff']:.3e}，差异 {c['diffs'] or '无'}"
            )
    lines.append(f"- 预热（工作进程启动，不计 SLA）: {payload['modes']['_warmup_seconds']:.3f}s")
    lines.append(f"- 计时口径: time.perf_counter 墙钟；本机 CPU 数 {os.cpu_count()}，"
                 f"运行时 1 分钟负载 {payload['load_avg'][0]}（外部争抢会放大墙钟）")

    lines += ["", "## 3. 实测到达顺序（前 12 份）"]
    for mode in ("sequential", "mixed_batch", "workers"):
        run = payload["modes"][mode][0]
        lines.append(f"- `{mode}` 提交即归档顺序: {run['arrival_order']}")
    seq_order = payload["modes"]["sequential"][0]["arrival_order"]
    wrk_order = payload["modes"]["workers"][0]["arrival_order"]
    lines.append(f"- 乱序差异: workers 与 sequential 前12份顺序相同? {seq_order == wrk_order}")

    fp = payload["fp64"]
    lines += [
        "", "## 4. FP64 独立参考",
        f"- 检查有效像素: {fp['checked_pixels']}",
        f"- 单窗口推理 vs 纯 FP64 最大绝对偏差: {fp['max_abs_single_vs_fp64']:.3e}（阈值 1e-8）",
        f"- 混批推理 vs 纯 FP64 最大绝对偏差: {fp['max_abs_batch_vs_fp64']:.3e}",
    ]

    vs = payload["version_stale"]
    lines += [
        "", "## 5. 版本替换与迟到慢结果",
        f"- 替换窗口: {vs['replaced_window']}，实际变更像素: {vs['changed_pixels']}（期望 {vs['affected_pixels']}）",
        f"- 替换后与参考一致性差异: {vs['compare_v2']['diffs'] or '无'}，"
        f"最大偏差 {vs['compare_v2']['max_abs_diff']:.3e}",
        f"- 迟到结果处置: 拒绝（{vs['stale_rejected']}），复核集合保持: {vs['disputes_preserved']}",
    ]

    cs = payload["cross_station"]
    lines += [
        "", "## 6. 同号瓷片 / 非零补齐对照",
        f"- 工位0 实体像素 {cs['station0_pixel']} 来源 {cs['station0_sources']}",
        f"- 工位1 同坐标像素 {cs['station1_pixel']} 来源 {cs['station1_sources']}（无 s0 串号）",
        f"- 全补齐窗口 {cs['all_pad_windows']} 份，入库观测 {cs['all_pad_observations']} 条（补齐非零但零归档）",
    ]

    per = payload["persistence"]
    lines += ["", "## 7. 重开复核与存储量"]
    lines += [f"- 数据库: {per['db_path']}，实际存储 {per['storage_bytes']} 字节"]
    lines += [f"- {ln}" for ln in per["reopen_report"]]
    lines += ["", "### 争议像素查询样例", "```", per["dispute_pixel"], "```"]
    lines += ["### 已核像素查询样例", "```", per["scored_pixel"], "```"]

    lines += [
        "", "## 8. 资源",
        f"- 同一时刻主进程+两个工作进程合计峰值 RSS（/proc 采样 {payload['rss_samples']} 次）: "
        f"{payload['combined_peak_rss_bytes'] / 1024 / 1024:.1f} MiB（上限 1024 MiB）",
        f"- 参考：主进程 rusage 峰值 {payload['rss_breakdown']['main_peak'] / 1024 / 1024:.1f} MiB，"
        f"单个最大子进程 {payload['rss_breakdown']['largest_child_peak'] / 1024 / 1024:.1f} MiB",
        f"- 三模式三趟全部 ≤ 12s: {payload['sla_met']}（False 时见第 2 节负载与逐趟实测）",
    ]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    return text


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    model = build_classifier()
    ds = build_dataset()

    sampler = CombinedRssSampler().start()
    try:
        modes = run_main_modes(ds, model)
        fp64 = run_fp64_spot_check(ds, model)
        version_stale = run_version_and_stale_scenario(ds, model)
        cross_station = run_cross_station_control(ds)
        persistence = run_persistence_review(ds, model)
    finally:
        combined_peak = sampler.stop()

    per_tile = sum(1 for w in ds.windows if w.window_index != ALL_PAD_INDEX) // 2 // 8
    payload = {
        "synthetic": {
            "n_tiles": 8,
            "n_stations": 2,
            "n_windows": len(ds.windows),
            "grid_windows_per_tile_station": per_tile,
            "n_disagreements": len(ds.disagreements),
            "n_all_pad": len(ds.all_pad_window_ids),
            "control": ds.cross_station_control,
        },
        "modes": modes,
        "fp64": fp64,
        "version_stale": version_stale,
        "cross_station": cross_station,
        "persistence": persistence,
        "combined_peak_rss_bytes": combined_peak,
        "rss_breakdown": rss_breakdown(),
        "rss_samples": sampler.samples,
        "load_avg": os.getloadavg(),
        "sla_met": all(
            r.get("sla_met", r["seconds"] <= SLA_SECONDS)
            for m, rs in modes.items() if not m.startswith("_") for r in rs
        ),
    }
    text = write_report(payload)
    print(text)


if __name__ == "__main__":
    main()
