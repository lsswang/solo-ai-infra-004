# tileqc —— 瓷片扫描窗口本地批推理与复核

把若干重叠、尺寸不一、带非零补齐的灰度扫描窗口，按 **实体像素** 归档为一份
质检结果，并提供复核、版本治理与持久化查询。

## 核心规则

1. **实体身份**：`(工位 station, 瓷片号 tile_id, 砖面 y, 砖面 x)`。两个工位
   的同号瓷片是不同实体，靠边瑕疵不会串号。
2. **补齐不入库**：每份窗口只把 `valid_box` 内的有效像素按 `origin` 映射回
   96×96 砖面；盒外补齐区（允许非零旧像素）在几何层被忽略，全补齐窗口贡献为空。
3. **重叠去重**：同一实体像素的多份观测，分数一致则合用一份；不一致则该像素
   进入 `DISPUTE` 复核并逐来源展示，其余像素照常出分。
4. **版本治理**：窗口采集版本单调递增；替换窗口只重算它实际影响的像素；
   已被取代的慢结果迟到时被拒绝并写入到达日志，不能覆盖复核状态。
5. **状态机**：`PENDING → PARTIAL → SCORED`，任何时刻出现不一致即 `DISPUTE`。
6. **持久化**：SQLite 落盘，关闭重开后可按实体像素查回当前分数、争议、
   全部窗口来源，并可查等待时间、已出分覆盖面与实际存储量。

## 模块

| 文件 | 职责 |
| --- | --- |
| `tileqc/geometry.py` | 窗口元数据、`PixelKey` 编码、有效像素映射、期望覆盖 |
| `tileqc/model.py` | 逐像素 MLP（1×1 卷积，float64）与纯 Python `FP64Reference` |
| `tileqc/synthetic.py` | 8 砖 × 2 工位 × 每砖 17 份窗口的合成扫描 |
| `tileqc/store.py` | SQLite 归档、状态机、复核表、版本替换与迟到拒绝 |
| `tileqc/pipeline.py` | 逐份 / 按尺寸混批 / 双工作进程乱序三条推理链路 |
| `tileqc/reference.py` | 独立单窗口 FP64 参考与一致性比对 |
| `tileqc/review.py` | 复核员查询、覆盖面/等待时间/存储量报告 |
| `tileqc/demo.py` | 端到端演示，产出 `out/report.md` 与 `out/results.json` |

## 运行

```bash
python -m tileqc.demo           # 端到端：三模式×三趟、对照场景、报告
python -m pytest tests -q       # 全量测试（23 项）
python tools/run_tests.py tests # 同上，附墙钟与峰值 RSS
python tools/rss_check.py       # 实测 worker 链路同一时刻合计峰值 RSS
python -m tileqc.cli pixel 0 0 26 50   # 重开数据库查询实体像素
python -m tileqc.cli coverage          # 覆盖面与存储量
python -m tileqc.cli disputes          # 列出全部争议及来源
```

## 合成数据的对照要素

- 4×4 网格（步长 24，窗口名义尺寸 32/36），相邻窗口至少 8 像素重叠，
  96×96 砖面全覆盖；
- 边缘窗口在朝向邻居一侧内缩 4 像素形成非零补齐带，另有 16 份全补齐窗口；
- 每块砖注入 1 个重叠区内容不一致像素（共 16 个争议）；
- 两块同号 0 号瓷片：工位 0 的亮块在有效区，工位 1 同窗口的亮块落在补齐带。
