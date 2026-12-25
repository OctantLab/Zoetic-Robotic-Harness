# 在 ORA 本地 run viewer 里查看 generic harness 运行

`ora_viewer_export.py` 把 generic harness（`robodojo_generic`）的运行目录**投影**成 ORA viewer 能识别的布局。
它是只读派生物：不改源运行、不改 `ORA/`，不写 `seal.json`，`official_success` 恒为 `null`。

## 用法

```bash
cd "$(git rev-parse --show-toplevel)"
G=.isaac-test-data/work/ora-task-compat/generic

# 1) 导出若干运行（默认 experiment 名为 generic-harness）
python3 work/ora-task-compat/tools/ora_viewer_export.py \
    $G/deposit_coin/formal-c4a33c1f $G/push_T/formal-66698b46 [--experiment NAME]

# 2) 按清单批量导出：{config_name: [{task, seed, run}]}，运行位于 <generic>/<task>/<run>
python3 work/ora-task-compat/tools/ora_viewer_export.py \
    --manifest work/ora-task-compat/tools/legacy-session-scripts/rescore-manifest.json
#    可加 --only-config 6_arx_oracle、--limit N、--experiment NAME（全部放进同一个 experiment）

# 3) 打开 viewer（只读；看完 Ctrl-C 关掉）
cd ORA && .venv/bin/python -m viewer.app \
    --outputs-root ../.isaac-test-data/work/ora-task-compat/_viewer-export \
    --host 127.0.0.1 --port 5012
#    浏览器打开 http://127.0.0.1:5012/?view=all   （或 ?view=attempts，即 “Behavioral” 标签）
```

- 输出：`<workspace>/<experiment 或 config_name>/runs/<run_id>/`，默认 workspace 为
  `.isaac-test-data/work/ora-task-compat/_viewer-export`（Test 容器内；容器未挂载时拒绝写入）。
- `run_id` = `<task>-s<seed>-<formal-id>`；同一运行出现在多个 config/experiment 时自动加 `.<experiment>` 后缀，保证全 workspace 唯一。
- 幂等：重跑只删除并重建带 `export-manifest.json` 标记的自己的输出目录，内容逐字节可复现。
- 自检（需用 ORA 的解释器）：加 `--verify-with-viewer [--verify-http]`，直接调用 viewer 的
  registry / compile_trajectory / process timeline，并用 Flask test client 取页面，不启动服务。

## 为什么不在默认的 “Formal” 标签里

Formal 需要 `seal.json` + `evaluation.status == "valid"`。这些运行不是官方 benchmark 结果，所以两者都不伪造：
导出的运行归类为 `attempt`（evidence_tier=behavioral、未封存、未评分），只出现在 `/?view=all` 和 `/?view=attempts`。
列表里的 `evaluation unofficial: original_reward=[…], final_condition=…` 是 generic harness 离线读取的原版 RoboDojo reward，不是 ORA 评估。

## 映射关系

| viewer 里看到的 | 来源 |
|---|---|
| 一个 step | 一个 generic 模型轮次（`calls/NNN.json` + `public/history/round-NNNN.json`） |
| step 图片（policy visible） | 该轮模型调用开始时的当前公开观测 `public/observations/<obs>/<cam>/rgb.jpg`（硬链接） |
| tool returned 图片 | 动作/observe 返回的新观测三路相机图，以及感知工具结果里的 `public_previews`（WebP） |
| Model response 文本 | 该轮结构化报告：Observation / Judgement / Uncertainty / Needed information / Next action / Verification / Previous result；标记行 `—— export context …` 之后是导出器补充的上下文（机器人、模型、工具集、感知设置、终止原因、原版 reward），**不是模型输出** |
| 工具卡片 | 该轮每个工具调用的参数与记录结果（原样） |
| Runtime action / Environment receipt | 该轮**第一个**物理动作及其 `receipts/action-NNNN.json`（没有则用 action-results） |
| usage / latency | `calls/NNN.json` 的 provider usage 与 call_timing；汇总写入 `runtime-metrics.json` |
| Source | `sha256(source-fingerprint.json)` 前 12 位，不是 git commit |

`generic-policy-state/` 是 harness 原 policy-state 的副本，仅把失效的 rgb 路径改写到导出目录内的图片；
`policy-state/` 是按轮次合成的状态（viewer 实际读取的）。两者通过公开观测 `packet.sequence == policy-state step` 关联。

## 已知限制

- 一轮内有多个物理动作时，只有第一个显示为 “Runtime action / receipt”，其余动作在各自的工具卡片里（含完整执行结果），正文脚注列出全部动作。
- 页面顶部的播放器显示 “video pending/unavailable”（503）：没有 ORA 的执行录像，也未伪造。评审视频硬链接在
  `review-video/`，可直接访问 `/artifact/<run_id>/review-video/head-motion-only.mp4`。
- 费用显示 `unpriced_model`（viewer 价目表里没有这些模型，未改价目表）；`/costs` 只统计 LIBERO，不含这些运行。
- Composition 页面能打开，但内容是 ORA 自身的 policy 组合，对这些运行没有意义。
- 图片是模型当时**可读**的公开图片；模型是否真的打开了每张图没有记录。没有公开观测的运行没有图片。
- 崩溃/中断的运行：state 为 `incomplete`/`faulted`/`stopped`；最后一轮若没有写出 history，工具结果从
  `private-tool-events.jsonl` 尽量恢复，恢复不到的标为 `result_not_recorded`（显示为 tool error）。
- 工具执行时间未记录时，事件时间是“模型调用结束后按顺序 +1ms”的占位值，字段 `unix_s_basis` 会标明，不是实测。
- 未返回的 token 用量保持 `null`，不填 0。
- 硬链接：导出的图片、receipts、视频、`source/` 与源运行共享 inode——**不要原地编辑导出文件**；
  源文件被删除后这些数据仍被导出目录占用。跨文件系统时自动改为复制（也可用 `--copy` 强制）。
