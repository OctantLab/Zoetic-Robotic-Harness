# 运维工具（harness v0.3）

状态文件（队列、日志）都放在数据容器的 `.isaac-test-data/work/ora-task-compat/_ops/`，不放 /tmp。
先确认容器已挂载：`python3 work/isaac_storage.py`。下面命令都从仓库根目录执行，`PY=ora-runtime/robodojo-runtime/env/bin/python`。

| 工具 | 用途 | 命令 |
|---|---|---|
| `queue_runner.py` | 实验队列。并行数和显存需求取自机器人档案；显存不够不启动；连续两个任务 5 分钟内夭折就自动停 | `$PY work/ora-task-compat/tools/queue_runner.py <名字>`，任务写在 `_ops/<名字>.queue.txt`，每行 `<task> <seed> [launch 参数]` |
| `finalize_runs.sh` | 运行结束后的流水线：合成视频 → 校验 → 删原始动作帧 → 回放页 → 存储收尾 →（可选）精简 | `work/ora-task-compat/tools/finalize_runs.sh [--once] [--since '2026-11-09 00:00'] [--tier keep\|lean]` |
| `render_review_video.py` | 三路 motion-only 视频（H.265，1× 仿真时间，25 fps） | `$PY .../render_review_video.py <run_dir>` |
| `run_replay.py` | 单运行回放页 `replay.html`（视频 + 每轮判断 + 动作效果 + 高度曲线） | `$PY .../run_replay.py <run_dir> [--alt-video-dir H264副本目录]` |
| `ora_viewer_export.py` | 把运行导出成 ORA 查看器能列出的格式 | 见 `README-viewer.md` |
| `slim_run.py` | 压缩已结束的运行：`lossless`（无损）或 `lean`（只留报告、视频和文字记录，需用户明确授权） | `$PY .../slim_run.py [--tier lossless\|lean] [--apply] <run_dir>...` |
| `delete_motion_frames.py` | 视频校验通过后删除原始动作帧（用户 2026-11-05 授权） | 由 `finalize_runs.sh` 调用 |

验收（不用 LLM）：`launch_formal.py --mode acceptance --task <t> --layout-id <n> --robot <id> --privileged-scene-info --model-backends disabled --reach-map --parallel --waive-admission`。
单元测试：`$PY work/ora-task-compat/robodojo_generic/test_composite.py`。

`legacy-session-scripts/` 是 v0.2 时期只存在于会话临时目录里的脚本原样存档（报告、评分、打包等），路径写死在旧位置，仅供查阅和改写。
