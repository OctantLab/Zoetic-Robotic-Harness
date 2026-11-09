# swap_T / dual B601-RS compatibility diagnostic

> **模块权限更新（2026-10-30）：允许使用 SAM3、Contact-GraspNet 等已有感知/抓取模型及对应工具。** 先前停用仅为避免四任务并行重复加载占满显存。后续方案采用共享 GPU 锁、排队、按需加载或经隔离验证的服务复用；私有真值与跨 run 数据边界继续适用。本次只更新文档，不新增仿真、正式任务或重跑授权，不中途改变冻结运行配置。
>
> **实际状态：** 2026-10-29 获准的一次 seed 0 诊断 `single-seed-check-20261029T192632-cf8902dd` 已完成，进程已退出，报告/三路视频已交付。当前没有本任务仿真在运行。历史无模型代码、记录和结果保持原样；这次模块权限澄清不重写历史。
>
> 当前任务指令、数据白名单/黑名单、工具权限、准入标准和未来交付要求见 [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md)。该指南为宿主规范，不得整份提供给决策模型。

剩余技术阻碍：规划台面低 25 mm；20 mm 上移实际约 12 mm 而现有宽松判据仍返回 reached；低位/完整交换路径与 reset 后接触身份尚未合格验证；原版 165 个布局缺失；正式 swap_T 模型闭环、评分离线分离及最终工具/服务隔离预检未完成。感知/抓取工具的存在不再是权限障碍，但其 B601 适配、服务复用隔离和资源调度仍需实际验证。

已完成诊断的报告见 [单 seed 实测报告](/srv/zrh/.isaac-test-data/work/ora-task-compat/swap_T/single-seed-check-20261029T192632-cf8902dd/READINESS_REPORT.md)。该历史报告中的感知/抓取禁用要求反映当时配置，现行模块权限以本 README 和指南的 2026-10-30 更新为准；历史物理测量和其他技术缺口未因权限更新而改变。

## 历史实现与入口说明（命令本身不构成额外运行授权）

This directory contains task-specific source only. It reuses the fixed B601
robot, wrist camera, FK/IK and drive adapters without changing those files.
All outputs, generated USD, observations, depth, video and runtime caches are
allocated in the verified Test-backed `.isaac-test-data` filesystem.

Run from the Robotics workspace on the host:

```bash
python3 -B work/ora-task-compat/swap_T/launch.py
```

`launch.py --cpu-only` audits the frozen assets and writes a clearly marked
diagnostic layout without starting GPU simulation. Every invocation creates a
new run ID. The launcher verifies storage using `work/isaac_storage.py`, then
queues on `/run/user/UID/ora-b601-four-task-compat-gpu.lock`. The exclusive lock
remains held until the simulation worker has exited. It neither starts nor
stops the pre-existing perception services. An unrecognized existing compute
process prevents startup; the known Sunshine display process is recorded and
allowed alongside the two existing perception services.

The frozen original swap_T layouts are required for original-scene reproduction.
The current 165 JSON paths are LFS pointers; the launcher rechecks their OIDs
against the official LFS batch API. A pointer is never parsed as layout JSON.
The engineering fallback uses original T assets and the original evaluator,
with explicit synthetic placements and reused room/table/camera-stand fixtures.
It is named `DIAGNOSTIC-NOT-OFFICIAL-layout.json` and does not qualify as an
official benchmark scene. If the inventory changes, the launcher stops for
review instead of silently selecting a different revision.

`adapter.py` installs the diagnostic layout provider only in the worker process.
The shared repaired USD and its builder/hash are verified before reuse. It keeps
gravity enabled and URDF limits 36/36/36/14/14/14 Nm. The controlled link is
`gripper_end`, with the B601 nominal contact-center offset -7.5 mm along local X.
The planning fingers use the shared frozen-open conservative envelope.

`validate.py` tests scene/reset, physical drives, three RGB-D streams, robot
visual/PhysX consistency, local motion, gripper open/close, task workspace IK,
inter-arm sphere screening, and evaluator registration. It records uncertainty
for contact, occlusion, original-layout reproduction and complete task success.
This frozen diagnostic worker rejects imports of learned perception stacks
and connections to the existing segmentation/grasp service ports, and calls
no experiment LLM. Those checks preserve the historical diagnostic condition;
they are not the module policy for future authorized formal runs. SAM3 and
Contact-GraspNet tools are now allowed subject to the guide's resource,
adaptation and per-run isolation checks; their formal task integration is
not implemented by this documentation update.

After the worker exits, create and verify the derived review videos with:

```bash
ora-runtime/robodojo-runtime/env/bin/python -B work/ora-task-compat/swap_T/postprocess.py /absolute/path/to/run
```

The postprocessor revalidates the storage binding, aggregates the complete
private contact archives and creates three 1280x960 H265/MP4 videos. PTS follows
`simulation_seconds` at 1x speed, including only action segments. Native
640x480 PNG/float32 depth observations remain authoritative and are retained.
The task wrapper samples during actions 0.1 wall seconds after acquisition
completion, with extra boundary frames and no periodic model-wait acquisition.

The completed single-seed check is indexed by
`.isaac-test-data/work/ora-task-compat/swap_T/latest-single-seed-check.json`;
`latest.json` retains the earlier compatibility-diagnostic pointer.
These are host engineering diagnostics, not policy-visible files. Formal CLI
experiments require a fresh run ID, the actual tool/isolation preflight, an
explicit original-versus-diagnostic protocol and restored original layouts if
original reproduction is claimed. No diagnostic trajectory may be fed back
as model experience.
