# match_and_pick_from_conveyor / B601-RS

当前修复批次：2026-10-30。用户已明确授权修复收敛、速度反馈、接触、正式入口、完整深度、服务与 CLI 隔离、低位路径和审计终态，并允许一个 seed 的模拟实验。本批只使用 seed 37；每次重启均为独立 run_id，工程诊断不会进入策略模型的历史或记忆。

机械与服务完整验收已通过 12 项，边界回归通过 8 项，当前真实 gpt-6-astra/high 原生工具资格检查通过。最终 CLI 短测已通过，两次 gpt-6-astra/high 调用完成观察、计算、移动、查询和结束声明；所有进程已退出。完整匹配、抓起、随动与稳定保持任务尚未作为本批的成功结论。

详细约束见 [EXECUTION_GUIDE.txt](EXECUTION_GUIDE.txt)。旧运行报告保留历史状态；其中旧的停止要求或临时禁用模型要求不覆盖用户本次明确授权。

## 已实现

| 项目 | 实现与边界 |
| --- | --- |
| 收敛 | 末段固定关节目标；厂家 FK 与实际末端均需满足 3 mm / 0.015 rad，关节误差 0.012 rad（无模型 0.004 rad），编码器差分速度不超过 0.02 rad/s，稳定至少 0.1 s；额外收敛窗口最多 1 s。 |
| 速度 | 保留原生 PhysX、Isaac Lab 和同步编码器差分三套值。原生速度存在偏差，不能用作静稳判断；不覆盖原始数据、不填假零。 |
| 接触 | 保留 CPU 管线，启用 contact processing 与原版刚体报告 API。宿主私有记录每步刚体状态、接触点、法线、力、冲量、分离距离与哈希链。 |
| 低位路径 | 当前三路 RGB-D 点云与厂家机器人几何的离散扫掠筛查。未知表面、携带物和连续运动不在证明范围。 |
| 深度 / CLI | head、left_wrist、right_wrist，原生 640×480；JPEG75、完整 float32 光轴米制深度 NPZ，depth 键，DEFLATE 1。原生 CLI 直接挂载本 run 的完整数组与厂家 FK/IK。 |
| 服务 | SAM3 / Contact-GraspNet 按请求启动隔离进程并卸载；只读固定模型与源码，仅本请求可写，独立 PID/网络命名空间。 |
| 执行 / 审计 | 本 run 动作通道，幂等 ID、查询、取消、过期观察拒绝、部分执行和终态；模型等待不推进物理；单次 LLM 无硬超时。 |
| 视频 | 三路 H265/MP4、1280×960 派生画面；motion_only 按实际仿真时间 1 倍速，保留时间栏、映射、原图与深度。 |

## 启动入口

从项目根目录运行；启动器校验 STORAGE UUID ZRH_STORAGE_UUID、Test 后端、读写状态和至少 8 GiB 可用空间。GPU 阶段覆盖整个子进程生命周期的独占锁；已有其他任务会排队。

```bash
python3 -B work/ora-task-compat/match_and_pick_from_conveyor/launch_formal.py --mode qualification --layout-id 37
python3 -B work/ora-task-compat/match_and_pick_from_conveyor/launch_formal.py --mode services --layout-id 37
python3 -B work/ora-task-compat/match_and_pick_from_conveyor/launch_formal.py --mode mechanism --layout-id 37
```

`qualification` 使用真实 gpt-6-astra/high 工具，读取完整深度和厂家 FK/IK，执行私有标记、只读、持久化和跨运行隔离检查。`services` 只用合成输入测试真实模型。`mechanism` 在新仿真中执行宿主工程验收，不调用策略 LLM。

```bash
python3 -B work/ora-task-compat/match_and_pick_from_conveyor/launch_formal.py --mode smoke --layout-id 37 --qualification /absolute/path/to/qualification.json
python3 -B work/ora-task-compat/match_and_pick_from_conveyor/launch_formal.py --mode formal --layout-id N --qualification /absolute/path/to/qualification.json --mechanism /absolute/path/to/mechanism-report.json
```

`smoke` 要求真实 CLI 读取三路深度和机器人设计，调用观察、计算、最多 5 mm 的空载移动并结束。`formal` 执行完整自然语言任务；最多 40 次模型调用 / 3600 秒后不再发起新调用，等待中的模型调用不被硬超时切断。源码或关键二进制改变，旧资格证明立即失效。`formal` 同时要求当前源码的机械验收证明。

机器人已由原版 X5 换成 B601-RS，因此结果不冒称原版机器人官方基准成绩。模型声明结束不等于任务成功；必须另检查匹配身份、离台、随动和稳定证据。

## 当前证据

数据目录：`.isaac-test-data/work/ora-task-compat/match_and_pick_from_conveyor/`，真实后端为 STORAGE/Test/_linux-data.ext4。

- `qualification-bbc6b303/qualification.json`：当前真实原生工具与隔离证明。
- `services-9e8b1e4b/service-report.json`：真实模型加载及合成输入推理。
- `mechanism-4d91af29/mechanism-report.json`：12 项完整机械与服务验收。
- `mechanism-4d91af29/evidence-integrity.json`：原图、完整深度、终态、源码与公开路径核验。
- `mechanism-4d91af29/private-recording-verification.json`：400 个连续物理步、25 个刚体与完整接触记录。
- `mechanism-4d91af29/video-manifest.json`：三路视频、仿真时间映射与完整解码证明。
- `smoke-233d4e67/`：本批最终原生 CLI 短测。

`launch.py` / `diagnose.py` 保留为无模型工程诊断入口。`--repair-check --layout-id 37` 使用修复后的任务适配器；普通历史分支的旧阈值不代表正式入口。

只修改本任务目录。RoboDojo / ORA、共享 B601 代码、原始场景和机器人资产不在本批修改范围。持久日志、模型输入输出、临时导出和缓存均位于 Test；仅 IPC/锁位于 /run/user/UID。缓存回收必须先确认运行退出、无打开引用并保存清单；原图和数值证据不删除。

最终总报告：[`FINAL_ACCEPTANCE.txt`](../../../.isaac-test-data/work/ora-task-compat/match_and_pick_from_conveyor/smoke-233d4e67/FINAL_ACCEPTANCE.txt)。
