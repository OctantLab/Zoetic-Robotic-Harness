# ZRH v2.0.1

ZRH v2.0.1（Zoetic Robotic Harness）用于双臂机器人预演、策略评测与操作经验数据构建，位于 `work/zoetic-v2/`。ZRH v0.6.1 位于 `work/`。两个版本独立维护。运行报告另列源码提交，供复验具体实现。

## 许可与来源说明

本目录采用 Apache License 2.0（见 [LICENSE](./LICENSE) 与 [NOTICE](./NOTICE)）。
Zoetic 在设计理念上源自 ORA（`hao-ai-lab/ORA`，UCSD Hao AI Lab，Apache License 2.0）的独立 fork；`work/zoetic-v2/` 为全新洁净重写，不复制任何 `ORA/` 源码文件，并按许可证要求完整保留版权与声明。

## 六包极简架构

1. **契约与存储层 (`zoetic/protocol.py`, `zoetic/storage.py`)**
   - 不可变配置 `RunConfig`、扁平实测数值回执 `ActionReceipt`、四维评估 `EvalReadout` 与 `PairwiseLock` 单因素对照锁。
   - `.isaac-test-data` 容器守卫、`write_atomic`（`fuse2fs` 安全原子写入）与单文件 SQLite WAL 数据库 `RunDB`（含单次请求 SHA-256 链）。
2. **运动学与统一工具层 (`zoetic/kinematics.py`, `zoetic/tools.py`)**
   - 机械臂正逆运动学、碰撞余量检查、基于深度的桌面估计与 `ToolBox`（懒观测发布、相机投影、直线移动、夹爪控制等）。
3. **仿真适配器与宿主私有评估 (`zoetic/sim_robodojo.py`)**
   - `SimRobodojoBackend` 与宿主私有 `SimInspector`（对外界仅暴露标准化 `RobotBackend` 协议，不向受限模型暴露仿真器内部对象状态）。
4. **策略驱动与提示构建 (`zoetic/agent_host.py`, `zoetic/prompts.py`)**
   - `codex_cli` 与 `local_http` 策略驱动封装，统计模型思考耗时 `model_own_s`、记录 `一次单一请求` Token，且绝不向模型泄露宿主思考计时。
5. **运行管理与队列调度 (`zoetic/runner.py`)**
   - M10 仿真后端在 `formal` 和 `smoke` 模式直接启动。原生场景、机器人、相机初始化完成后进入模型任务，额外稳定检查记为 `skipped`（0 步）。只有显式选择 `settle_check` 或 `acceptance` 才执行 500 步稳定性诊断。
   - `execute_run` 支持 `settle_check`、`acceptance`（无模型自动验收）、`smoke`、`formal` 四种模式，按序执行每条工具调用（不设隐含 `interrupt_round` 阈值强砍调用），每轮自动写入八项去坐标经验记录。
   - `run_pairwise_queue` 先过 `verify_pairwise_suite` 强锁校验，并在子进程进入 `running` 状态后立即放行下一路（零硬编码 `sleep(90)`）。
6. **四维报告、回放与 CLI (`zoetic/viewer.py`, `zoetic/__main__.py`)**
   - 从 `RunDB` 直接生成 `report.md`、`replay.html` 与 `summary.json`，并提供 `python -m zoetic` 入口（`run`、`verify-suite`、`inspect-db`）。

## 信息模式与关键选项（术语规范）

- **信息模式 (`--info-mode`)**：
  - `sensor_only`：**仅传感器模式**（默认，与真机对齐，提供头部与双腕 RGB-D、相机标定和机器人自身读数。公开观测注明桌面采用声明标定还是本次深度估计）。
  - `spatial_open`：**空间坐标开放模式**（允许查询仿真中物体位姿与尺寸，自动启用 `--spatial-guidance`）。
  - `full_feasibility`：**全信息可行性测试**（开放全部场景信息与任务源码成功条件，用于可行性与资产校验）。
- **无操作建议模式 (`--clean` / `--no-clean`)**：关闭手写通用操作建议，作为严谨对比基线。
- **时间概念**：区分 **一次任务运行**（完整任务周期）、**一轮分析执行**（宿主交付观测到模型返回并执行一轮工具）与 **一次单一请求**（单次模型接口请求）。

## 快速命令示例

```bash
# 1. 仅校验 RunConfig（不分配运行目录、不启动仿真）
python -m zoetic run --task deposit_coin --mode formal --info-mode sensor_only --dry-run

# 2. 无模型自动验收（仅使用公开传感器与运动学工具）
python -m zoetic run --task deposit_coin --mode acceptance

# 3. 仅传感器模式短冒烟运行（开启无操作建议模式）
python -m zoetic run --task deposit_coin --mode qualification --info-mode sensor_only --clean
# 使用上条命令输出的 qualification_proof 绝对路径。
python -m zoetic run --task deposit_coin --layout-id 33 --mode smoke --info-mode sensor_only --clean --qualification-proof "$sensor_proof" --max-rounds 5

# 4. 空间坐标开放模式正式运行（自动携带 spatial_guidance=first）
python -m zoetic run --task deposit_coin --mode qualification --info-mode spatial_open --spatial-guidance first
python -m zoetic run --task deposit_coin --mode formal --info-mode spatial_open --eval-seed 0 --layout-id 33 --qualification-proof "$spatial_proof"

# 5. 校验成对比较配置锁
python -m zoetic verify-suite --suite-json suite.json --vary-axis info_mode

# 6. 检查单文件 RunDB 摘要与四维评估
python -m zoetic inspect-db /path/to/run.db --section eval
```

M01 运行管理读取 `--config-json` 时，全部任务参数来自这份文件。对照输入应保存实际运行配置。同一版本的 `verify-suite` 要求每个任务、种子、布局都包含相同的一组不同参数值；独立重复请分别验证。跨版本用 `--vary-axis route_skill` 读一份含 `cells` 和 `runs` 的清单。每个 cell 写 `task, eval_seed, layout_id, replicate`，每个 run 写 `replicate, arm, run_dir`，组名依次为 `a_atomic`（ZRH v0.6.1 原子工具）、`a_legacy_composite`（ZRH v0.6.1 组合工具）和 `b_atomic`（ZRH v2.0.1 原子工具）。校验器读取运行目录的配置、提交与布局摘要，成功表示配置满足对照条件。

## 四维离线评估规范

每次任务运行结束时，宿主私有 `SimInspector.evaluate_four_way(...)` 写入 `EvalReadout`，并由 `viewer.py` 在 `report.md` 顶部表格与 `replay.html` 中强制并列展示全部四项及所有物理发现明细：

1. **① 原版评分与时限**：`original_score`、`original_reward`、是否在原版控制步数上限内完成及未满足条件清单。
2. **② 去回原位读法**：去掉 `all_robot_back_to_origin` 后的通过判定与剩余未满足条件。
3. **③ 物理穿透毫米数与承托比例**：`physical_verification_passed`（通过、失败、证据不足）、`max_mesh_penetration_mm`、`open_gripper_support_ratio` 及全部 `physical_findings`。
4. **④ 模型自评对照**：`model_declared_finished`、`model_final_self_check` 与 `self_check_matches_physical`。

## M02 模型接入、M04 观测发布与 M13 审计与存储

开启本次任务运行记忆时，Responses 网关识别本次运行已发布的三机位 RGB。请求已有完整的当前观测时，同一观测保留一组，旧组改为只读文件路径。已结束轮次中 JSON 编码超过 8192 字节的 function_call_output 改为文件引用，原文按 SHA-256 放在本次运行的 /public/history/。当前轮工具反馈保留。无法确认的图像保留。识别到支持的压缩摘要且载荷不再含用户图像时，网关尝试恢复当前相机原图，仍受输入大小限制。仅在已验证的请求格式内工作，其他驱动保留原格式。

M13 的 run.db 中 model_requests.req_blob 保留实际提交的载荷，若改写则 request_context.original_blob 另存 CLI 原始载荷，两者都使用 zlib。按 seq 关联。M14 回放与报告在 summary.json 和中文报告列出单一请求的图像数、字节数、重复比例、缓存命中和未命中。重复比例比较本次进程此前尝试发送的完整输入项，按 JSON 字节加权，不能直接换算为 token 或费用。

M01 运行管理遇到 MiniMax 套餐错误 2056 时终止当前模型循环并暂停新的 MiniMax 模型调用。共用标记位于已验证容器的 work/zrh-minimax-subscription/hold-2056.json。此错误没有可靠的重置时间，须由操作员确认订阅已恢复后归档该标记再启动。中断记录保留，不会自动续跑或购买额度。正式任务需按新源码重新核验模型资格。
