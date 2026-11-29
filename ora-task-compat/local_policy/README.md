# 本地模型策略层（local_policy）— 为 27B 级开源视觉模型优化的 harness

状态（2026-11-09）：代码与 CPU 离线测试完成（7/7）。**尚未在仿真里运行，尚未连接过任何真实模型。**

仿真、观测发布、工具层、执行通道、私有记录器、离线评分和运行循环全部沿用 v0.3，一行未改。
本目录只替换“模型层”（原来是沙箱里的 Codex CLI），并在工具层上面加一层薄的技能封装。

## 针对 gpt-6-astra 的问题做了什么

依据：154 个运行的复评包 `generic/handoff-20261109/`。

| Astra 的问题（数据） | 这里的做法 |
|---|---|
| 每轮输入中位数 155K token，约 80% 是重发的图像和上下文 | 每步一次无状态调用：约 3.7K 字符的固定手册 + 不到 3K 字符的状态卡 + 最多 3 张图 |
| 一次抓取要 3–4 轮（接近、闭合、试抬、张开各一轮） | `pick` 一轮完成：重新定位 → 抓取规划 → 选可达候选 → 执行 → 闭合试抬 → 报告 grip_state |
| 23–33% 的轮次没有物理动作；reach_map 一次运行 15–37 次 | 只读步骤（look/find/point/note）在一轮内部执行，每轮最多 6 步，必须以机器人动作结束；不暴露 reach_map |
| 几乎不变地重复失败的抓取（仅两个任务就有 247 次） | 同一调用失败后世界未变化则拒绝重发；同一物体连续失败 2 次在状态卡上提示换臂或换目标 |
| 搬运途中掉落、离支撑面 10–30 mm 就松爪 | `move` 持物时自动走缓慢搬运；`place` 用 v0.3 的 place_and_release（到不了目标上方就不松爪） |
| v0.2 不知道结束前要归位 | 任务协议说明照常给出；`finish` 前按机器人自身状态检查（持物、夹爪闭合、未归位），不满足时退回一次 |
| B601 的成功依赖 Astra 每轮自己写 NumPy 处理深度 | 宿主代做几何：`find` 返回掩码+深度估计的中心、尺寸、顶面和支撑面高度；`point` 把图上一点反投影成世界坐标 |
| 工具参数嵌套深、返回动辄几十 KB | 14 个扁平技能；每次返回几个字段；可选用 JSON schema 约束解码，回复不合法只耗一步，不耗一轮 |

没有处理的：需要改变夹爪朝向的任务（插钥匙、插充电器）只有 `turn` 一个粗粒度技能；推、按压没有专门技能。

## 数据边界

- 状态卡只含：本运行公开观测包、机器人自身状态、本运行技能的实测结果、模型自己的笔记。物体位置都标明是估计。
- 模型只是一个本机 HTTP 服务，没有文件、网络或代码执行能力。客户端只接受回环地址并忽略环境代理。
- 每次请求先写入审计目录再发送；图像按公开路径和哈希记录；服务不返回 token 数时记为 null，不填 0。
- 手册只有通用操作约定，不含任何任务的测试结果、其他 seed 的经验或轨迹模板。

## 文件

| 文件 | 作用 |
|---|---|
| `lp_skills.py` | 技能定义、参数检查、到 v0.3 工具的映射、结果摘要 |
| `lp_ledger.py` | 运行内账本与状态卡 |
| `lp_policy.py` | 每轮多步的策略循环；`policy_call` 与 `formal_cli.policy_call` 同签名 |
| `lp_client.py` | 本机 OpenAI 兼容接口客户端与审计 |
| `lp_worker.py` | worker 入口：原样复用 `formal_worker.py`，替换三个名字（策略调用、指纹、线程池） |
| `lp_launch.py` | 启动入口：原样复用 `launch_formal.py`，只在启动 worker 时改写命令 |
| `lp_preflight.py` | 正式运行前对真实服务的预检（回环、模型在列、约束输出、读图、坐标约定） |
| `lp_samples.py` | 纠错数据：挑出需要教师纠正的步骤、导出训练行 |
| `lp_mock_server.py`、`test_lp.py` | 脚本化假服务与 CPU 测试 |
| `models/qwen-27b.json` | 模型配置（端口、服务名、坐标约定均未对真实服务核实） |

## 用法

```bash
# 1. 测试（无 GPU）
ora-runtime/robodojo-runtime/env/bin/python -B work/ora-task-compat/local_policy/test_lp.py
# 2. 模型服务起来之后先预检
python lp_preflight.py models/qwen-27b.json <Test 容器内的输出目录>
# 3. 正式运行（launch_formal.py 的其余选项照常）
python lp_launch.py --policy-model models/qwen-27b.json --mode formal --task stack_blocks --layout-id <seed> --robot b601 --parallel --waive-admission
# 4. 运行结束后挑出需要纠正的步骤
python lp_samples.py queue <run>
```

每个运行多出 `<run>/local-policy/`：`model-calls/`（请求与回复审计）、`samples.jsonl`（每步的输入、原始回复、是否接受）、
`skill-log.jsonl`、`notes.txt`、`teacher-queue.jsonl`。

## 未验证与后续

1. **仿真验收未做**：`pick` 依赖 `grasp_execute` 的返回格式，只按“物理时钟是否前进”判断是否被拒；需要一次无模型的脚本验收。
2. **真实模型未接**：本机没有 Qwen 权重和推理服务；`strict` 模式的 anyOf schema 是否被所选服务支持要预检确认，不支持时把 `schema` 改为 `loose`。
3. **显存**：B601 带 SAM3/CGN 约 16 GiB，27B 4-bit 约 17–20 GiB，合计超过 32 GiB，需要更低量化或分时。
4. **准入**：`launch_formal.py` 的三份证明是 CLI 专用的，本地策略暂时只能 `--waive-admission` 启动；预检证明还没有接进启动器。
5. **接缝改成正式接口**：`formal_worker.py` 和 `launch_formal.py` 解除占用后，加 `--policy local` 选项，去掉 `lp_worker.py` / `lp_launch.py` 里的替换。
6. **训练制度**：训练用 seed 池与评估用 seed 池永久分开的规则尚未写入 `AGENTS.md`（待用户确认）。
