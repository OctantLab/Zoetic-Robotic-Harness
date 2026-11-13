# scene_space — 任务空间（原型）

每次任务运行一个"空间"：把本次任务运行自己的 RGB-D 帧逐帧融合成一份持续的场景估计，
跟踪里面的物体团块，在动作之前预判会碰到什么，动作之后核对并记账。

- 状态：**原型，未接入 harness**。分支 `spatial-scene-space`，未合并、未打标签。
- 对应模块（接入后）：M04 观测发布之后、打包之前生成空间状态；对模型是 M05 工具层的新工具；
  `host_eval/` 属于 M11 宿主私有评估。
- 依赖：Python 标准库 + NumPy。读 JPEG 上色时可选用 PIL。不 import 任何 Isaac / ORA / RoboDojo 模块。
- 信息来源：只用本次任务运行自己的相机深度（和可选 RGB）、相机标定、机器人自身读数、机器人设计文件（URDF + 网格）。
  所有输出都是估计值。

## 文件

| 文件 | 作用 |
|---|---|
| `frames.py` | 输入的数据结构：一帧、一次快照、一个动作（公共约定见 `collab/notes/20261113-spatial-公共约定.md`） |
| `geometry.py` | 反投影、投影、平面拟合、姿态插值 |
| `robot_model.py` | 读 URDF 和 STL，算各连杆位置；用机器人读数估计基座位置；夹爪和手指在末端坐标系里的形状 |
| `space.py` | 空间本体：桌面平面、三态体素（没看到 / 空 / 被占）、团块提取与跨帧编号、变化检测 |
| `predict.py` | 预判：手（或整条臂）沿计划扫过空间会先碰到谁、在哪；粗物理猜测（滑 / 倒 / 被压住 / 挡住）；合爪前手指之间有没有东西 |
| `ledger.py` | 核对与记账：预判 vs 动作后的实际变化；本次任务运行内的准确记录，反过来修正置信度 |
| `session.py` | `TaskSpaceSession`：harness 或真机循环只和它打交道（`observe` / `predict_move` / `predict_close` / `begin_action` / `end_action` / `summary` / `render`）；包含"手里拿着什么"的状态 |
| `render.py` | 俯视图 PNG（纯 NumPy + zlib） |
| `summary.py` | 给模型的短 JSON（默认上限 3 kB）和几行文字 |
| `adapters/harness_public.py` | 仿真适配：只读任务运行的 `public/`（模型沙箱看得到的那部分） |
| `adapters/recorded_folder.py` | 真机适配：接口定义 + 从文件夹读录制数据；附从仿真记录导出同格式的工具。**未在真机上验证**，未验证项列在文件里 |
| `replay.py` | 离线重放一次任务运行 |
| `batch.py` | 批量重放并汇总 |
| `host_eval/` | **宿主专用**：用仿真器内部状态做离线对照（`compare_sim_state.py`、`batch_eval.py`），以及挑选任务运行（`select_runs.py`，读宿主配置文件）。空间本体和适配层不得 import 这里的任何东西 |
| `tests/test_scene_space.py` | 合成场景的离线测试 + 隔离检查 |

## 怎么跑

用任何带 NumPy 的 Python；本机可用 `ora-runtime/robodojo-runtime/env/bin/python`（只当解释器用）。在 `ora-task-compat/spatial/` 目录下：

```bash
PY=/srv/zrh/ora-runtime/robodojo-runtime/env/bin/python
G=/srv/zrh/.isaac-test-data/work/ora-task-compat     # 先 python3 work/isaac_storage.py 确认已挂载
OUT=$G/_ops/spatial-scene-space

# 离线测试（合成场景 + 隔离检查）
$PY -B -m unittest scene_space.tests.test_scene_space

# 重放一次任务运行（只读它的 public/）
$PY -B -m scene_space.replay --public $G/generic/sweep_blocks/formal-ea6279e2/public --out $OUT/dev/sweep --images key

# 宿主侧对照（读仿真器内部状态；结果文件名带 PRIVATE，不能给模型）
$PY -B -m scene_space.host_eval.compare_sim_state --run $G/generic/sweep_blocks/formal-ea6279e2 --replay $OUT/dev/sweep

# 批量
$PY -B -m scene_space.host_eval.select_runs --generic $G/generic --out $OUT/runs-sensor-only.json
$PY -B -m scene_space.batch --runs $OUT/runs-sensor-only.json --out $OUT/batch-v1 --workers 6
$PY -B -m scene_space.host_eval.batch_eval --batch $OUT/batch-v1

# 真机格式：把一次仿真记录导出成录制文件夹，再从文件夹重放
$PY -B -m scene_space.adapters.recorded_folder --public <run>/public --out <folder>
$PY -B -m scene_space.replay --recorded <folder> --out <dir>
```

重放输出：`scene.json`、`scene-voxels.npz`、`scene-top.png`、`summary.json`、`summary.txt`、
`timeline.jsonl`（逐步：动作、预判、变化、核对）、`prediction-ledger.jsonl`、`replay-report.json`、`steps/`（逐步摘要和关键步骤俯视图）。

## 在循环里怎么用（接入或真机）

```python
sess = TaskSpaceSession(kin)                 # kin: 手臂名 -> ArmKinematics
sess.observe(first_snapshot)                 # 第一帧：桌面 + 团块
pred, plan = sess.predict_move("left", start_pose, target_pose, finger_q)   # 模型问"这样走会碰到谁"
sess.begin_action(action)                    # 动作前：按当前已知的空间做预判
sess.end_action(action, snapshot_after)      # 动作后：融合新帧、找变化、核对、记账
sess.summary(); sess.render("top.png")       # 给模型看的摘要和俯视图
```

## 已知限制（原型阶段）

- 体素 8 mm，第一层从桌面以上 3 mm 开始：矮于约 11 mm 的东西（平放的硬币、纸片）重建不出来。
- 团块没有名字；挨着的物体并成一团；被手挡住的小物体（夹在手指里的硬币）看不到。
- 物体内部按"实心到支撑面"假设填充；背面没看到的部分尺寸可能偏小。
- 粗物理只是按形状的定性猜测；重量、摩擦、是否固定都看不出来。
- 预判默认只扫手和手指（沿直线）；整条臂的扫掠接口有（`joint_path`），但重放里没有动作前的关节轨迹可用。
- 噪声、空洞、标定误差都没有真实数据验证；仿真深度无噪声、相机位姿无误差。
