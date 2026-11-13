# active_probe：带 IMU 的相对位姿估计与主动小幅探查（原型）

分支 `spatial-active-probe`，未合并。模块归属：观测与工具（M04 观测发布、M05 工具层）；会动机器人的部分只是调用动作（M06 执行通道、M07 执行器），没有改它们。
分析与数字见 `collab/notes/20261113-claude-IMU与主动探查-分析.md`，交接见 `collab/inbox/to-claude/20261113-claude-IMU与主动探查-原型.md`。

## 目录

| 文件 | 作用 | 依赖 |
|---|---|---|
| `se3.py` `frames.py` | 位姿数学；帧、IMU 序列、团块、桌面的数据结构 | NumPy |
| `imu.py` `imu_models.py` | 陀螺仪积分、重力方向、姿态先验及其不确定度、纯加速度计积分（用来量漂移）；由轨迹合成 IMU；噪声模型及每个数的出处 | NumPy |
| `registration.py` `relative_pose.py` | 桌面拟合、俯视相关、点到面配准、自检；两帧 RGB-D（可带 IMU）的相对位姿 | NumPy |
| `blobs.py` | 桌面、团块、俯视外形 | NumPy |
| `probe_plan.py` | 安全区域 `SafetyZone`（总开关默认关）、小推 `plan_push`、夹起小转 `plan_lift_rotate`（后者未验证） | NumPy |
| `probe_analyze.py` | 探查前后对比：位移与转角、哪些点一起动、新看到的面、力矩指标、是否越界 | NumPy |
| `kinematics.py` | URDF 正解与雅可比（力矩换算末端力用）。正解已与录制的夹爪位姿读数核对：58 个观测最大差 0.0005 mm；雅可比只与数值差分核对过 | NumPy + 标准库 |
| `synthetic.py` | 小型光线投射场景，给测试提供已知答案 | NumPy |
| `interop.py` | 与 `collab/notes/20261113-spatial-公共约定.md` 的字段互转 | NumPy |
| `adapters/harness_recorded.py` | 读已结束任务运行的 `public/observations/`（模型看到的那些文件） | + PIL |
| `adapters/sim_imu.py` | 仿真侧的"IMU 传感器"：由录下的手臂运动合成读数 | NumPy |
| `adapters/harness_live.py` | 在运行中的 harness 里执行一次小推：每一步都是普通工具调用 | harness 进程内 |
| `adapters/realsense_folder.py` | 真机侧：录制文件夹格式、读取、`rs-convert` IMU 表格导入；`UNVERIFIED` 列出未验证项 | + PIL |
| `host_eval/` | **宿主私有**：用仿真器内部状态做离线对照。核心库和适配层都不导入它 | harness 进程内 / 标准库 |
| `tools/sim_probe_launch.py` `tools/sim_probe_worker.py` | 开一个不带模型的 B601 仿真做一次小推；不改共用文件，只在启动时把 worker 脚本换成包装脚本 | harness |
| `tests/` | `test_core.py`（合成场景，7 项）；`offline_relpose.py`、`offline_probe.py`（录制数据）；`camera_shift_gain.py`（顶部相机移动的收益） | |

## 怎么跑

```bash
PY=/srv/zrh/ora-runtime/robodojo-runtime/env/bin/python
cd <worktree>/ora-task-compat/spatial/active_probe
$PY -B tests/test_core.py
G=/srv/zrh/.isaac-test-data/work/ora-task-compat
$PY -B tests/offline_relpose.py --runs $G/generic/<任务>/<run> ... --out $G/_ops/spatial-active-probe/<名字>
$PY -B tests/offline_probe.py --run $G/generic/push_T/<run> --out $G/_ops/spatial-active-probe/<名字>
$PY -B host_eval/compare_probe.py --run $G/generic/push_T/<run> --analysis $G/_ops/spatial-active-probe/<名字>/analysis.json   # 宿主私有
$PY -B tools/sim_probe_launch.py --task push_T --layout-id 36 --arm left --enable-active-probe --push-m 0.010   # 先看显存和 COORDINATION.md
```

不加 `--enable-active-probe` 时只观察和规划，机器人不碰任何东西。

## 已知限制（原型）

- 模块是平铺的顶层名字（`imu`、`frames` 等），靠 `sys.path` 导入；合并前应改成包内相对导入，避免和别的模块重名。
- 相对位姿默认场景里有一张看得见的桌面，且两次拍摄时相机都停稳；两帧之间场景自己变了会被标成"互相矛盾"而不给结论。
- 机器人自身的滤除只有简化办法（见公共约定第 8 节）。
- 探查分析假设物体在桌面上平移加绕竖直轴转动；倒了能认出来但不给位姿。物体薄、点少、转角大时转角不准。
- 推动速度上限和力矩上限现在的工具没有入口，计划里写了但没法强制（见交接说明的待定事项）。
- harness 目前不发布每个控制周期的关节力矩，力矩指标只在合成数据上测过。
