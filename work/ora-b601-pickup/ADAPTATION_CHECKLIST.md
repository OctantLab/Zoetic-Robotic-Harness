# B601-RS 适配清单（harness v0.3，2026-11-09 重写）

本文件取代数据容器里的旧 `ADAPTATION_CHECKLIST.txt`（2026-10-27 23:05 写成）。旧清单的
驱动参数和腕部相机位置在 10-28 早上被代码修改后没有同步。**以代码为准**，依据：
1. 代码修改时间晚于旧清单（motion_profile 10-28 04:13，camera_adapter 07:16，robot_adapter 07:21）。
2. 10-28 之后约 130 个 B601 运行都用这份代码；运行内的读回值与代码一致
   （例：`push_T/formal-66698b46/private-drive-diagnostics/readback.json`、`camera-mount-reset-repair.json`）。
机器可读的同一组数值在 `ora-task-compat/robodojo_generic/robots/b601.json`。

## 与旧清单不一致、现已更正的项
| 项目 | 旧清单 | 现行值（代码与运行读回） | 来源 |
|---|---|---|---|
| 手臂关节力矩上限 | 全部 14 Nm | 关节 1–3：36 Nm；关节 4–6：14 Nm（取自 URDF） | robot_adapter.arm_effort_limits |
| 手臂刚度 / 阻尼 | 1200 / 60 | 关节 2、3：4800 / 120；其余 1200 / 60 | robot_adapter.arm_drive_gains |
| 腕部相机安装位置（相对 gripper_end） | [-0.12, 0, -0.16] m，XYZ [180, -36.87, 90]° | [-0.06, 0, 0.08] m，对准点 [-0.0075, 0, 0]，XYZ [0, -33.27, 90]° | camera_adapter.MOUNT_POSITION_M / MOUNT_FOCUS_M |

## 保持不变的原版内容
场景与布局（沿用 ARX 的 `Eval_Layout/RoboDojo/arx_x5/0`）、原版评估器、两臂基座位置
[±0.3, -0.45, 0.765]、顶部相机、SAM3 与 Contact-GraspNet。

## B601 专属内容
- 资产：厂家 USD 展平为 `b601-flat-v1.usdc`（哈希见 `robot.manifest.json`），URDF、cuRobo 配置。
- 控制坐标系 `gripper_end`，本地 +X 接近、+Y 夹爪开合；指尖在其前方 7.5 mm。
- 夹爪：两指各 0–50 mm，力上限 30 N，速度 0.1 m/s，刚度 2300 / 阻尼 100。空夹读数与薄物体阈值
  未标定（`robots/b601.json` 中标为 provisional）。
- 碰撞球：631 个网格体素球；手指另有 8 mm 精细球（`robot_refined/finger-spheres.json`）。
- 规划：只做 IK（不预热轨迹优化器，省显存）；link3/link5 自碰撞守卫。
- 腕部相机：独立传感器支架，每次渲染按实测末端位姿同步；每次观测做外参检查（2 mm / 0.01 rad）。

## 启动时的检查门（每个运行都会执行并留证据）
| 检查 | 标准 | 证据文件 |
|---|---|---|
| 资产哈希 | 与冻结记录一致 | source-manifest.json |
| 正解 FK | ≤ 2 mm / 0.02 rad | robot-fk-qualification.json |
| IK | 当前位姿与 +20 mm 都可解 | robot-ik-qualification.json |
| 相机构造与外参 | 构造未被改写；外参 ≤ 2 mm / 0.01 rad | camera-construction-checks.json、camera-mount-gate.jsonl |
| 渲染几何 | 渲染包围盒与物理位姿 ≤ 0.5 mm / 0.002 rad | robot-render-quality-contract.json |
| 驱动读回 | 重力开启；力矩上限与 URDF 一致 | private-drive-diagnostics/readback.json |
| 机器人档案 | 与 ORA 描述符一致 | robot-profile.json（v0.3 新增） |

## 已知限制
- 夹爪开口、指垫接触几何、夹持力都没有实物标定。
- 布局按 ARX 设计，B601 在不少位置够不着或只能侧抓（见 KNOWN_LIMITATIONS.md）。
- 复合工具（v0.3）的接触判定参数在 B601 上只做过脚本验收，未经 LLM 正式运行。
