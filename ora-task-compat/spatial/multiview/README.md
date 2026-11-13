# 多视角采集与融合（原型）

模块归属：M04 观测发布、M05 工具层（尚未接入 harness，只是独立原型）。
状态：离线测试通过；用已录的任务运行验证过；**未在真机验证，未接入模型工具表，未跑过带模型的对比**。

## 它做什么

给它几张带位姿的 RGB-D 图（同一时刻的顶部 + 腕部，或手臂换了几个位置后拍的），它输出：

- 融合点云（5 mm 一格，每个点记着被哪些视角看到）；
- 桌面平面；
- 桌面上的物体团块：位置、包围盒、高度、朝向、从几个不同方向看到过、每个视角是"看到 / 被挡 / 视野外 / 没深度"、置信度；
- 一张给模型看的拼图：各视角原图 + 俯视正交图，同一个团块在每张图里是同一个编号；
- 需要时：为"想看清的区域"规划几个腕部相机的观察位姿。

所有输出都是从这几张图估出来的，不是场景的确定值；团块只是"一团东西"，不等于一个物体。

## 信息来源（仅传感器模式）

只用：本次任务运行的相机 RGB-D、相机标定、机器人自身读数（关节角、夹爪位姿、手指位置）、机器人自己的 URDF 和网格。
不用：仿真器内部状态、场景文件、别的任务运行的场景坐标。`tests/` 里有一项检查会扫源码，发现读 `private-*`、场景文件或导入仿真器模块就失败。

## 文件

| 文件 | 内容 | 依赖 |
|---|---|---|
| `frames.py` | 帧、平面、团块、融合结果的数据结构 | NumPy |
| `geometry.py` | 投影、位姿、体素、平面、连通域、凸包 | NumPy |
| `fusion.py` | 融合主流程 | NumPy |
| `render.py` | 拼图、俯视图、规划视角预览（自带 5×7 字体） | NumPy |
| `kinematics.py` | 读 URDF：正解、逆解、连杆包围盒 | NumPy + 标准库 |
| `rig.py` | 机器人装配信息：手臂基座、腕部相机安装变换、固定相机 | NumPy |
| `view_planner.py` | 观察位姿规划 | NumPy |
| `interop.py` | 转成三个空间原型的公共字段 | NumPy |
| `synthetic.py` | 测试用的小光线投射器和假设的深度噪声模型 | NumPy |
| `adapters/sim_harness.py` | 仿真适配：读 harness 的 `public/observations/` | + Pillow（读 JPEG） |
| `adapters/real_robot.py` | 真机适配：接口定义、采集循环、录制文件夹读取 | + Pillow（读 PNG） |
| `cli.py`、`offline_validation.py` | 命令行入口、批量离线统计 | |

核心库（表里前九个）不导入任何 Isaac / ORA / 仿真器模块，也不导入 Pillow、SciPy、OpenCV。

## 怎么跑

用运行环境里的 Python（系统 Python 没有 NumPy），在 `work/ora-task-compat/spatial/` 目录下：

```bash
PY=/srv/zrh/ora-runtime/robodojo-runtime/env/bin/python
RUN=<Test 容器里的一次任务运行目录，例如 .../generic/deposit_coin/formal-7787544e>
OUT=<Test 容器>/work/ora-task-compat/_ops/spatial-multiview/<名字>

# 融合：默认用第一个观测；--obs 指定若干个；--last N 用最后 N 个
$PY -m multiview fuse --run $RUN --obs obs-1e81e983053a406b --out $OUT
#   -> $OUT/collage.jpg  fusion.json  cloud.npz

# 规划观察位姿（默认用最后一个观测的机器人状态）
$PY -m multiview plan --run $RUN --arm left --target -0.128 -0.175 0.783 --radius 0.05 --out $OUT/plan.json
#   -> plan.json（含可直接交给 move_pose 的参数）  plan.preview.jpg

# 把观测导出成真机录制文件夹的格式，再用真机读取路径融合（两条路应当给出同样的团块）
$PY -m multiview export --run $RUN --obs obs-1e81e983053a406b --out $OUT/recording
$PY -m multiview fuse-folder --folder $OUT/recording --out $OUT/from-recording

# 测试
$PY -m pytest multiview/tests -q -p no:cacheprovider

# 批量离线统计（不带模型、不开仿真）
$PY -m multiview.offline_validation --root <.../generic> --out $OUT/stats --noise
```

实验输出只写 Test 容器，不要写到工作区。

## 主要做法

1. 每帧：去掉无效深度和深度断层处的像素，反投影到参考系，去掉落在机器人自身连杆包围盒里的点，只留手臂够得到的范围。
2. 合并成 5 mm 体素，每个体素记着哪些视角量到过它、最近是从多远量的。
3. 时间上更晚的视角如果"看穿"了一个体素，说明那里的东西已经不在了，删掉；同一时刻的视角看穿只做标记。
4. 找桌面：沿"上"方向做高度直方图，在面积够大的几层里取最高的一层，最小二乘精修，再只留最大的一片。
5. 视角对齐：两个视角都看到的地面格子上比较高度，拟合出"高度差 + 两个倾角"，超过 1.5 mm 才修，超过 2 cm / 2° 拒绝并告警。
6. 每个视角在桌面上实测自己的深度噪声；一个点要高出桌面 3.5 倍噪声（且不低于 8 mm）才算物体。近处的视角噪声小，所以小东西要靠近看。
7. 桌面范围内、高出门槛的点按 1 cm 格子做连通域，得到团块；逐个算尺寸、朝向、各视角状态、视角间深度残差、置信度。
8. 画拼图。

## 已知限制

- 团块编号只在一次融合内有效；没有跨时间的身份。
- 夹在手指之间的物体会被当成机器人的一部分滤掉（连杆包围盒外扩 1.5 cm）。
- 读不了的网格格式（如 ARX 的一个 GLB 文件）用连杆处一个 ±5 cm 的固定盒子代替。
- 置信度是手写的公式（点数 × 视角数 × 视角间一致性），没有用成败数据校准过。
- 透明、镜面、很薄的物体：仿真深度是完美的，没有暴露这些问题；真机上会有空洞和飞点，没测过。
- 视角对齐只修高度和倾角；手眼标定在水平方向的误差修不了，会表现为同一物体在两个视角里错开，`cross_view_residual_m` 会变大。
- 观察位姿规划查关节限位、声明的工作空间、最低高度、和另一只手臂的距离；可选再避开本次相机量到的表面（只查终点位姿的连杆原点、夹爪和相机，不查路上）；没看到的空间和自碰撞不查，必须交给会做碰撞筛查的执行层去执行。一次规划约 5–15 秒（纯 Python 逆解），没有优化。
- 真机适配只测了"写出文件夹再读回"的往返；镜头畸变不处理（要求输入已对齐、已去畸变）；相机时钟和关节读数时钟之间的偏差只用"最近读数不超过 50 ms"把关。
- 融合一次（3 帧 640×480）单线程约 1 秒；没有做增量融合。
