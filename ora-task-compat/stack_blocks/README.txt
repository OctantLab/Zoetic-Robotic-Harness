stack_blocks / 双臂 B601-RS 的宿主兼容适配入口

本目录仅含任务专用源码。实际结果、私有诊断、USD、图像、深度、视频、
日志和运行缓存由 work/isaac_storage.py 分配到 Test/_linux-data.ext4。
不能在 .isaac-test-data 未挂载时直接创建运行文件。

无模型完整诊断（创建新 run_id，先排队取得全生命周期 GPU flock）：
  python3 -B work/ora-task-compat/stack_blocks/launch.py

原版 30mm、40mm 尺寸组的场景/传感器/重力保持/工作区检查：
  python3 -B work/ora-task-compat/stack_blocks/launch.py --layout-id 2 --quick
  python3 -B work/ora-task-compat/stack_blocks/launch.py --layout-id 8 --quick

--quick 不做动作序列或重复 reset；完整诊断做双臂小幅抬高、空爪开闭、
返回本运行初始位姿，并复测同一布局的 reset。未执行抓取与完整堆叠。
退出码 0 表示诊断程序完成，仍须读取 result.json 各项检查，不能当作任务成功。

默认采用正确桌面顶面 + 固定基座/安装桌面的显式允许接触。
全部原机器人球包络保留；只有 table-only 世界代价暂时忽略固定 base_link
的支撑接触，自碰撞、双臂筛查、所有移动连杆/手指与桌面的检查保持开启。
规划世界增加其他物体或改变支撑平面时，该例外拒绝继续使用。
--support-base-contact 显式选择此默认配置；--correct-table-proxy 是只有
高度修正的独立诊断变体；--legacy-table-proxy 仅用于旧代理对照审计。
所有配置仍须通过真实启动 IK/碰撞准入，不能用开关绕过预检。

视频生成（CPU，保存原始证据）：
  python3 -B work/ora-task-compat/stack_blocks/render_motion.py <Test内run目录>
输出为三路 640x536 H265/MP4；相机原生640x480，下加56像素项目/仿真时间栏。
motion_only 只连接动作区间，PTS 按 simulation_seconds 一倍速；不是全RGB归档。

后续宿主仿真入口：
  将本目录、work/ora-b601-pickup、ORA、work 加入独立进程 PYTHONPATH，
  在同一 GPU flock 下调用 adapter.make_session(config, output_root)。
  使用 launch.py 的固定源版本和原版 stack_blocks 配置。
  继续复用修复后的 b601-flat-v1.usdc、厂家 URDF/CuRobo、相机同步、
  TCP gripper_end、重力保持和按轴36/14Nm驱动；不重建共用资产。

适配器只在当前进程包装 RigidObject 的实时位姿读回和 reset 证据目录。
接触报告为宿主私有仪表。原版三块积木、桌面、质量、材质、碰撞形状、
重力与任务判定函数保持原版；替换机器人后不能称为官方原版基准成绩。

本目录及运行私有结果不能整体挂载给后续实验 CLI，尤其不能把数值可达性
目标、碰撞真值、环境USD、布局、诊断动作和既往结果作为模型经验回灌。
正式 CLI 仍需要与最终二进制/源码匹配的真实原生工具与私有标记隔离预检。
本入口没有加载/调用 SAM3、Contact-GraspNet 或实验 LLM，也不启动正式评测。

规划范围：SDK IK + 关节插补、冻结张开手指的保守机器人包络。
不保证完整场景/桌面/载荷的连续轨迹无碰撞。实际规划桌面代理高度由
planning-table-readback.json 检查，未通过时不能当成可靠桌面碰撞边界。
所有未测的承载接触、释放、叠放稳定、滑脱和高速穿越保持待验证。
