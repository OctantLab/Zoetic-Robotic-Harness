stack_blocks_by_language / 双臂 B601-RS

当前授权与范围
用户先批准单 seed Isaac 仿真诊断，再要求完整修复并逐项复验。
允许任务本地修复、同一 layout 23 的全新独立运行、模拟机械臂动作、无模型工具与 OS 隔离测试。
2026-10-30 用户澄清：SAM3、Contact-GraspNet等已有感知/抓取模型及对应工具允许使用。
此前临时禁用是四任务并行时的显存措施，不是永久的无模型实验要求。
后续用户要求“做一次实验，并解决问题”：已按修复后的指纹重做真实CLI资格；当前版本的3次CLI调用全部通过。
当前授权覆盖qualification与单seed小动作smoke；自动审批未批准formal模式，正式运行保持关闭。
不上传数据，不修改其他任务或共享机器人源码，不把宿主诊断历史提供给未来模型。

最新物理复验：compat-fca141c4，仿真正常退出，全部计划运动与公开工具检查通过。
最终可机器核验的总准入结论：
.isaac-test-data/work/ora-task-compat/stack_blocks_by_language/compat-fca141c4/NON_MODEL_ADMISSION.json
完整报告：同目录 REPORT.txt；最新索引：上一级 LATEST_REPAIR.json。
必须读取实际证据文件；本文不替代准入证明，也不表示真实 CLI 已经合格。
上述无模型验收是当时冻结配置的历史结果，不证明新的感知/抓取工具链已经接通或通过隔离测试。
最新真实CLI资格：qualification-644c4bde/qualification.json，passed=true。
smoke-31709f3e完成Isaac初始化后，因混合抓取器require_ready接口缺失退出，无CLI调用或策略动作。
该接口已补齐，并新增完整工具构造检查；真实模型复验models-qualification-64cdcda1已通过。
integration-qualification-45e74ede的17项回归及集成检查已通过；smoke-1f5198bb的小动作到位，但所有抓取候选不可达，整体验收失败；垂直姿态自碰撞已定位，补充通用倾斜/高度候选。当前代码qualification-644c4bde的3次真实CLI资格通过；最后验证smoke-cb40e4db已通过并正常退出：22个候选条目中4项IK可达，完成一次4mm空夹爪动作，到位误差1.37mm；130个物理采样完整。用户要求本次后停止，未继续修复或重跑。
smoke-6585ed04在Isaac初始化阶段SIGSEGV退出，尚无CLI调用或策略动作；原因未定，不能标记已修复。

感知/抓取模型接入
- 使用共享GPU锁和排队，按需加载；服务复用须先验证逐run隔离，不让四任务重复常驻四套模型。
- 输入限本run获准RGB-D、标定和机器人资料；输出候选/掩码必须绑定run和观测ID并保存审计。
- 不向LLM暴露环境真值、私有接触/评分、其他run数据；共享服务不能跨run复用缓存或记忆。
- formal_tools.py按run配置选择isolated或disabled；启用时接通vision_ground/vision_segment/grasp_plan/grasp_execute。
- isolated每次请求创建独立、无网络的bwrap进程，只有本请求输入和输出目录；SAM3与Contact-GraspNet依次加载退出。
- 已实测合成图SAM3分割、点云Contact-GraspNet候选及进程边界；完整仿真接线以smoke证据为准。
- 候选组合Contact-GraspNet与当前RGB-D/B601厂家几何的顶部抓取；数值模型仍实际调用，每项候选仍经原IK和碰撞检查。
- 原有8114/8115共享服务的输出/缓存路径不满足本任务存储规则，因此本任务不向其发送推理请求，也不修改或停止它们。
- 新配置同步冻结工具面、公开说明及源码指纹，旧无模型结果保持原样。
详细接入与验收计划见MODEL_MODULE_PLAN.txt。

本轮实际发现并修复
- 通用Contact-GraspNet客户端默认80mm预抓接近距离超出B601的50mm编译上限；改用厂家适配器既定40mm配置，接触位姿与50mm门槛不变。
- smoke验收要求至少一项候选的预抓取和接近段IK均可达；仅调用模型、仅通过编译或列出不可达候选，均不算通过。
- 跨run网络资格改用socket.if_nameindex()并保存实际接口列表；不再将未挂载/sys误判为网络未隔离。
- 隔离后端补齐require_ready：实查本地启动前提，明确不代表常驻模型已加载或真实推理已通过；完整B601工具构造回归通过。
- 17项回归通过；修正后的真实合成模型产生4个可编译候选，三次原生CLI资格通过。
- smoke-bfc83026候选编译被拒、smoke-7205ed58候选全部不可达，均由POST_REVIEW.json明确不准入。
- qualification-0f819716网络资格检查误用未挂载的/sys而失败；修正并实测接口列表后通过。全部历史证据保留。

之前已完成的物理修复
- 桌面代理从0.740m修正为与真实台面一致的0.765m；仅固定基座/支撑面豁免。
- 控制目标从上一应用目标连续插补，0.20rad/s和0.40rad/s²限制速度/加速度；
  加入有界D/K速度前馈，积分只在终点保持阶段积累，解决实际路径偏离和到位振荡。
- 原有重力、仿真驱动增益和36/14Nm力矩上限保持不变；不是靠放宽3mm标准通过。
- 到位还要求姿态≤0.015rad、关节≤0.004rad及实测编码器速度稳定连续0.12s。
  SDK速度与位置导数不一致，保留原始值并明确标记；控制验收用250Hz位置差分。
- 重复reset、三相机同步、完整float32深度、公开工具、取消/幂等/终态查询、
  当前run观测绑定、私有离线评估、OS文件/进程/网络隔离均有独立测试。
- 随机三相机字符图与全数组深度哈希用于未来真实CLI资格；答案仅宿主持有。
- 清除公开契约继承的旧阈值和时限；除说明方法外AST完全一致，运动逻辑没有在复验后改变。

已测范围与限制
双臂25mm小动作、空夹爪、四条大幅路径与归位、两臂观测驱动的低位接近/下降/退开/归位。
大幅路径位置误差≤1.45mm；低位段≤0.51mm；归位≤0.57mm。
23520个物理采样中未记录到超过0.1N的受力接触；记录完整。此结论不代表所有路径零碰撞。
第5次reset出现上游无界面Kit属性窗口回调异常；后续reset、图像、工具与物理动作通过。
未验证带载抓取、释放稳定性或完整叠放成功；不属于原版X5官方benchmark。
原版400控制周期仅作来源；B601适配器每段20s仿真、episode600s仿真、动作RPC600s墙钟。

入口与证明
launch.py --worker repair_probe.py --layout-id 23：获准范围内宿主复验，每次新run。
launch_formal.py --mode qualification|smoke|formal：必须有对应用户授权文件；不会自动运行。
smoke/formal要求当前完整源码/资产/二进制指纹匹配的非模型与真实CLI证明；formal还要求smoke证明。
真实资格已完成3次原生CLI会话；smoke最多4轮CLI和一次≤5mm空载运动。CLI次数不是底层API请求数。
真实CLI资格使用gpt-6-astra/high；没有模型调用硬超时，实际请求与token由原生审计统计。

数据
全部持久输出、日志、缓存和视频后端位于STORAGE/Test/_linux-data.ext4，UUID ZRH_STORAGE_UUID。
三路原生RGB-D为640×480；派生H265视频1280×960，底部56px时间栏不参与几何。
motion_only按动作仿真时间1x播放，省略等待；原始RGB和数值深度保留，视频不作为全覆盖归档。
保留原始失败诊断和修复复验，未迁移或删除原始证据；只审计回收已退出的可重建缓存。

宿主指南：TASK_EXECUTION_GUIDE.txt。当前冻结工具配置的公开说明：POLICY_MANUAL.txt。
本README、指南、报告、seed和诊断轨迹禁止进入未来模型的run文件系统或记忆。

最后验证报告：.isaac-test-data/work/ora-task-compat/stack_blocks_by_language/smoke-cb40e4db/REPORT.txt
尚需改进清单：同目录REMAINING_ITEMS.txt，共7项；含候选覆盖、初始化SIGSEGV、带载任务、夹爪标定、存储容量、排队后指纹复核和原始速度/初始化警告。
