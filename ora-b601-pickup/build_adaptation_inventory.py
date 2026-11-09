"""Host-only historical inventory; never import this report into an agent run."""
import ast
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'reports/visual-physics-repair-20261028'

def main():
    import sys
    sys.path.insert(0,str(ROOT/'work'))
    from isaac_storage import require_data_path
    require_data_path(OUT)
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    def add(name,files,function,implementation,status,evidence=()):
        paths=[]
        for relative in files.split('|'):
            p=ROOT/relative
            if not p.is_file():raise FileNotFoundError(p)
            symbols=[]
            if p.suffix=='.py':
                try:symbols=[dict(name=n.name,line=n.lineno) for n in ast.parse(p.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
                except SyntaxError:pass
            paths.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),symbols=symbols))
        rows.append(dict(id=len(rows)+1,name=name,files=paths,function=function,implementation=implementation,status=status,
                         evidence=[str(ROOT/p) for p in evidence]))
    A='work/b601-rs-20261022/';V='work/b601-vision-control/';B='work/ora-b601-pickup/'
    add('01 原厂资产下载、来源与完整性',A+'download.py|'+A+'download-isaac.py|'+A+'REPORT.html',
        '保存厂家 B601-RS 机械、相机和 Isaac 资产及许可证。','分别获取 reBot-DevArm 与 reBot-Isaacsim 固定版本；下载清单记录 Git blob 与 SHA256；原始文件保留。',
        '历史报告：379个文件、313087036字节；不是所有机械配置都已验证。')
    add('02 首次 Isaac GUI 导入和关节驱动',A+'demo.py|'+A+'launch.py|'+A+'supervise.py',
        '让官方 USD 在 Isaac Sim 5.1 中实际运行。','使用六旋转关节和两手指关节；保持机器人原点，场景整体相对移动；Play重建驱动，处理嵌套 resetXformStack 的复位问题。',
        '历史60步驱动验证；不能据此认证全工作区、完整碰撞或抓取。',[A+'REPORT.html'])
    add('03 双 RGB-D 相机与模式切换','work/b601-rgbd-20261022/camera_rig.py|work/b601-rgbd-20261022/camera_control.py',
        '固定/腕部 RGB、深度、内外参以及 GUI 预览。','RGB-D/RGB/关闭三种模式独立挂接 annotator；暂停时 delta_time=0 刷新；深度为米制光轴Z，保留无效值。',
        '历史9种组合与实时切换通过；640×480理想相机，未标定真实 D405 噪声。',['work/b601-rgbd-20261022/README.txt'])
    add('04 最早的外部控制插件','work/b601-control-plugin/demo.py|work/b601-control-plugin/control.py|work/b601-control-plugin/README.txt',
        'HTTP控制、观测、开始/结束/停止与编号去重。','主仿真线程执行平滑关节目标；区分请求编号、实际状态和未知结果；客户端只连接本机；相机与关节打包同帧观测。',
        '历史CPU/HTTP和Isaac集成证据；不等同 ROS2 或实体机械臂驱动。')
    add('05 输送线工位合成与瓶子碰撞','work/b601-conveyor-20261025/demo.py|work/b601-conveyor-20261025/README.txt',
        '在生产线附近安装 B601 并保留实体碰撞。','平移生产线而非随意平移嵌套机器人；瓶子覆写为32边凸碰撞、1mm接触偏移；源资产不改。',
        '历史360步、接近IK通过；输送带/气缸未驱动，非全路径无碰撞证明。')
    add('06 密闭空间布局与整机边界检查','work/b601-enclosure-20261025/layout.py|work/b601-enclosure-20261025/validate_layout.py|work/b601-enclosure-20261025/pose_fit.py',
        '把机器人放进用户要求的低矮受限工作空间。','米制平台/顶板/侧壁独立几何；整机可见网格顶点变换检查；定期越界检查。',
        '历史尺寸/落稳/初始网格包络验证；不是受限CLI可用的环境真值。',['work/b601-enclosure-20261025/README.txt'])
    add('07 亚克力围护、塑料平台及底座旋转','work/b601-acrylic-20261025/layout.py|work/b601-acrylic-20261025/demo.py|work/b601-acrylic-20261025/validate_layout.py',
        '27×35cm平台、45cm净距、透明围护与可旋转J1。','围护IOR1.49/12mm光学近似、乳白非金属PBR；J1实际±5°往返并回零。',
        '历史J1最大误差0.00381°；厂家±160.428°限位不等于空间内全角度可用。',['work/b601-acrylic-20261025/README.txt'])
    add('08 真值驱动随机抓瓶、摇晃、转移、放稳','work/b601-bottle-transfer-20261025/planning.py|work/b601-bottle-transfer-20261025/transfer.py|work/b601-bottle-transfer-20261025/validate_run.py',
        '早期不调用模型的闭环搬瓶原型。','随机平台落点、右台空位搜索、IK包络检查；离台随动判定；2.8秒摇晃和6秒连续转移；释放退开后稳定检查。',
        '明确使用场景真值；不能把代码/轨迹作为受限CLI模板。物理摩擦抓持，无附着/搬运瞬移。',['work/b601-bottle-transfer-20261025/README.txt'])
    add('09 缩小平台和称重演示','work/b601-weighing-cell-20261026/layout.py|work/b601-weighing-cell-20261026/scale_model.py|work/b601-weighing-cell-20261026/validate_cell.py',
        '两平台缩为20.25×26.25cm并加独立秤盘。','场景几何、显示与碰撞独立；根据瓶子位置和USD质量更新显示。',
        '显示是几何质量估算，不是真实力传感器，也不能证明瓶子接触秤盘。')
    add('10 受限模型数据边界与每次独立运行',V+'HARNESS_RULES.txt|'+V+'run_access.py|'+V+'sibling_executor.py|'+V+'controller_launch.py',
        '每个run独立沙盒、记忆、执行通道和白名单数据。','只挂载本轮传感器、机器人设计及冻结独立标定；隔离宿主环境USD、其他run、私有记录器与网络出口。',
        '历史隔离有专门资格证据；新代码不能沿用过期预检。该旧harness与ORA网关是不同实现。')
    add('11 模型/工具调用及发送前审计',V+'audit.py|'+V+'broker.py|'+V+'providers.py|'+V+'native_codex.py|'+V+'provider_cli.py',
        '多后端接口与模型输入/输出、附件、用量记录。','发送前写审计、失败阻止发送；内容哈希与调用状态、耗时/token记录；token未返回时保持未知。',
        '提供接口不等于每个第三方后端都完成真实账号联调。')
    add('12 RGB-D几何工具和测量来源',V+'geometry.py|'+V+'calibrate_rgbd.py|'+V+'calibration_binding.py|'+V+'robot_tools.py',
        '像素/深度转点、区域统计、平面估计和机器人运动学。','用内参K反投影，再按公开相机外参变换；无效深度过滤；测量附来源、坐标系和不确定性。',
        '图像估计不是隐藏物体真值；不能保证玻璃表面厘米级精度。')
    add('13 动作队列、取消与保留夹持',V+'robot_queue.py|'+V+'control_protocol.py|'+V+'runner.py|'+V+'execution_budget.py',
        '动作终态可查询；运动时不会恢复旧张爪目标。','部分失败/取消的闭合保留实测手指状态；六轴和夹爪分别判断；40轮/3600秒只限制新模型调用，单次模型请求不设硬超时。',
        '18次目标保持回归通过，但当时18次六轴动作均partial；不能写成18次抓取成功。',[V+'repair-v4-gripper-20261027/authorized-bench-report.txt'])
    add('14 独立18次夹爪传感器台架',V+'gripper_bench.py|'+V+'gripper_profile.py|'+V+'publish_gripper_profile.py',
        '区分空闭合、单侧、双侧、试抬和滑脱的传感器特性。','120Hz、2/5/8N条件各重复；私有夹具验证后仅公开传感器统计及适用范围，不给夹具坐标/轨迹。',
        '空/单/双侧各3/3；试抬2/3、滑脱2/3、轻触0/3；不是通用1N门槛认证，也不能直接迁移到当前250Hz ORA参数。',[V+'repair-v4-gripper-20261027/authorized-bench-report.txt'])
    add('15 设备资料与缺失项管理',V+'build_device_information.py|'+V+'device_information.py|'+V+'device_information.txt',
        '把可真实提供的机器人设计/标定资料整理给模型。','资料冻结哈希、来源与适用范围；未实测值保留缺失，和环境建模分离。',
        '旧版本含19项实测缺失，不能把名义尺寸当实机标定。')
    add('16 相机分辨率、时间栏和无损深度',V+'observations.py|'+V+'depth_codec.py|'+V+'camera_footer.py|'+V+'isaac_adapter.py',
        '旧工位1280×960 JPEG75、float32深度无损NPZ。','深度独立depth键、不改NaN/Inf；底56像素时间栏排除几何；动作时约0.1秒墙钟间隔截图，等待不重复存图。',
        '当前ORA原生相机仍640×480；派生1280视频不是新增图像分辨率。')
    add('17 H265动作时间视频及历史规则区分',V+'media.py|'+V+'sparse_video.py|'+V+'finalize_wallclock_videos.py|'+V+'finalize_motion_videos.py',
        '生成可核验的H265/MP4和时间映射。','早期墙钟等待延长末帧；后来motion_only只保留动作，并按simulation_seconds生成一倍速PTS；旧档案不重写。',
        'H265/分辨率/完整解码和时长需逐视频核验。')
    add('18 私有真值/接触离线评估',V+'private_truth.py|'+V+'private_truth_fixture.py|'+V+'evaluation.py',
        '对穿透、掉落和动作结果做宿主离线排查。','仿真步只读采样、外部记录、哈希链；与模型文件、进程和回馈分离；AABB重叠不直接称穿透。',
        '缺少接触流的旧实验不能追溯认证无穿模；未提供字段保持未知。')
    add('19 双seed与模型对照、交付',V+'run_parallel_trials.py|'+V+'run_comparison_campaign.py|'+V+'package_trial_batch.py',
        '独立并行实验、阶段上传门控与报告清单。','冻结相同设备资料；阶段结束生成manifest，远端元数据/完整读回校验通过才放行下一阶段。',
        '不同随机seed两例不是模型统计排名；旧package_run_reports.py硬编码结论不应复用。')
    add('20 ORA中的B601注册和原场景保留',B+'bootstrap.py|'+B+'robot_adapter.py|'+B+'session.py',
        '替换机器人，复用原ORA工具/执行器和原桌面。','进程内注册b601_rs类/配置；六轴、两指、固定根、gripper_end、base、双臂和相机映射；运行路径与版本绑定。',
        '机器人替换后属于自定义实验，不是原版官方分数；不修改原X5资产。')
    add('21 B601源URDF和631球规划几何',B+'prepare_robot.py|'+B+'robot/geometry-audit.json|'+B+'robot/robot.urdf|'+B+'robot/curobo.yml',
        '提供CuRobo可用的B601设计、关节约定和碰撞近似。','修正mesh绝对路径；三维AABB网格外接球最大单元30mm；合并固定关节碰撞组，记录相邻豁免。',
        '保守近似，可能误拒绝；并非实际PhysX cooked mesh，也不是完整场景模型。')
    add('22 IK分发、关节映射与多解选择',B+'ik_planner.py|'+B+'test_ik_dispatch.py',
        '让原ORA调用真正的B601 CuRobo IK。','单机器人32种子IK、真实关节名和gripper_end、1mm/.02rad求解容差；保留原生约束与多解筛选；不启动不可承受的大型MotionGen。',
        '基础14点GPU检查通过；IK成功不保证载荷路径或所有姿态可达。')
    add('23 自碰撞和双臂路径筛查一致性',B+'kinematics_adapter.py|'+B+'test_collision_binding.py',
        '修复NumPy路径筛查和CuRobo手指冻结姿态不一致。','把锁定的0.05m手指位移按joint原点旋转写入固定变换，使用同一球几何；重建双臂筛查。',
        'CPU两姿态、双臂一致性通过；手指为冻结张开包络，不认证闭合扫掠。')
    add('24 CGN/PCA到B601工具坐标转换',B+'b601_tools.py|'+B+'test_grasp_frame.py|'+B+'test_b601_topdown.py|'+B+'test_b601_tool_binding.py',
        '把抓取网络输出转换到B601 gripper_end并绘制真实含义预览。','独立compiler身份；+X接近/+Y夹紧；名义接触中心-7.5mm；40mm预抓偏移；替换X5/Panda几何和封闭结果schema。',
        'CPU及真实GPU感知接口通过；候选宽度不是实测夹紧力或成功概率。')
    add('25 腕部相机重新布置与逐帧标定门控',B+'camera_adapter.py|'+B+'qualify_camera_framing.py|'+B+'audit_camera_review.py|'+B+'test_camera_adapter.py',
        '修复抓取时看不到目标、USD祖先变换叠加和相机姿态不一致。','根级非物理传感器rig按实测gripper_end同步；旧[-.12,0,-.16]m安装有桌下风险；现为[-.06,0,.08]m、朝向名义指腹中心；每帧检查物理/渲染光学位姿。',
        '旧位姿门控不足以证明机器人视觉同步，现增实际RTX连杆检查；新相机通用包络检查通过，但没有实体支架质量/碰撞资格认证。')
    add('26 生产线玻璃瓶迁入ORA与任务边界',B+'prepare_production_vial.py|'+B+'production_vials.py|'+B+'vial_lift_task.py',
        '同一瓶子资产加入原桌面，seed仅改变两瓶位置。','物理启动前生成，随机位置避开原杂物并落稳；旧剪刀成功判据停用；私有逐步高度轨迹仅用于离线分析。',
        '高度证据不等于稳定夹持；不允许运行时给模型真值成功标签。')
    add('27 厂家力矩、重力与逐刚体接触注册',B+'robot_adapter.py|'+B+'drive_diagnostics.py|'+B+'test_drive_repair.py',
        '修复全部六轴被覆写成14Nm和嵌套刚体漏接触报告的问题。','从源URDF读36/36/36/14/14/14Nm；遍历全部嵌套刚体启用重力与contact API；启动读回真实力矩上限和20个刚体重力状态。',
        'GPU读回通过；保留厂家上限，未照抄X5的100Nm或关闭重力。')
    add('28 B601运动窗口与进展停滞规则',B+'motion_profile.py|ORA/ora/environment/backends/robodojo/motion_stall.py|ORA/ora/contracts/gripper_feedback.py',
        '避免直接照搬X5固定0.8秒和三采样停滞规则。','普通动作20..75tick窗口按关节距离计算；三tick低步长后再检查残差/末端进展；保持真实阻挡停止和夹持目标。',
        'CPU回归和实际运动通过；不保证所有重载或碰撞场景都能到位。')
    add('29 深度坏帧复取及同帧导出',B+'sensor_diagnostics.py|ORA/ora/environment/backends/robodojo/observation.py',
        '处理腕部整幅Inf，防止校验一帧却导出另一帧。','保存私有原始坏帧；最多3次读取、每次4个render-only刷新；断言物理时间未推进，返回实际验证过的raw。',
        '可恢复渲染瞬态；不能制造缺失深度，也不认证真实透明物测距。')
    add('30 每步驱动和停止原因证据',B+'drive_diagnostics.py|'+B+'analyze_stop_causes.py|'+B+'validate_drive.py',
        '回答哪一动作因何规则停止、当时碰到了什么。','记录q/qd/目标/增益/限制、关节投影力与每个接触对象的法向力/分离；区分触发代码与根因推测。',
        '已记录风扇118.92N、台面67.57N、钢琴328.32N等原失败动作证据；接触出现不独自证明唯一根因。',[B+'reports/repair-20261028/final-contact-validation.json'])
    add('31 旧剪刀成功和桌下穿模复核',B+'inspect_archived_finger_geometry.py|'+B+'camera-framing-061b51dd/camera-review/REPORT.txt',
        '区分旧高度判定、视频回放和实际碰撞证据。','实测机器人状态变换厂家STL；各1020步与名义桌面筛查；保留“非实际cooked collider”限制。',
        '最低名义指爪约高2.64mm；不能据此否定用户所见或认证无穿模。',[B+'reports/repair-20261028/scissors-all-step-finger-screen.json'])
    add('32 本轮补齐三项ORA几何辅助',B+'build_public_geometry.py|'+B+'ora_geometry_binding.py|ORA/ora/extensions/b601/descriptor.json|'+B+'test_parity_geometry.py',
        '启用观察净空、抓取对称选择、移动对称选择。','从厂家URDF/STL提取全手指AABB和开合轴；哈希绑定；复用ORA深度测量；一般关节余量可比，第6关节专属余量保持null。',
        'CPU闭合schema/双臂分发通过；GPU实测观察净空、对称抓取以及关节余量返回有效。')
    add('33 本轮修复承重关节的重力静差',B+'robot_adapter.py|'+B+'MANUAL.txt',
        '在不关重力、不提高厂家力矩上限的条件下改善试抬跟踪。','J2/J3刚度1200→2400→4800，阻尼60→84.8528→120，其余不变；每次调整独立记录，新run读回并在相同台架瓶位下重新抓取。',
        '1200与2400均出现过约14.5mm跟踪残差；2400也曾完成完整抬升。最新4800结论见验证报告，不挑选成功掩盖复测失败。属于仿真调参，不是实机参数认证。')
    add('34 本轮集成资格场景和回归',B+'qualify_motion.py|'+B+'qualify_grasp.py|'+B+'assess_qualification.py|'+B+'render_qualification_media.py|'+B+'test_parity_geometry.py|'+B+'test_drive_repair.py',
        '分离机器人自身能力与原桌面障碍影响。','场景A清空杂物并保留真实瓶子/桌面；场景B保留原杂物同瓶位；只用本次公开RGB-D和机器人IK工具出动作；正常候选拒绝按公开错误封装记录、改试其他候选；私有记录在结束后审阅。',
        '各次运行独立保存，失败不覆盖；旧2af4e371台架发现视觉滞后与桌面接触，已撤销干净通过结论；新结果见本目录REPORT.txt。')
    add('35 ORA真CLI联调及执行记录',B+'run_trial.py|'+B+'context_window.py|'+B+'responsive_wait.py|'+B+'supervise_vial_batch.py',
        '真实Codex CLI接入原ORA工具，保留逐轮公开说明和用量。','网关模型请求不设单次超时；每轮文件审计、预算、图像上下文整理；动作通过Supervisor执行。',
        '本轮资格测试不调用LLM；新代码后的正式CLI隔离/工具资格仍须重新执行，旧绿灯不能算本轮验证。')
    add('36 ORA报告、视频和交付清单',B+'finalize_trial.py|'+B+'supervise_trial.py',
        '将运行记录变成报告与三路视频。','动作timeline按仿真秒合成HEVC、校验尺寸/时长/解码；原生640图像派生1280×960并附项目/仿真时间。',
        '不把进程正常退出当任务成功；不同任务必须使用自己的真实评估报告。')
    add('37 非相邻连杆漏检修复与源网格自碰撞筛查',B+'self_collision_guard.py|'+B+'kinematics_adapter.py|'+B+'test_collision_binding.py',
        '补上B601第3、5连杆实际可互撞、却被粗球模型相邻豁免漏掉的问题。',
        '从厂家collision STL构造凸包，使用两物体面法向寻找分离轴，保留0.5mm规划余量；按关节最大增量0.02rad采样路径。覆盖旧球模型无法区分的正常近邻和折腕自接触；不修改PhysX碰撞或关闭自碰撞。',
        '正常home姿态保持可用，折腕反例在执行前被拒绝；未采用完整边叉积轴，可能保守误拒绝。离散源几何检查不等于连续碰撞或cooked collider认证。')
    add('38 运行参数、质量惯量与多姿态FK读回',B+'qualify_motion.py|'+B+'drive_diagnostics.py',
        '避免源码参数写对但实际PhysX采用了别的值。',
        '逐关节读回力矩上限、增益和速度；逐刚体重力状态；质量与惯量有限正值检查；多姿态把CuRobo FK与实际TCP相比较；每次资格运行保存实现文件SHA256。',
        '只证明本次仿真参数与运动学一致性；正值惯量不证明质量分布符合实物。实际通过项见VALIDATION.json。')
    add('39 刚体层级扁平化与版本化派生资产',B+'prepare_visual_physics_assets.py|'+B+'robot/b601-flat-v1.json',
        '修复本机嵌套刚体渲染逐层滞后造成的散架外观。','刚体改为同级；重映射关节/连接，保持绑定矩阵、锚点、质量和惯量；源/构建器/输出SHA256绑定；不移动物理刚体迎合画面。',
        '新GPU两场景可见连杆RTX与PhysX一致；不认证画面外全部网格。')
    add('40 实际RTX连杆同步采集门控',B+'render_geometry_gate.py|ORA/ora/environment/backends/robodojo/camera_capture.py|'+B+'test_visual_physics_repair.py',
        '相机正确但机器人零件仍在不同帧时拒绝采集。','私有bbox3D与实时物理连杆比较；0.5mm/0.002rad容差、连续2次通过，最多64次无物理推进渲染；不通过就拒绝输出。',
        '滞后反例、连续通过及超时关闭测试通过；不向模型导出私有语义。')
    add('41 玻璃瓶分段凸碰撞体',B+'prepare_visual_physics_assets.py|'+B+'scene-assets/production-vial-v3.json',
        '修复18mm等径柱在瓶颈/铝封/瓶盖处过粗。','求Glass/Crimp/Cap实际外表面水平截面，17段凸形；0.5mm接触偏移、rest0；保留质量/惯量/重力、可见网格和原文件。',
        '新v2两次动作承力接触穿透低于0.1mm，v3首次为0.154mm；各run分别记录，外轮廓近似不是实物测量或全场景认证。')
    add('42 RGB-D台面净空候选与执行门控',B+'grasp_clearance_proposals.py|'+B+'grasp_clearance_gate.py|'+B+'b601_tools.py',
        '避免手指及相机进入当前观测支撑面。','当前公开深度估计平面；全手指行程与通用相机包络至少5mm净空；最多20mm向上生成新ID候选并重新编译/IK；保留原候选，缺数据则拒绝。',
        '危险候选实际被拒绝，新候选完成抬升；父网络分数不是修正后校准分数；不覆盖全臂连续扫掠。')
    add('43 渲染、接触和随动联合复核',B+'assess_visual_physics_repair.py|'+B+'audit_vial_render.py|'+B+'qualify_grasp.py|'+B+'render_qualification_media.py',
        '区分视觉错位、真实接触、离台随动和报告误判。','分别检查采集门控、每步相机包络、接触分离和末段相对运动；人工审图另列，自动检查不直接宣称成功；清空杂物后重新无物理推进渲染收敛。',
        '宿主工程验证，无LLM调用；正式CLI新隔离预检未重做。')
    add('44 玻璃透明渲染与不透明瓶盖遮挡修复',B+'prepare_visual_physics_assets.py|'+B+'audit_vial_render.py|'+B+'diagnose_glass_renderer.py|'+B+'diagnose_glass_tiled.py|'+B+'glass_render_quality.py',
        '定位并修复透明折射与不透明瓶盖之间的错误遮挡；不能把显示异常当成物体物理散开。','冻结物理比较原alpha/临时不透明/OmniGlass与不同折射设置；正式v3保持透明、IOR1.46/1.333。启动时worldEps=0、折射12次并读回验证，避免小玻璃器皿的近似重投影。',
        '普通相机和ORA三相机均观察到显示恢复；运行中回切旧设置未立即复现，不能把原因只归于单一参数。全新进程验证见REPORT.txt。理想渲染不等于真实玻璃测距准确。')
    add('45 实验存储迁移和启动拒绝回退',
        'work/storage_migrate_20261029.py|work/isaac_storage.py|work/storage_migration_report.py|work/test_isaac_storage.py|'+B+'bootstrap.py',
        '将持久实验数据与运行缓存集中在STORAGE的Test，避免系统盘再被写满。',
        '批量rsync加目录总量检查，不做逐文件内容哈希；旧STORAGE目录直接重命名。Test内200GiB Linux镜像保存冒号、权限和链接，主目录仅为FUSE挂载入口。UUID/挂载/空间检查失败即停止，IPC用tmpfs。',
        '540项迁移收据完成；原图和深度未删除，3项存储拒绝回退测试通过。已接入B601入口及CLI网关；旧启动器不自动视为适配，正式CLI隔离仍需新预检。')
    # Add an exact implementation-file catalogue, not runtime caches or assets.
    projects=sorted({Path(f['path']).parent for row in rows for f in row['files'] if '/work/' in f['path']})
    catalogue=[]
    for project in projects:
        for p in sorted(project.glob('*.py')):
            if any(v in p.parts for v in ('runtime','runs','batches','reports')):continue
            try:
                tree=ast.parse(p.read_text());doc=ast.get_docstring(tree)
                funcs=[dict(name=n.name,line=n.lineno) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
            except (SyntaxError,UnicodeError):continue
            catalogue.append(dict(path=str(p),module_docstring=doc,entry_points=funcs,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    payload=dict(title='B601-RS：从首次导入到ORA适配的完整工程清单',date='2026-10-29',
        scope='Host engineering inventory. Never mount into restricted CLI; contains historical experiment outcomes.',
        items=rows,file_catalogue=catalogue)
    (OUT/'INVENTORY.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    e=html.escape
    def link(p,label=None):return '<a href="'+e(p,quote=True)+'">'+e(label or str(Path(p).relative_to(ROOT)))+'</a>'
    cards=[]
    for row in rows:
        files=''.join('<li>'+link(f['path'])+'<small>入口：'+e(', '.join(v['name']+':'+str(v['line']) for v in f['symbols']) or '数据／说明文件')+'</small></li>' for f in row['files'])
        evidence=' · '.join(link(p) for p in row['evidence'])
        cards.append(f'<article id="item-{row["id"]}"><h2>{e(row["name"])}</h2><p><b>功能：</b>{e(row["function"])}</p><p><b>实现：</b>{e(row["implementation"])}</p><p><b>验证与边界：</b>{e(row["status"])}</p><ul>{files}</ul><p>{evidence}</p></article>')
    table=''.join('<tr><td>'+link(f['path'])+'</td><td>'+e(f['module_docstring'] or '模块未写docstring；以源码和上方项目说明为准。')+'</td><td>'+e(', '.join(v['name']+':'+str(v['line']) for v in f['entry_points']))+'</td></tr>' for f in catalogue)
    summary=(OUT/'VALIDATION.txt').read_text() if (OUT/'VALIDATION.txt').exists() else '验证正在进行；未完成的项目不计通过。'
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>B601-RS适配清单</title><style>
body{font:16px/1.7 system-ui,sans-serif;color:#172335;background:#f2f5f9;max-width:1050px;margin:35px auto;padding:0 22px}h1{font-size:30px}h2{font-size:21px}article,header,section{background:white;padding:24px;border:1px solid #dde3ec;border-radius:10px;margin:20px 0}a{color:#145cac;overflow-wrap:anywhere}small{display:block;color:#596778}pre{white-space:pre-wrap;font:inherit}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:10px;border:1px solid #ddd;vertical-align:top;overflow-wrap:anywhere}td:first-child{width:35%}</style>
<header><h1>B601-RS：资产导入、改进、适配与验证清单</h1><p>截至2026-10-29。按工程功能整理，保留失败与未测项。来源为本机代码、原厂文件及实际实验记录。</p><p><b>阅读边界：</b>接口能力对齐不等于机械性能相同，也不等于全工作区、全碰撞和实机已认证。本文件含历史结果，只供宿主工程审阅，禁止交给受限实验CLI。</p></header>'''
    document+='<section><h2>本轮验证结论</h2><pre>'+e(summary)+'</pre></section>'
    validation=OUT/'VALIDATION.json'
    if validation.exists():
        record=json.loads(validation.read_text())
        document+='<section><h2>本轮复测录像与证据</h2><p>仅动作，按仿真时间一倍速；有录像不代表资格通过。</p><ul>'
        for run in record.get('runs',[]):
            title=Path(run['run']).name
            media=run.get('media',{})
            if media.get('no_motion'):document+='<li>'+e(title)+'：无运动，不生成运动录像。</li>'
            for video in media.get('videos',[]):
                document+='<li>'+link(video['path'],title+' / '+Path(video['path']).name)+'</li>'
        document+='</ul><p>'+link(str(OUT/'REPORT.txt'),'详细修复报告')+' · '+link(str(OUT/'VALIDATION.json'),'结构化验证证据')+'</p></section>'
    document+=''.join(cards)
    document+='<section><h2>完整实现文件索引</h2><p>按目录直接文件列出，排除运行缓存、密钥和原始实验数据。入口名与行号由AST提取；完整SHA256在INVENTORY.json。</p><table><tr><th>文件</th><th>源码功能说明</th><th>函数/类入口与行号</th></tr>'+table+'</table></section></html>'
    (OUT/'B601_ADAPTATION_INVENTORY.html').write_text(document)
    print(json.dumps(dict(items=len(rows),implementation_files=len(catalogue),output=str(OUT)),ensure_ascii=False))

if __name__=='__main__':main()
