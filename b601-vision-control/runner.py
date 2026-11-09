"""Vision-only model loop. Launch via controller_launch.py, never alongside USD files.

No grasp trajectory or oracle poses are built in. Models receive requirements,
approved observations and their own results; generated programs run separately.
"""
import argparse
from execution_budget import wall_budget
import dataclasses
import json
from pathlib import Path
import os
import time
import uuid
from audit import AuditLog, canonical
from broker import Broker, QueueActuator, atomic_json
from evaluation import EvidenceTracker
from executor import SandboxExecutor
from media import VideoRecorder
from observations import SensorStore, model_views
from providers import NativeCLIAdapter, OpenAICompatibleProvider, ProviderConfig
from native_codex import NativeCodexClient, token_usage_summary

SYSTEM = '''你控制 B601-RS 在纯虚拟 Isaac Sim 中抓瓶，没有连接物理机器人。用户明确要求大胆尝试并完成放下指定瓶子。方法不限，可自行编写 Python 或调用 /usr 中的工具。
授权图像只有两路：fixed 是顶部全局 RGB-D（旧斜视相机已被替换），wrist 是腕部 RGB-D。requirements.visual_goal 指定顶部画面中的目标瓶子 A 和放置区域 B。
以实际执行推进任务：可以有界试探、接触尝试、视觉伺服和失败重试。外参不完整不是停止理由；可以从允许图像、深度及关节反馈逐步估计局部运动关系，无须等待完美的全局标定。不要反复做相同观察而不尝试新方法。
只能使用提供的传感器、机器人自身反馈、厂家运动学和独立标定。无环境真值查询接口。
每轮 CLI 初始输入有两路 RGB、深度预览、24x32 米制粗网格、相机内参及机器人反馈。完整 float32 深度使用无损压缩 NPZ（数组键 depth），可在 /observations 下读取，也可通过程序 sdk.observe() 的 base64 files 取得。CLI 使用 /opt/python/bin/python3.11 并设置 PYTHONPATH=/opt/packages:/robot/tools 可加载 numpy 和冻结的 robot_tools。原生 CLI 自身不能直接调用执行器 SDK。
深度是 distance_to_image_plane 的轴向 Z，单位米。利用内参反投影得到相机光学坐标后，欧氏距离为 sqrt(x²+y²+z²)。相机到瓶子的距离不是夹爪到瓶子的距离。厘米读数不等于±1厘米准确度；透明物、边缘或混合深度不得硬判精确。
robot_kinematics 提供关节链与轴间偏移；/robot/design/robot.urdf 和 /robot/design/meshes 提供厂家机器人自身几何，来源和哈希见 /robot/geometry-index.json。可自行计算尺寸和包络，不能把设计尺寸当作已标定实际净距。
生成程序默认使用 /opt/python/bin/python3.11，提供 numpy、scipy、cv2、PIL 与标准库，可直接用于图像处理、优化、IK 和视觉伺服；不提供 USD/Isaac 模块或场景数据。
每次 CLI/program 的 /tmp 不保留；/work 与 /memory 在本次运行内跨轮共享、可写。/task、/robot、/calibration、/observations、/history 为只读。初次读取 /task/manifest.json、/robot/geometry-index.json、/history/index.json。所有历史和教训只能来自当前 run_id；包括相同 seed 的旧运行也不可读取。/history/index.json 是数组形式的简短目录，只含轮次/阶段/状态和report_path；完整逐轮报告按路径读取，不要递归打印全历史。程序stdout/stderr最多各16MiB，反馈预览裁为16k字符，完整日志在output_logs指定的/history文件并留在外部审计；大数组存/work文件，只打印摘要。全历史在 /history，不限于上下文最近4轮。不得访问其他运行、场景建模、隐藏真值或随机种子。通用知识和厂家设计允许；自己估计的关系需标记来源与不确定度。
冻结通用工具 from robot_tools import forward_kinematics, inverse_kinematics, read_history_index, summarize_json 可在CLI和生成程序内使用。FK/IK只用厂家机器人设计和当前自身关节反馈；IK结果给出误差及是否满足边界，不含环境碰撞检测或成功轨迹；不是自动执行命令。先检查status，再决定是否调用SDK。
SDK 精确调用：progress(message, details={...})、depth_roi(camera, bbox, observation_id=None)、move_joints(positions, duration_s=1.0)、gripper(opening_m, duration_s=1.0)、observe()、stop(reason)。progress 的 details 必须用关键字传递。
已接入 ORA 式几何 SDK：geometry_query(camera, points=[[u,v]], observation_id=oid)、geometry_query(camera, region=[x0,y0,x1,y1], observation_id=oid)、geometry_query(camera, base_points_m=[[x,y,z]], observation_id=oid)。points/region/base_points_m 三选一；region 也可用像素多边形。mark_point(camera,[u,v],name,observation_id=oid) 记录命名测量，名称仅是该帧标签，不会自动跟踪。
placement_query(camera,support_region,candidate_regions,footprint_radius_m,clearance_m=0.005,observation_id=oid) 拟合观测台面并检查瓶底足迹，support_region 应选干净的同一台面；半径由图像或独立测量估计。observed_clear 只是该帧深度证据，不能替代放下后视觉确认，也不保证透明物体或遮挡区域为空。
所有几何输入都是源分辨率像素，返回米制相机光学坐标(x右/y下/z前)。只有独立标定匹配时才返回机器人 base_link 坐标；base_xyz_m=null 时不能把 camera_xyz_m 当作基座坐标。区域质心是可见表面，不是瓶中心或夹爪 TCP。先检查 valid、status、深度离散度与 calibration，移动后重新测量。
读取压缩深度：with np.load(path, allow_pickle=False) as z: depth=z["depth"]。SDK返回的files是同一NPZ原始字节的base64；先base64.b64decode，再用io.BytesIO和np.load读取depth键。旧历史.npy仍用np.load直接得到数组。依据packet内路径读取，不硬编码.npy文件名。
深度预览不是原始深度。不要从透明物体的单点深度推断确定结论，未知时补拍/换视角。
不要把自己写的 success、夹爪闭合或电机扭矩变化独自当成抓起确认。
每回合回复一个严格合法的 JSON 对象，选择任一种。外层 JSON 的 code 值必须是完整字符串，不能写字符串拼接、.replace(...) 或任何表达式；所有 Python 操作都放进 code 字符串内部。不要用 Markdown 包裹。
1) {"kind":"program","phase":"observe|approach|align|close|probe_lift|shake|transfer|lower|release|retreat|home", "code":"...", "timeout_s":30}
   可选 command 字符串数组可运行其他已有工具；code 默认 Python，/workspace/program.py。
   SDK：observe()、depth_roi(camera,[x0,y0,x1,y1],observation_id)、move_joints([6个臂关节值],duration_s)、
   gripper(opening_m,duration_s)、stop(reason)、progress(message,details={})。gripper 数值是两棱柱关节位移之和，不是标定后的指尖净距。
   程序通过 from sdk import ... 调用；观察返回 packet 和 base64 编码 files。/tmp、/work、/memory 可写，证据与任务文件只读。底部56像素为时间栏，不参与几何。
   所有动作完成后持位。每个程序只申报一个阶段；probe_lift/release/retreat 分开以建立实际执行后的证据时间线。
   timeout_s 是非等待计算预算，可选 0 到 120 秒（不含 0）。受信的 observe/运动/wait_command RPC 等待另计，单程序累计最多600秒；绝对墙钟上限为timeout_s+600秒。普通sleep/循环查询仍计入计算预算；反馈记录duration_s、io_wait_s、compute_elapsed_s。运动可用wait=False立即返回request_id，再用wait_command(request_id,timeout_s=120)等待、command_status查询或cancel_command取消，避免高频查询耗尽2048次请求预算。程序结束会取消未完成命令；超时后先查终态并重新观测，禁止盲目重发。
2) {"kind":"assessment","step_id":"清单中的 id","verdict":"pass|fail|uncertain", "reason":"...",
   "evidence":{"state":"confirmed|uncertain","visual":[{"observation_id":"...","camera":"fixed|wrist","frame_id":"...","findings":["..."]}],"telemetry":[]}}
   抓起通过需要 probe_lift 完成后至少两个不同时刻帧，findings 含 off_surface,follows_gripper,stable_grasp。
   放稳通过需要 release 后退开 retreat，再至少两个不同时刻的 fixed 顶部帧；每帧 findings 都含 released,on_surface,inside_destination_B,selected_target_identity_preserved,stable_after_retreat。腕部帧可补充，不能替代这两帧顶部证据。
   必须确认指定瓶子已脱离夹爪并在指定空区 B 内稳定留在台面，不能用夹爪打开或程序完成替代放下确认。
   telemetry 项格式 {observation_id,signal,finding}，只可引用实际提供信号。
3) {"kind":"observe"} 请求新图像，或 {"kind":"finish"} 请求完成检查。
4) {"kind":"stop","reason":"具体不可恢复问题及已尝试的方法"} 仅在传感器/控制不可用或实际尝试多种不同方法仍无法推进时使用。不能只因标定未知、一次程序错误或尚未抓取就结束；先实际试探、修正并重试。
不能把判断说成仿真真值。无足够证据则 uncertain。geometry_tools.calibrated_cameras 表示已加载独立标定的相机；每次查询还检查内参是否匹配。没有标定时可从允许图像/运动学估计局部运动关系，不能索取 USD 相机位姿，也不能给几何查询塞入自称标定的任意变换矩阵。
执行任务要求自行设计运动；这里没有给定抓取、摇晃或搬运轨迹样板。'''


REPORT_INSTRUCTIONS = """
每轮回复的外层 JSON 必须增加 round_report 对象，任何 kind 都必须有；报告不完整则不会执行动作。
round_report 精确字段：
{"observations":[{"observation_id":"实际提供的帧ID","source":"fixed|wrist|robot","finding":"观察到的事实，不把假设当事实"}],
 "judgment_summary":"简洁的判断和行动依据；这是可公开的决策摘要，不要求隐藏思维链",
 "uncertainties":["尚不确定的事项；没有则空数组"],
 "information_needed":["下一步需要的授权传感器/机器人信息；没有则空数组"],
 "next_action":"本轮计划的动作及目的",
 "verification_criteria":["具体可观察、可判断成功或失败的标准"],
 "previous_result":"根据上一轮真实反馈及新观测判断上一步结果；首轮用 null"}
observations 至少一项；verification_criteria 至少一项。禁止虚构帧ID或信息。
执行成功不等于任务成功；明确写出未知、失败与下一验证。一个 program 涉及多个关键动作时，使用 progress(message,details={...}) 在每个动作前后报告观察、判断摘要、缺失信息、下一动作、验证标准、结果。不要把耗时长的模型思考当成真实机械运动耗时。
这是纯虚拟仿真，用户授权主动探索、接触尝试、失败重试；根据反馈大胆推进，遵守数据权限。
机器人自身信息（厂家连杆/关节运动学、关节限位、位置、速度、测得力矩/力、夹爪状态、执行反馈）均可用于决策；可自行计算FK/IK及从传感器估计关系。不得读取场景USD、环境资产几何、仿真物体真值或准确的资产之间关系。
"""
SYSTEM += REPORT_INSTRUCTIONS + '''
新版执行语义：move_joints可给6个臂关节值并保留夹持状态，优先使用此方式；8值兼容旧接口但包含手指位置命令。gripper(opening_m,duration_s,mode="close",effort_limit_n=8)为限驱动力闭合；mode可选position/open/release/maintain。effort_limit_n限制关节驱动力，不是已标定指尖力。contact_suspected和holding_estimated都不证明抓起。
执行器契约v4：六轴运动不会自动张开。闭合部分执行/取消且未确认双侧接触时，冻结实测手指位置供后续臂运动保持；这不是持续施加夹紧力，也不证明抓持。显式open/release或8轴命令仍能改变手指位置。
程序status=completed只说明程序正常退出，必须查看action_results内每个动作的status/error/executed/arm_status/gripper_status/joint_error。partial意味着已经可能运动，不能当作未执行或成功到位。状态未知先查command_status再决定。
到位检查使用厂家FK的gripper_end原点位置误差<=3mm、姿态误差<=0.015rad、各关节误差<=0.012rad，并且各臂关节速度<=0.01rad/s连续0.1秒；无运动学模型时保留0.004rad严格检查。末段仅在小误差/低速度时使用有界关节跟踪补偿，偏置上限0.012rad、变化率上限0.02rad/s，不延长1秒收敛窗口，也不修改物理参数。gripper_end不是独立标定的瓶子抓取中心。手指位置阈值0.002m；到期后最多1秒仿真时间收敛。tracking_diagnostics保留实际误差；drive_joint_targets公开当前机器人八轴驱动目标（包含末段补偿），joint_error仍相对原始请求计算；满足到位不等于无碰撞、夹紧或抓起。gripper_diagnostics分别列出左右位置、速度和测得关节力，单侧/双侧力候选只是提示；缺失明确null。接触候选为两手指测量关节力绝对值均>=1N且速度均<0.003m/s，持续4个物理步；阈值尚未证明为指腹力或稳定抓取标准。力限幅是最大驱动力，不是目标接触力。接触不足可重新对准或显式限力闭合，但不能以达到目标开度宣称夹紧。
首次读取/calibration/index.json和其中device_information.json、device_information.txt；这是跨运行冻结的设备安装/标定资料目录，manufacturer_design是设计值，independent_characterization是独立台架统计，unavailable不能当作已测值。robot_link_design包含厂家连杆局部尺寸、质量和惯量，不是环境碰撞模型；结合自身关节计算外形时必须保留安装/工具偏差的不确定度。每一轮新运动后的相机与关节反馈仍以本轮传感器为准，缺失的外参/TCP/净距需要自己从允许传感器估计或保留未知。首次读取/calibration/index.json；若列有gripper_sensor_profile.json，读取独立台架传感器标定及适用范围。其不可替代本轮视觉抓起验证，也不提供环境坐标、相机外参或成功动作模板。
接触策略建议：先用当前双路RGB-D确认目标进入有效指腹区域，再做短步接近与限驱动力闭合；单侧力候选、明显左右不对称或空闭合时，重新观察、退开再对准，或说明有证据支持的小步修正。不能只提高力限幅来补偿几何错位。近距离执行后刷新图像；步骤和具体动作由你选择，没有预置成功轨迹。
运动返回status、terminal、executed、具体error及实际关节，partial表示部分执行；completed只代表相应执行器完成。错误时使用结果字段与新图像，不将报错理解为完全没动。已提交命令可指定request_id实现幂等重试，不可用同ID提交不同内容。
命令status/cancel只接受当前运行已发出的ID；每个程序结束会取消未完成运动，下一轮仍可查询终态。视觉保持A身份，先小幅试抬并检查稳定，再自主规划摇晃/转移。低层通用工具可自主选用，不包含成功轨迹。
''' 


def validate_round_report(report, known_observations, first_turn=False):
    fields={'observations','judgment_summary','uncertainties','information_needed',
            'next_action','verification_criteria','previous_result'}
    if not isinstance(report,dict) or set(report)!=fields:
        raise ValueError('round_report_fields')
    for key in ('judgment_summary','next_action'):
        if not isinstance(report[key],str) or not report[key].strip():
            raise ValueError('round_report_text')
    for key in ('uncertainties','information_needed','verification_criteria'):
        if not isinstance(report[key],list) or any(not isinstance(x,str) or not x.strip() for x in report[key]):
            raise ValueError('round_report_list')
    if not report['verification_criteria']:
        raise ValueError('round_report_verification')
    prior=report['previous_result']
    if not (first_turn and prior is None) and (not isinstance(prior,str) or not prior.strip()):
        raise ValueError('round_report_previous_result')
    if not isinstance(report['observations'],list) or not report['observations']:
        raise ValueError('round_report_observations')
    for item in report['observations']:
        if not isinstance(item,dict) or set(item)!={'observation_id','source','finding'}:
            raise ValueError('round_report_observation_fields')
        if item['observation_id'] not in known_observations or item['source'] not in ('fixed','wrist','robot'):
            raise ValueError('round_report_unknown_evidence')
        if not isinstance(item['finding'],str) or not item['finding'].strip():
            raise ValueError('round_report_finding')
    return report


class Episode:
    def __init__(self, sensor_dir, output, task, robot, *, provider_config=None,
                 bridge=None, codec='hevc', transport=None, calibration=None):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.audit=AuditLog(self.output/'audit');self.id='episode-'+uuid.uuid4().hex
        self.task=task;self.robot=robot
        self.gripper_characterization=None
        profile_path=Path('/run-data/calibration/gripper_sensor_profile.json')
        if profile_path.is_file():
            from gripper_profile import validate_profile
            self.gripper_characterization=validate_profile(json.loads(profile_path.read_text()),robot['source_sha256'])
            self.audit.record('independent_gripper_characterization',canonical(self.gripper_characterization),{'episode_id':self.id})
        self.sensors=SensorStore(sensor_dir,self.audit,switches=task['cameras'])
        visual_goal=task.get('visual_goal',{})
        self.tracker=EvidenceTracker(self.audit,self.id,
            placement_findings=visual_goal.get('placement_evidence'),
            placement_camera=visual_goal.get('camera'))
        self.broker=Broker(self.sensors,self.audit,robot,
                           actuator=QueueActuator(bridge) if bridge else None,episode_id=self.id,
                           calibration=calibration)
        if os.environ.get('B601_EXECUTOR_SOCKET'):
            from sibling_executor import RemoteExecutor
            self.executor=RemoteExecutor(os.environ['B601_EXECUTOR_SOCKET'])
        else:
            self.executor=SandboxExecutor(rpc_timeout_s=600)
        self.provider=None
        if provider_config:
            if provider_config.get('provider')=='codex' and os.environ.get('B601_CODEX_SOCKET'):
                self.provider=NativeCodexClient(model=provider_config['model'],
                    reasoning_effort=provider_config.get('reasoning_effort'))
            elif provider_config.get('provider') in ('codex','claude'):
                self.provider=NativeCLIAdapter(provider_config['provider'],provider_config['model'])
            else:
                self.provider=OpenAICompatibleProvider(ProviderConfig.from_dict(provider_config),self.audit,transport)
        self.codec=codec;self.recorders={};self.recorded=set();self.history=[]
        self.phase='observe';self.action_completed=None
        self.pending_actions={};self.registered_actions=set()
        self.broker.publish_observation=self.capture
        self.home_joint_positions=None
        self.usage_requests=[]
        self.audit.record('episode_config',canonical({'task':task,'robot':robot,'provider':provider_config}),{'episode_id':self.id})
        if calibration is not None:
            self.audit.record('independent_calibration',canonical(calibration),{'episode_id':self.id})

    def capture(self, value=None):
        value=self.sensors.read() if value is None else value
        packet=value['packet'];oid=packet['observation_id']
        if self.home_joint_positions is None:
            self.home_joint_positions=list(packet['robot']['joint_positions'])
            self.audit.record('initial_robot_feedback',canonical(self.home_joint_positions),{'episode_id':self.id})
        if oid not in self.tracker.observations:
            frames=[{'camera':c,'frame_id':oid+'-'+c,'timestamp_ns':v['timestamp_ns']}
                    for c,v in packet['cameras'].items() if v['rgb'] or v['depth']]
            signals=[k for k,v in packet['robot'].items() if v is not None and k not in ('timestamp_ns','effort_units')]
            self.tracker.register_observation(oid,frames=frames,telemetry_signals=signals)
        # The simulator owns the two project-clock sparse videos. Keep exact
        # LLM evidence in the audit, without a second CFR/NPY video archive.
        self.recorded.add(oid)
        root=Path('/run-data')
        if root.is_dir():
            for name,data in value['files'].items():
                dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists(): dest.write_bytes(data)
            atomic_json(root/'observations'/oid/'packet.json', packet)
            atomic_json(root/'observations/latest.json', packet)
        return value

    def handle(self, op,args):
        result=self.broker.call(op,args)
        if op in ('move_joints','gripper','command_status','wait_command','cancel_command') and hasattr(self,'program_action_results'):
            self.program_action_results.append({'operation':op,**result})
        if op=='observe':
            self.capture(self.sensors.cache[result['packet']['observation_id']])
        rid=result.get('request_id')
        if op in ('move_joints','gripper') and rid:
            self.pending_actions.setdefault(rid,(op,self.phase))
        if (op in ('move_joints','gripper','command_status','wait_command') and result.get('status')=='completed'
                and rid in self.pending_actions and rid not in self.registered_actions):
            original_op,phase=self.pending_actions[rid]
            if phase in ('probe_lift','release','retreat'):
                expected='gripper' if phase=='release' else 'move_joints'
                if original_op==expected:
                    # Receipt time is conservative: evidence collected before
                    # the completion ACK cannot establish post-action success.
                    self.tracker.mark_action(rid,phase,completed_timestamp_ns=time.monotonic_ns())
                    self.registered_actions.add(rid);self.action_completed=rid
        return result

    def _save_report(self):
        report=self.tracker.report()
        atomic_json(self.output/'checklist_report.json',report)
        atomic_json(self.output/'audit_head.json',self.audit.verify())
        atomic_json(self.output/'episode_trace.json',self.history)
        atomic_json(self.output/'token_usage.json',token_usage_summary(self.usage_requests))
        return report

    def inspect(self):
        value=self.capture()
        atomic_json(self.output/'approved_observation.json',value['packet'])
        return {'status':'sensor_interface_verified','observation_id':value['packet']['observation_id'],
                'cameras':list(value['arrays']),'model_called':False,'motion_requested':False,
                'geometry_tools':self.broker.geometry.summary()}

    def run(self, rounds=20):
        if not isinstance(self.provider,(OpenAICompatibleProvider,NativeCodexClient)):
            if self.provider: self.provider.run()  # fail closed, no unaudited native CLI
            raise RuntimeError('Configure an audited vision-capable provider first')
        # Outer launcher isolation is checked by namespace/file evidence, not a model claim.
        isolated=Path('/config/provider.json').is_file() and not Path('/home').exists()
        if not isolated: raise RuntimeError('Use controller_launch.py to isolate the controller')
        self.tracker.record_gate('no_environment_ground_truth','pass','Selected mounts and nested sandbox; strict sensor schema')
        self.tracker.record_gate('execution_limits_enforced','pass','Joint range, requested smoothstep velocity and revocable leases; not a collision guarantee')
        for turn in range(rounds):
            if (self.output/'stop_after_call.json').exists():
                atomic_json(self.output/'run_status.json', {'state':'time_budget', 'turn':turn, 'task_complete':False})
                return self._save_report()
            atomic_json(self.output/'run_status.json',{'state':'observing','turn':turn+1,'max_rounds':rounds})
            value=self.capture();self.broker.last_observation=value['packet']['observation_id']
            # Supply two recent temporal observations so confirmations can use a sequence.
            recent=list(self.sensors.cache.values())[-2:];images=[];views=[];files={}
            for obs in recent:
                self.capture(obs)
                current_images,grids=model_views(obs);images.extend(current_images);files.update(obs['files'])
                oid=obs['packet']['observation_id']
                views.append({'packet':obs['packet'],'depth_grid':grids,
                              'evidence_frames':self.tracker.observations.get(oid,{}).get('frames',[])})
            context={'requirements':self.task,'robot_kinematics':self.robot,'observations':views,
                     'independent_gripper_characterization':self.gripper_characterization,
                     'home_joint_positions_from_initial_feedback':self.home_joint_positions,
                     'checklist':self.tracker.report(),'previous_rounds':[{'phase':h['decision'].get('phase'),'kind':h['decision'].get('kind'),'round_report':h['decision'].get('round_report'),'feedback':{k:v for k,v in h['feedback'].items() if k not in ('stdout','stderr')}} for h in self.history[-4:]],
                     'geometry_tools':self.broker.geometry.summary()}
            atomic_json(self.output/'run_status.json',{'state':'waiting_for_model','turn':turn+1,'max_rounds':rounds})
            try:
                result=self.provider.generate(SYSTEM,'根据所附观测、采集时间戳及执行结果决定下一步；这些可能是保留的最近观测，不能假定是当前实时画面。需要更新时生成程序调用 observe()。',images=images,
                                               context=context,episode_id=self.id)
            except BaseException as exc:
                atomic_json(self.output/'run_status.json', {'state':'model_call_failed', 'turn':turn+1,
                            'error_type':type(exc).__name__, 'task_complete':False})
                raise
            self.usage_requests.extend(dict(r,audit_session=result.message.get('audit_session'),turn=turn+1)
                                       for r in result.message.get('usage',{}).get('requests',[]))
            self.audit.record('model_result',canonical(result.as_dict()),{'episode_id':self.id,'turn':turn})
            decision=result.output
            self.audit.record('decision',canonical(decision),{'episode_id':self.id,'turn':turn})
            report=decision.get('round_report')
            report_valid=False
            budget_stop=(self.output/'stop_after_call.json').exists()
            report_record={'turn':turn+1,'recorded_at_ns':time.time_ns(),
                           'input_observation_ids':[x['packet']['observation_id'] for x in views],
                           'round_report':report,'decision':decision,
                           'call_timing':result.message.get('call_timing'),
                           'usage':result.message.get('usage')}
            report_dir=self.output/'round_reports';report_dir.mkdir(exist_ok=True)
            # Durable before any actuator or generated program executes.
            atomic_json(report_dir/f'round-{turn+1:03d}.json',dict(report_record,status='before_execution'))
            self.audit.record('round_report_before_action',canonical(report_record),{'episode_id':self.id,'turn':turn})
            try:
                validate_round_report(report,self.tracker.observations,first_turn=turn==0)
                report_valid=True
                if budget_stop:
                    feedback={'status':'not_executed_time_budget','task_complete':False}
                else:
                    feedback=self.decide({k:v for k,v in decision.items() if k!='round_report'},files)
            except (ValueError,RuntimeError) as exc:
                self.broker.stop('decision rejected')
                feedback={'status':'decision_rejected','error':type(exc).__name__,
                          'instruction':('本轮未执行。每轮必须提供完整 round_report，包含 observations（真实帧ID、source、finding）、judgment_summary、uncertainties、information_needed、next_action、verification_criteria、previous_result。另检查阶段、证据及关节限制。'
                                         if not report_valid else '检查阶段、证据、关节限制和当前数据；需要更多观察时请求 observe。')}
                self.audit.record('decision_rejected',canonical(feedback),{'episode_id':self.id,'turn':turn})
            report_record.update(status='recorded',report_valid=report_valid,execution_feedback=feedback)
            atomic_json(report_dir/f'round-{turn+1:03d}.json',report_record)
            text=['第 '+str(turn+1)+' 轮：可审计决策报告（不是隐藏思维链）',
                  '报告格式验证：'+str(report_valid),
                  json.dumps(report,ensure_ascii=False,indent=2),
                  '执行反馈：',json.dumps(feedback,ensure_ascii=False,indent=2)]
            (report_dir/f'round-{turn+1:03d}.txt').write_text('\n'.join(text)+'\n')
            self.audit.record('round_report_after_action',canonical(report_record),{'episode_id':self.id,'turn':turn})
            if budget_stop:
                atomic_json(self.output/'run_status.json', {'state':'time_budget','turn':turn+1,
                            'completed_call_recorded':True,'task_complete':False})
                return self._save_report()
            self.history.append({'decision':decision,'feedback':feedback})
            if Path('/run-data/history').is_dir():
                atomic_json(Path('/run-data/history')/f'round-{turn+1:03d}.json', report_record)
                atomic_json(Path('/run-data/history/index.json'), [
                    {'turn':i+1,'phase':h['decision'].get('phase'),'kind':h['decision'].get('kind'),
                     'status':h['feedback'].get('status'),'report_path':f'/history/round-{i+1:03d}.json'}
                    for i,h in enumerate(self.history)])
            self._save_report()
            print(json.dumps({'turn':turn+1,'decision_kind':decision.get('kind'),
                              'phase':decision.get('phase'),'feedback':feedback,
                              'tokens':token_usage_summary(self.usage_requests)['known_totals']},ensure_ascii=False),flush=True)
            if feedback.get('task_complete') or (feedback.get('status')!='decision_rejected' and decision.get('kind') in ('finish','stop')):
                atomic_json(self.output/'run_status.json',{'state':'finished' if feedback.get('task_complete') else 'stopped_incomplete',
                    'turn':turn+1,'reason':decision.get('reason'),'task_complete':feedback.get('task_complete',False)})
                return self.tracker.report()
        atomic_json(self.output/'run_status.json',{'state':'round_limit','turn':rounds,'task_complete':False})
        return self._save_report()

    def decide(self, decision, files):
        kind=decision.get('kind')
        if kind=='program':
            allowed={'kind','phase','code','timeout_s','language','command'}
            if set(decision)-allowed: raise ValueError('Unexpected program fields')
            phase=decision.get('phase')
            if phase not in ('observe','approach','align','close','probe_lift','shake','transfer','lower','release','retreat','home'):
                raise ValueError('Declare the intended phase before execution')
            self.tracker.require_grasp(phase)
            if phase in ('lower','release') and self.tracker.steps['select_free_region']['status']!='pass':
                raise ValueError('Confirm observed free region before lowering/releasing')
            if phase=='home' and self.tracker.steps['confirm_placement']['status']!='pass':
                raise ValueError('Confirm stable placement before home')
            timeout=decision.get('timeout_s',30)
            if type(timeout) not in (float,int) or not 0<timeout<=120: raise ValueError('Invalid execution timeout')
            if not isinstance(decision.get('code'),str) or len(decision['code'])>1_000_000: raise ValueError('Invalid program')
            self.phase=phase;self.broker.begin(wall_budget(timeout)+1)
            self.program_action_results=[]
            actuator=self.broker.actuator
            previous_requests=set(getattr(actuator,'requests',{}))
            try:
                execution=self.executor.run(decision['code'],self.handle,
                    approved_files={**files,'task.json':canonical(self.task),'robot.json':canonical(self.robot)},
                    timeout_s=timeout,command=decision.get('command'))
                self.audit.record('program_execution',canonical(dataclasses.asdict(execution)),{'episode_id':self.id})
            finally:
                finalization=self.broker.stop('program ended')
                # Async commands must expose their final cancellation/completion,
                # not leave the CLI with only the earlier accepted acknowledgement.
                for rid in sorted(set(getattr(actuator,'requests',{}))-previous_requests):
                    self.handle('command_status',{'request_id':rid})
            log_id='program-'+uuid.uuid4().hex
            logs={}
            for name in ('stdout','stderr'):
                data=getattr(execution,name)
                dest=self.output/'program-logs'/f'{log_id}-{name}.txt';dest.parent.mkdir(exist_ok=True)
                dest.write_text(data)
                public=Path('/run-data/history')
                if public.is_dir():
                    (public/dest.name).write_text(data);logs[name]='/history/'+dest.name
            preview=lambda s:s if len(s)<=16000 else s[:8000]+'\n[preview truncated; full output in output_logs]\n'+s[-8000:]
            return {'status':execution.status,'returncode':execution.returncode,'stdout':preview(execution.stdout),
                    'stderr':preview(execution.stderr),'duration_s':execution.duration_s,
                    'io_wait_s':execution.io_wait_s,'compute_elapsed_s':execution.compute_elapsed_s,
                    'output_logs':logs,'stdout_characters':len(execution.stdout),'stderr_characters':len(execution.stderr),
                    'program_finalization':finalization,
                    'action_results':self.program_action_results,
                    'status_scope':'program_process_only; inspect action_results for motion outcomes'}
        if kind=='assessment':
            if set(decision)-{'kind','step_id','verdict','evidence','reason'}: raise ValueError('Unknown assessment fields')
            self.tracker.record_step(decision['step_id'],decision['verdict'],decision.get('evidence'),decision.get('reason',''))
            return {'status':'assessment_recorded','basis':'sensor_evidence_linked_LLM_judgment'}
        if kind=='observe':
            result=self.handle('observe',{});return {'status':'observation_refreshed','observation_id':result['packet']['observation_id']}
        if kind=='stop':
            if set(decision)-{'kind','reason'} or not isinstance(decision.get('reason'),str):
                raise ValueError('Stop requires a reason')
            self.broker.stop('model requested stop')
            return {'status':'stopped_incomplete','task_complete':False,'reason':decision['reason']}
        if kind=='finish':
            self.audit.verify()
            self.tracker.record_gate('complete_model_egress_audit','pass','All API requests/responses and local tool I/O recorded before exposure')
            self.tracker.record_gate('no_unconfirmed_grasp_progression','pass','Declared shake/transfer phases require prior frame evidence; semantic program intent is not formally verified')
            self.tracker.record_gate('no_false_placement_success','pass','Completion requires recorded post-release/retreat evidence; assessed by LLM, not oracle')
            return self.tracker.report()
        raise ValueError('Unknown model decision kind')

    def close(self):
        self.broker.stop('episode closed')
        errors=[]
        for name,recorder in self.recorders.items():
            try:
                manifest=recorder.close()
                self.audit.record('video_manifest',canonical(manifest),{'camera':name,'episode_id':self.id})
            except Exception as exc: errors.append(type(exc).__name__)
        self._save_report()
        if errors: raise RuntimeError('Video finalization failed: '+','.join(errors))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sensor-dir',required=True);p.add_argument('--output',required=True)
    p.add_argument('--config');p.add_argument('--bridge')
    p.add_argument('--task',default='/config/task.json');p.add_argument('--robot',default='/config/robot.json')
    p.add_argument('--checklist',default='/config/checklist.json')
    p.add_argument('--calibration',help='Explicit independent calibration JSON; never scene extrinsics')
    p.add_argument('--mode',choices=('inspect','run'),default='inspect')
    p.add_argument('--rounds',type=int,default=20);p.add_argument('--codec',choices=('hevc',),default='hevc')
    args=p.parse_args()
    load=lambda name:json.loads(Path(name).read_text())
    # inspect deliberately ignores unconfigured account/model fields.
    episode=Episode(args.sensor_dir,args.output,load(args.task),load(args.robot),
                    provider_config=load(args.config) if args.mode=='run' and args.config else None,
                    bridge=args.bridge,codec=args.codec,
                    calibration=load(args.calibration) if args.calibration else None)
    try:
        result=episode.inspect() if args.mode=='inspect' else episode.run(args.rounds)
        print(json.dumps(result,ensure_ascii=False))
    finally: episode.close()


if __name__=='__main__': main()
