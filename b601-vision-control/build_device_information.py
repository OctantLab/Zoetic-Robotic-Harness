"""Build a device-only frozen inventory, never from production scene geometry."""
import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
S=Path(__file__).resolve().parent
R=S.parents[0]/'b601-rs-20261022/isaac-upstream/urdf/00-arm-rs_asm-v3'
robot=json.loads((S/'robot.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
def item(id,label,status,source,method,invalidates,value=None,limits='Uncertainty not measured; do not assume exactness.'):
 rows.append(dict(id=id,label=label,status=status,source=source,value=value,uncertainty_and_limits=limits,measurement_method=method,revalidate_when=invalidates))
item('robot_chain','机器人连杆、坐标系、轴向、零位定义与关节限位','manufacturer_design','/robot/kinematics.json + /robot/design/robot.urdf','实机用角度基准与已知姿态验证零点、方向和单位。','机器人型号/编码器归零/减速器/装配改变', '/robot/kinematics.json','Design zero and limits are not measured encoder offsets or certified hardware operating ratings.')
item('link_geometry','每根连杆/夹爪的设计尺寸、质量、质心、惯量','manufacturer_design','Manufacturer URDF and robot mesh only','按图纸、卡尺/扫描、称重及专用重心/惯量测试核验。','连杆/工具/指垫/附属件改变','robot_link_design','Bounds are local visual-mesh AABBs. Not swept volume, collision clearance, or actual measured dimensions. URDF inertial values are design declarations, not measured payload capacity.')
item('encoder_offset','各关节实测零偏、符号、比例、重复性','unavailable','No independent measurement record','用角度仪/外部测量参考，在多姿态重复测量；留出独立验证姿态。','编码器/传动/归零改变')
item('kinematic_accuracy','实际连杆参数修正及绝对定位精度','unavailable','No external metrology record','用测量臂/视觉标靶/激光跟踪仪多姿态拟合，报告留出误差和重复性。','机械装配/负载/温度适用范围改变')
item('backlash_compliance','回差、柔顺性、负载挠曲','unavailable','No independent measurement record','双方向到位、不同载荷/姿态静态与动态重复测量。','传动/负载/维护改变')
item('tcp','工具TCP位置、姿态及抓取中心偏移','unavailable','gripper_end is a manufacturer reference, not a measured grasp center','固定尖点多姿态TCP标定，再用独立点验证；平行夹爪测指腹中心及闭合方向。','工具/指垫/夹爪安装改变')
item('payload','工具实测质量、重心与负载惯量','unavailable','URDF tool design values available separately','称重、平衡/力矩法、厂家负载辨识；瓶子载荷需本轮估计。','工具或载荷改变')
item('gap_mapping','关节位移到实际指腹净距的映射','unavailable','Joint displacement sum is not calibrated gap','多档量块/卡尺测左右内表面间距；双方向、多力级，拟合偏置/比例/回差并留出验证。','指垫/传动/工具安装改变')
item('finger_pad','实测指腹位置、有效接触区及厚度','unavailable','Manufacturer finger meshes available, actual pad surface not measured','卡尺/标靶量测接触面相对工具系，测压缩前后厚度。','指垫磨损/更换/力级改变')
item('gripper_stats','空闭合、单侧/双侧接触、试抬与滑脱信号统计','independent_characterization','/calibration/gripper_sensor_profile.json','读取冻结台架统计、覆盖情况和适用条件，不读取台架几何/轨迹。','控制器/机器人资产/物理设置改变','/calibration/gripper_sensor_profile.json','Independent simulated device bench; not a real hardware calibration. Light-touch coverage is unverified; no universal 1N grasp threshold.')
item('force_mapping','关节测量力到指腹法向力映射','unavailable','certified_contact_threshold_n and fingertip_force_calibration are null','独立测力计在多净距/多力级标定零点、比例、迟滞与交叉耦合。','指垫/驱动器/温度/力级改变')
item('force_bias','力/力矩零偏、噪声、漂移与带宽','unavailable','Only bounded bench distributions, not a full bias model','无负载多姿态采样，分离重力、摩擦与偏置，报告频谱及漂移。','温度/工具负载/传感器归零改变')
item('pad_friction','指垫摩擦与滑移检测能力','unavailable','No universal object-specific friction calibration','专用已知试件逐级加载，验证滑移信号与检测延迟；生产瓶子仍需本轮视觉验证。','接触材质/湿度/指垫/表面状态改变')
item('hardware_contact','触觉、指腹压力、腕部六维力传感器','unavailable','Not exported by the approved device interface','安装实物传感器并独立标定后才可提供；当前不得以仿真接触身份代替。','新增传感器/安装改变')
item('camera_intrinsics','两路相机内参K、像素坐标和光学轴约定','sensor_metadata','Current approved fixed/wrist camera packets','真实相机使用标定板测内参；本次仅使用每帧公开设备元数据。','分辨率/裁剪/缩放/焦距/对焦改变','Current packet camera intrinsics','Camera optical frame: x right, y down, z forward. Intrinsics are simulator sensor metadata, not independently calibrated real-device accuracy.')
item('lens_distortion','镜头畸变参数及校正误差','unavailable','No independent lens distortion fit','标定板覆盖画面与多距离，记录畸变模型及重投影误差。','镜头/对焦/分辨率改变')
item('fixed_extrinsics','顶部相机相对于机器人基座的位置和方向','unavailable','No valid independently measured transform with current mount binding','eye-to-hand：标靶观测+机器人反馈多姿态拟合；保留独立验证姿态与误差。','相机/机器人基座安装或相机配置改变')
item('wrist_extrinsics','腕部相机相对于工具安装坐标系的位置和方向','unavailable','No valid independently measured hand-eye transform','eye-in-hand：多方向旋转/平移与标靶观测拟合，验证未参与拟合的姿态。','相机/夹爪安装改变')
item('rgb_depth_registration','RGB与深度对齐误差及坐标关系','unavailable','Co-indexed simulated pixels, independent alignment validation absent','不同距离标定板检查边缘对齐/遮挡/重投影，报告误差。','传感器/分辨率/对齐算法改变')
item('depth_units','完整深度单位、编码和距离含义','interface_contract','Approved sensor interface','已通过编码无损往返验证；实机需用长度基准核验比例。','深度模式/编码/传感器改变',{'units':'metres','dtype':'float32','encoding':'NPZ lossless','key':'depth','convention':'optical axial Z (distance_to_image_plane)','rgb_size':[1280,960],'rgb_jpeg_quality':75,'footer_exclusion_px':56},'Lossless coding does not imply accurate physical sensing. NaN/Inf retained. Do not convert invalid pixels into measured surfaces.')
item('depth_accuracy','深度比例、偏置、噪声、厘米级准确度与有效范围','unavailable','No independent range/surface accuracy study','已知距离平板多距离/角度/材质重复测量；透明瓶/反光表面单独评估。','传感器/曝光/光线/距离/材质改变')
item('camera_timing','两路曝光延迟、RGB/深度同步与机器人反馈时间偏差','unavailable','Capture timestamps available; hardware-style latency not independently measured','闪光/运动标靶与机器人时钟联合测试，记录时间偏移、抖动与丢帧。','采集/通信/时钟/负载改变')
item('camera_photometry','曝光、白平衡、焦点及自动控制状态','unavailable','Not fully exposed as measured device characteristics','固定/记录设置，检查清晰度、饱和区及动态模糊。','照明/镜头/设置改变')
item('execution','执行器单位、限位、到位语义、取消与超时','interface_contract','/robot/kinematics.json + runner system contract + action_results','检查实际反馈与终态，不将completed视为抓放成功。','harness/机器人驱动版本改变',{'arm_units':'rad','finger_units':'m','arm_move_6_values':'preserve existing gripper hold state','arm_move_8_values':'explicitly commands fingers too','force_limit':'maximum joint drive force, not target contact force','arm_fk_position_tolerance_m':.003,'arm_fk_orientation_tolerance_rad':.015,'max_joint_error_rad':.012,'program_compute_budget_max_s':120,'approved_io_wait_budget_max_s':600,'llm_call_timeout_s':None},'These are software contracts and tolerances, not certified robot accuracy. gripper_end is not measured TCP. Read action_results and measured state after partial/canceled commands.')
item('live_self_state','关节位置、速度、力矩/力、夹爪与驱动目标','per_run_live_sensor','Current approved robot feedback only','使用同时间戳状态，缺失字段保持null；只从当前run积累经验。','每次动作后需刷新','Current observation packet and action_results','Not a one-time measurement; never replace with another run state.')
item('response_dynamics','控制响应延迟、最大可靠速度/加速度、制动距离','unavailable','No independent dynamic envelope certification','设备台架多方向多负载测跟踪/超调/停止时间；不能用任务成功轨迹代替。','驱动/负载/安装/控制周期改变')
item('workspace','机器人自身可达范围与自碰撞估计','manufacturer_design','Manufacturer robot geometry + FK/IK','可自行由机器人资产估计；真实安装中需独立验证工具偏移与余量。','机器人/工具改变','/robot/design + /robot/tools/robot_tools.py','No environment clearances included. Generic IK does not check obstacles; observe actual scene through current cameras.')
item('frame_dictionary','坐标系、单位、变换方向与版本字典','interface_contract','Robot chain and sensor schema','记录from/to、轴约定、长度/角度单位和标定版本，禁止混用光学/基座系。','设备配置或标定版本改变',{'camera':'optical x right/y down/z forward','robot':'base_link per manufacturer URDF','tool_reference':'gripper_end nominal','length':'m','angle':'rad','missing_transform':None})
item('revalidation','重复性、误差报告与失效条件','interface_contract','Commissioning policy','每项保存方法、仪器、原始证据、样本量、拟合/留出误差、日期/温度/负载及版本指纹。','对应项目安装、软件或适用条件改变','Do not reuse calibration after a relevant change without revalidation.')
links=[]
root=ET.parse(R/'urdf/00-arm-rs_asm-v3.urdf').getroot()
assert sha(R/'urdf/00-arm-rs_asm-v3.urdf')==robot['source_sha256']
for link in root.findall('link'):
 d={'name':link.attrib['name'],'frame':'link local coordinates','source':'manufacturer_design','uncertainty_m':None}
 inert=link.find('inertial')
 if inert is not None:
  d['inertial_design']={x.tag:dict(x.attrib) for x in inert}
 pts=[]
 for v in link.findall('visual'):
  mesh=v.find('geometry/mesh')
  if mesh is None:continue
  rel=mesh.attrib['filename'].split('/meshes/',1)[-1];path=R/'meshes'/rel
  assert path.resolve().is_relative_to(R.resolve())
  m=trimesh.load(str(path),force='mesh');p=np.asarray(m.vertices)*np.array([float(x) for x in mesh.get('scale','1 1 1').split()])
  origin=v.find('origin');xyz=[float(x) for x in origin.get('xyz','0 0 0').split()] if origin is not None else [0,0,0];rpy=[float(x) for x in origin.get('rpy','0 0 0').split()] if origin is not None else [0,0,0]
  transform=trimesh.transformations.euler_matrix(*rpy);transform[:3,3]=xyz
  pts.append(trimesh.transform_points(p,transform))
 if pts:
  a=np.concatenate(pts);bounds=np.array([a.min(axis=0),a.max(axis=0)])
  d.update(visual_bounds_m=bounds.tolist(),visual_extent_xyz_m=(bounds[1]-bounds[0]).tolist())
 links.append(d)
doc={'schema_version':1,'version':'device-commissioning-v1-20261027','robot_urdf_sha256':robot['source_sha256'],'environment_geometry_included':False,
 'source_dependencies':{n:sha(S/n) for n in ['robot.json','robot_queue.py','robot_feedback.py','geometry.py','calibration_profiles/v5_final/gripper_sensor_profile.json','calibration_profiles/current.json']},
 'usage':'Read status and uncertainty before using each item. Same frozen device data across all runs; no task history or successful trajectory.',
 'boundary':'No bottle/table/wall poses, dimensions, friction, masses, collision meshes, random seeds or hidden success labels. Even if measurable in a real cell, scene surveys are not included in this approved device-only bundle.',
 'items':rows,'robot_link_design':links}
(S/'device_information.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
lines=['B601 设备资料与一次性标定清单','版本：'+doc['version'],'范围：只包含机器人及相机设备资料；没有环境/物体建模或其他run历史。','重要：unavailable表示尚未测得，绝不能当作标定已完成。厂家设计值不等于实测。独立模拟台架统计不等于真实硬件标定。','四个新运行共享冻结版本，各自传感器/记忆仍完全独立。','已知缺项：独立顶部/腕部外参、TCP实测偏移、指腹实际净距映射均不可用。不得读取场景补齐。','模型可通过本run允许图像/深度/机器人反馈自行估计，需报告不确定性。']
for i,r in enumerate(rows,1):
 lines += [f'\n{i}. {r["label"]} [{r["status"]}]',f'来源：{r["source"]}',f'值/入口：{json.dumps(r["value"],ensure_ascii=False)}',f'限制：{r["uncertainty_and_limits"]}',f'测量方法：{r["measurement_method"]}',f'失效/重测：{r["revalidate_when"]}']
lines+=['\n机器人各连杆局部尺寸与惯性设计数据见同目录device_information.json的robot_link_design。','不能把关节位移之和当作指腹净距；不能把gripper_end当作已标定的瓶子抓取中心；不能把关节驱动力限幅当作指腹接触力；不能把有厘米读数当作±1厘米准确度。','测量记录推荐字段：设备与安装版本、方法、操作者/仪器、单位/坐标约定、样本数、拟合误差、独立验证误差、不确定度、适用载荷/温度/力级、时间、文件哈希。','未提供：任何生产场景USD、平台/瓶子/墙体真值坐标和物性、碰撞身份、其他seed报告、任务轨迹。']
(S/'device_information.txt').write_text('\n'.join(lines)+'\n')
print(json.dumps({'items':len(rows),'links':len(links),'status_counts':{x:sum(r['status']==x for r in rows) for x in sorted({r['status'] for r in rows})},'sha256':sha(S/'device_information.json')},ensure_ascii=False))
