"""Build a readable host report from completed evidence; no GPU initialization."""
import argparse,json,sys,datetime
from pathlib import Path
from zoneinfo import ZoneInfo
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from launch import save,digest
from isaac_storage import STORAGE_UUID, require_data_path,IMAGE

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=require_data_path(args.run)
 result=json.loads((run/'result.json').read_text());sections=result['sections']
 source=json.loads((run/'source-manifest.json').read_text());audit=json.loads((run/'asset-audit.json').read_text())
 contacts=json.loads((run/'contact-audit-complete-archives.json').read_text()) if (run/'contact-audit-complete-archives.json').exists() else {}
 media=json.loads((run/'qualification-media/media-verification.json').read_text()) if (run/'qualification-media/media-verification.json').exists() else {}
 def get(name):return sections.get(name,{}).get('result',{})
 workspace=get('swap_workspace_and_interference');checks=workspace.get('checks',[])
 families={}
 for row in checks:
  key=str((row['arm'],row['target'],row['heading_rad']))
  families[key]=families.get(key,False) or row['result']['ik_status']=='Success'
 table=[]
 for name,title in [('device_drives_gravity','基座/关节/限位/驱动/重力读回'),('initial_rgbd','三路原生RGB-D与仿真标定'),
  ('visual_physics_tcp','视觉/PhysX/FK/TCP一致性'),('gravity_hold_1s','1秒重力保持'),('bounded_joint_motion','双臂15mrad有限关节运动'),
  ('cartesian_motion_gripper_receipts','双臂20mm末端移动与空爪开闭/动作回执'),('second_reset','第二次reset及传感器重建'),('no_model_runtime_evidence','未加载/调用学习模型证据')]:
  entry=sections.get(name,{});v=entry.get('result',{})
  passed=entry.get('status')=='tested' and v.get('passed',True)
  table.append(dict(item=title,status='通过' if passed else '未通过',section=name))
 table.extend([dict(item='交换区预接近IK/双臂干涉',status=f'部分验证：IK {workspace.get("ik_successes",0)}/{workspace.get("ik_total",0)}；姿态族 {sum(families.values())}/{len(families)}'),
  dict(item='完整抓持/交换/保持朝向与正反面/释放归位',status='未测试'),
  dict(item='规划桌面与物理桌面',status='不一致：共享规划器桌面低25mm，不能作为桌面无碰撞证明'),
  dict(item='原版冻结布局复刻',status=f'阻塞：{audit["missing"]}/{audit["layouts"]}个LFS对象缺失'),
  dict(item='正式CLI真实工具/OS隔离预检',status='未执行；禁止据此启动正式评测')])
 evidence=dict(run=str(run),mechanical_integration_passed=result.get('mechanical_integration_passed',False),compatibility_table=table,
  workspace_pose_families=families,original_layout_missing=audit['missing'],
  original_missing_bytes=sum(x.get('expected_bytes',0) for x in audit['files']),
  overall_ready_for_official_swap_T=False,report_generated_singapore=datetime.datetime.now(ZoneInfo('Asia/Singapore')).isoformat())
 evidence['cartesian_tracking']=[{key:row[key] for key in ('arm','kind','measured_delta_z_m','position_error_m','angle_error_rad')} for row in get('cartesian_motion_gripper_receipts').get('checks',[]) if row['kind']=='move_up_20mm']
 save(run/'delivery-summary.json',evidence)
 lines=['swap_T / 双臂 B601-RS 兼容性诊断报告',evidence['report_generated_singapore'],'',
  '结论：原版复刻仍被165个冻结布局缺失阻塞。本次为显式标记的兼容性诊断场景，不是官方布局或LLM任务成功实验。',
  f'机械集成检查通过：{evidence["mechanical_integration_passed"]}。正式任务启动准备：未就绪。',
  f'运行：{run}',f'持久化后端：{IMAGE}；UUID ZRH_STORAGE_UUID；无系统盘回退。','',
  '兼容性项目：']
 lines.extend(f'- {row["item"]}：{row["status"]}' for row in table)
 lines+=['','实际配置与修改：',
  '- 原版红蓝T块80×60×15mm、房间、桌面、相机架和swap_T评估器；诊断位置x=±0.06、y=-0.175，初始朝向0/90度。该JSON不是恢复的官方布局。',
  '- B601-RS使用已修复b601-flat-v1.usdc；刚体平级，保持厂家网格/惯性/关节锚点。基座沿用[-0.3,-0.45,0.765]、[0.3,-0.45,0.765]与原版yaw90度。',
  '- 每臂六轴扭矩限值36/36/36/14/14/14Nm；重力开启。控制点gripper_end，名义指腹中心偏移[-0.0075,0,0]米。物理指腹开度和力未独立标定。',
  '- 重用已修复机器人专用FK/IK、传感器刚性同步和保守碰撞模型；未修改共享文件、原始资产或冻结任务源码。',
  '- 运动后端是共享B601的CuRobo IK + 关节插补，未初始化完整轨迹优化器。碰撞球包含冻结张开的B601指部；通用上游诊断中的X5手指范围说明不能用作本机指腹计量。',
  '- 本任务入口修正独立诊断动作日志编号、run_id/最终source manifest绑定与第二次reset证据命名；动作截图在上次采集完成后0.1墙钟秒采样，关键边界额外采集。',
  '- 本轮曾出现原生local-pose读取路径SIGSEGV，之后改为实时刚体world pose减环境原点。第二次reset曾出现空RGB缓冲，修复版对每次render product使用唯一身份，并在释放前解绑私有bbox附件、重绑腕部同步；是否通过以本run各项结果为准。',
  '- T块仅额外启用私有接触报告。接触/物体真值与本报告均为宿主诊断，不得作为后续实验CLI经验输入。',
  '- 没有启动感知服务、实验LLM或正式抓取评测。既有SAM3/Contact-GraspNet进程未终止；worker审计拒绝学习栈导入及服务端口连接，附进程/显存证据。','',
  '版本：',f'- source_revisions: {json.dumps(source["source_revisions"])}',f'- installed_packages: {json.dumps(source["installed_packages"])}',
  f'- robot: {json.dumps(source["b601_asset_repair"]["robot"])}','',
  '关键真实结果：',f'- gravity_hold: {json.dumps(get("gravity_hold_1s").get("arms",{}))}',
  f'- visual_robot_passed: {get("visual_physics_tcp").get("passed")}; RTX visible links: {get("visual_physics_tcp").get("actual_rtx_visible_links",{}).get("visible_links_checked")}/20；所有20条刚体另有Fabric/PhysX核对。',
  f'- task workspace: {workspace.get("ik_successes",0)}/{workspace.get("ik_total",0)} IK通过；{sum(families.values())}/{len(families)}个臂/位置/朝向族至少一个倾斜候选通过。',
  f'- 20mm上移目标的实际跟踪：{json.dumps(evidence["cartesian_tracking"])}。此处通过仅指有界运动与既有到位阈值检查，不是20mm精确位移或毫米级运动精度验收。',
  f'- dual_arm_screens: {json.dumps(workspace.get("dual_arm_screens",[]))}',
  f'- evaluator initial unswapped predicates: {json.dumps(get("original_evaluator_interface").get("predicate_values_initial_unswapped"))}',
  '- 原始深度为640×480 float32米制NPY，三路RGB为原生PNG。标定来自仿真渲染参数和活动光学姿态，不是实物独立测量。',
  '- 初始head可见两块T；两腕RGB-D有效，但T块不在初始腕部视野内。未声称完整抓持过程无遮挡。',
  f'- contact archive parse errors: {json.dumps(contacts.get("errors",[]))}',
  f'- contact pairs: {json.dumps(contacts.get("pairs",[]))}',
  '- 接触身份范围：物体contact filter是在首次场景绑定，第二次reset重建静态几何后的身份映射未重新验收；round>0对象接触标签仅保留原始记录，不能据此断言接触对象。初始T块/桌面支撑结论仅用round 0记录。',
  '- 上述接触只覆盖实际采样到的碰撞体，不能证明全场景无穿模或无高速漏碰；手指与T块真实接触/抓持未测。','',
  '审阅媒体：',f'- mode: motion_only；按simulation_seconds一倍速；H265/MP4；原生640×480，派生1280×960、25fps；期望动作时长 {media.get("expected_duration_s")} 秒。',
  '- 保留来源项目/仿真时间及映射；省略非动作等待；原始RGB和数值深度保留。']
 lines.append('- capture_identity_and_completeness: '+json.dumps({'identity':media.get('source_capture_identity'),'capture':media.get('capture_completeness')}))
 lines.extend('- '+v['path'] for v in media.get('videos',[]))
 lines+=['','验证/重跑命令（从Robotics工作区；需要宿主GPU权限）：','python3 -B work/ora-task-compat/swap_T/launch.py',
  f'ora-runtime/robodojo-runtime/env/bin/python -B work/ora-task-compat/swap_T/postprocess.py {run}',
  f'ora-runtime/robodojo-runtime/env/bin/python -B work/ora-task-compat/swap_T/finalize.py {run}','',
  '证据索引：asset-audit.json、source-manifest.json、worker-implementation-hashes.json、result.json、motion-receipts.json、joint-probe-receipts.json、collider-inventory.json、contact-audit-complete-archives.json、qualification-media/media-verification.json、gpu-before.csv、compute-before.csv、gpu-after.csv。',
  '本次不上传Drive。所有旧运行、失败证据、RGB及深度均保留。']
 report=run/'REPORT.txt';temporary=report.with_suffix('.tmp');temporary.write_text('\n'.join(lines)+'\n');temporary.replace(report)
 print(report)

if __name__=='__main__':main()
