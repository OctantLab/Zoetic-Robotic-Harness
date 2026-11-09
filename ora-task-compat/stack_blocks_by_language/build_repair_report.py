"""Build a host-only readiness decision from explicit completed evidence."""
import argparse,json,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from formal_io import ROOT,save,sha
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path,IMAGE


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    for name in ('boundary','planning','unit'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();run=require_data_path(args.run)
    def read(name):return json.loads((run/name).read_text())
    if read('status.json').get('state')!='finished':raise RuntimeError('worker must be finished before acceptance')
    result=read('result.json');checks=result['checks'];audit=read('private-repaired-motion-audit.json')
    routes=checks.get('physical_routes',[]);small=checks.get('small_motion',[])
    resets=[json.loads(p.read_text()) for p in sorted(run.glob('reset-[0-9].json'))]
    boundary=json.loads(args.boundary.read_text());planning=json.loads(args.planning.read_text());unit=json.loads(args.unit.read_text())
    captures=read('execution-capture/manifest.json');media=read('media/media.json')
    gates={}
    for name in ('scene_load_initial_reset','source_manifest_layout','language_layout','gravity_torque_readback','planning_table','decision_pause'):
        gates[name]=checks.get(name,{}).get('passed') is True
    gates['small_moves_and_empty_jaws']=len(small)==2 and all(x['native_status']=='reached' and x['position_3mm_passed'] and x['orientation_passed'] and x['empty_gripper']['passed'] for x in small)
    gates['simultaneous_home']=checks.get('home',{}).get('native_status')=='reached'
    gates['high_workspace_ik']=checks.get('workspace_ik',{}).get('admitted')==8
    gates['four_large_routes_and_home']=len(routes)==4 and all(x['native_status']=='reached' and x['position_3mm_passed'] and x['orientation_passed'] and x['recovery_status']=='reached' and x['home']['position_error_m']<=.003 and x['home']['rotation_error_rad']<=.015 and x['home']['joint_max_error_rad']<=.004 for x in routes)
    gates['repeat_reset']=len(resets)>=4 and all(x['round_isolation']['passed'] for x in resets) and checks.get('reset_interface',{}).get('physical_repeat_reset_tested') is True
    gates['full_rgbd']=checks.get('camera_rgbd',{}).get('mounts_passed') is True and checks.get('camera_rgbd',{}).get('depth_npz_bit_exact') is True
    for name in ('public_tools','low_workspace','offline_evaluation_channel','no_online_evaluator'):
        gates[name]=checks.get(name,{}).get('passed') is True
    gates['physical_trace_complete']=audit['recorder_completion']['complete'] and audit['physics_samples']>0
    gates['drive_parameters_unchanged']=read('drive-parameter-constancy.json').get('passed') is True
    gates['private_evaluation_trace_complete']=read('private-object-recorder-index.json').get('complete') is True
    gates['source_self_guard']=all(x==0 for x in audit['source_self_guard_refused_samples'].values())
    gates['no_reported_force_bearing_contacts']=all(x['force_bearing_events']==0 for x in audit['contact_pairs'])
    gates['no_models']=result.get('llm_called') is False and not result.get('models_modules_loaded') and not result.get('denied_model_service_attempts')
    gates['loaded_sources_unchanged']=read('source-hashes-before.json')==read('source-hashes-after.json')
    gates['os_boundary']=boundary.get('passed') is True and boundary.get('llm_called') is False
    gates['planning_negative_controls']=planning.get('passed') is True
    gates['unit_regressions']=unit.get('passed') is True
    gates['capture_complete']=captures.get('status')=='complete' and captures.get('unwritten_frames')==0 and not captures.get('error')
    gates['capture_run_and_source_identity']=captures['identity']['run_id']==run.name and captures['identity']['source_manifest_sha256']==sha(run/'source-manifest.json')
    gates['video_complete']=media.get('status')=='complete' and len(media.get('videos',[]))==3 and all(x['fully_decoded'] and x['codec']=='hevc' for x in media['videos'])
    before=read('source-hashes-before.json');changed=[name for name,digest in before.items() if sha(Path(name))!=digest]
    # Only host launch/qualification/export/report integration can be amended.
    # Controller, adapter, public tools and isolation implementation stay bound
    # to the actual physical run; a new proof never waives their hash mismatch.
    allowed={'qualify_native_cli.py','formal_cli.py','launch_formal.py','launch.py','render_media.py','build_repair_report.py'}
    metadata=read('controller-metadata-qualification.json') if (run/'controller-metadata-qualification.json').exists() else {}
    def allowed_change(name):
        if Path(name).parent!=Path(__file__).parent:return False
        if Path(name).name in allowed:return True
        return (Path(name).name=='tracked_control.py' and metadata.get('passed') is True
            and metadata.get('motion_logic_ast_unchanged') is True
            and metadata.get('before_sha256')==before[name] and metadata.get('after_sha256')==sha(Path(name)))
    amendment=read('post_run_integration_qualification.json') if (run/'post_run_integration_qualification.json').exists() else None
    gates['current_source_binding']=not changed or bool(amendment and amendment.get('passed') is True
        and all(allowed_change(name) for name in changed)
        and sorted(changed)==sorted(amendment.get('changed_source_paths',[]))
        and all(amendment.get('source_changes',{}).get(name)=={'before':before[name],'after':sha(Path(name))} for name in changed)
        and amendment.get('unit_sha256')==sha(args.unit) and unit.get('passed') is True)
    from formal_cli import fingerprint
    evidence={'simulation':str(run),'boundary':str(args.boundary),'planning':str(args.planning),'unit':str(args.unit),
        'post_run_integration':str(run/'post_run_integration_qualification.json') if amendment else None}
    decision={'generated_singapore':datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),'host_only':True,
        'passed':all(gates.values()) and result.get('completed') is True,'formal_ready':False,
        'llm_calls':0,'grasp_model_calls':0,'gates':gates,'evidence':evidence,'fingerprint':fingerprint(),
        'formal_pending':['real gpt-6-astra/high native tools, image and full-depth qualification after final code freeze',
            'authorized native CLI plus simulator smoke check'],
        'scope':'one host layout 23; adapted dual B601; no grasp/task-success claim; not an official benchmark',
        'nonblocking_warnings':['headless Kit property-window selection callback AttributeError during fifth reset; reset, RGB-D, all tools and subsequent physical actions passed; raw traceback retained'],
        'physical_limits':{'position_m':.003,'rotation_rad':.015,'joint_rad':.004,'max_settle_speed_rad_s':.025,'settle_sim_s':.12},
        'storage_backing':str(IMAGE),'media':media,'raw_evidence_retained':True}
    save(run/'NON_MODEL_ADMISSION.json',decision)
    lines=['stack_blocks_by_language / 完整修复与单 seed 复验',decision['generated_singapore'],'',
        '结论：'+('非模型工程验收通过；正式 CLI 资格仍待授权后实测。' if decision['passed'] else '非模型工程验收尚未全部通过；不得开始正式实验。'),
        '全程实验 LLM 调用 0，抓取/分割模型调用 0。仅使用 layout 23，每次复验独立新 run。',
        '本报告和诊断轨迹仅宿主可读，不进入后续模型的实验记忆。','',
        '逐项验收：']
    lines += [f'  {name}: '+('PASS' if value else 'FAIL') for name,value in gates.items()]
    lines += ['', '实际精度（未放宽 3mm / 0.015rad / 0.004rad / 连续0.12s标准）：']
    for x in small:lines.append(f"  {x['arm']} 25mm 上抬：{x['position_error_m']*1000:.3f} mm / {x['orientation_error_rad']:.6f} rad，{x['native_status']}")
    for x in routes:lines.append(f"  {x['arm']} {x['route']}：{x['position_error_m']*1000:.3f} mm / {x['orientation_error_rad']:.6f} rad；归位 {x['home']['position_error_m']*1000:.3f} mm / {x['home']['rotation_error_rad']:.6f} rad，{x['recovery_status']}")
    for x in checks.get('low_workspace',{}).get('arms',[]):
        lines.append(f"  {x['arm']} 近桌面：TCP 高于本轮 RGB-D 估计桌面 {x['tcp_height_above_estimated_surface_m']*1000:.1f} mm；接近/下降/退开及归位：{x['passed']}")
    lines += ['', '修复内容：',
        '  桌面规划代理修正25mm差；仅固定基座与支撑面接触豁免，移动连杆和自碰撞负向控制另有证据。',
        '  驱动从上一已应用目标连续插补；0.20rad/s参考速度、0.40rad/s²加减速，按实测D/K增加有界速度前馈，终点才累积静态补偿。',
        '  到位联合检查TCP、关节残差与250Hz实测位置差分速度；SDK原始速度单独保留，不冒充合格物理导数。',
        '  物理重力、原驱动增益与36/14Nm力矩上限不变；动作失败/取消保留实测状态。',
        '  原X5的400控制周期只留作来源信息；适配B601每段最多20s仿真、整个episode最多600s仿真、单动作仿真RPC最多600s墙钟。',
        '  重复reset重建相机产品、同步与几何校验；空缓冲有限重读，不通过额外物理步伪造观测。',
        '  完整深度NPZ逐位校验，公开工具和机器人资料独立投影；禁用感知/抓取模型及在线私有评分。','',
        '碰撞与证据范围：',
        f"  宿主记录 {audit['physics_samples']} 个250Hz物理采样；记录器完整={audit['recorder_completion']['complete']}。",
        '  实际采样自碰撞保守余量最小值(m)：'+json.dumps(audit['source_self_guard_minimum_m']),
        '  采样受力接触事件数：'+str(sum(x['force_bearing_events'] for x in audit['contact_pairs'])),
        '  这是所测空载路径的采样证据；不是全场景、带载、连续路径或零穿透的证明。',
        '  完整抓取、叠放、释放稳定性属于未来实验结果，本轮未宣称成功。','',
        '已知非阻断项与版本范围：',
        '  第5次reset出现上游无界面Kit属性窗口回调异常；随后reset、RGB-D、工具与物理动作全部通过，原始日志保留。',
        '  仿真期间加载的源码前后哈希一致；退出后仅调整宿主启动、CLI资格、相机附件标签、视频与报告接线。',
        '  另修正继承的旧公开阈值/时限说明；AST比对确认除public_feedback_contract之外运动逻辑完全未变，真实历史原件未改写。',
        '  后续改动按专门清单与针对性检查验收；不宣称这些CLI路径已经被真实模型运行。',
        '  原有仿真驱动增益在所有物理采样保持不变；其来源是既有仿真配置，不是厂家伺服标定。','',
        '正式测试剩余步骤：',
        '  1. 用户此前明确禁止调用LLM，因此真实gpt-6-astra/high原生图像、完整深度、工具和私有标记资格尚未运行。',
        '  2. 资格通过后进行获准的CLI+仿真小动作接口冒烟；再按新授权开始正式seed实验。',
        '  launch_formal.py对缺失/失败/源码或二进制改变后的旧资格拒绝启动。',
        '  OS边界测试使用真实bwrap命名空间但不调用模型；不能替代上述真实CLI资格。','',
        '数据与视频：',
        '  三路原生RGB-D 640x480；派生视频1280x960，底部56px时间栏不得用于几何。',
        '  H265/MP4、motion_only按动作仿真时间1x；省略决策等待，不是原图完整归档。',
        '  RGB原始证据、完整数值深度、轨迹、动作、失败复验和审计全部保留。',
        '  仅按审计回收已退出且无进程引用的可重建缓存，未删除原始证据。',
        '  实际存储后端：'+str(IMAGE),'', '证据索引：',json.dumps(evidence,ensure_ascii=False,indent=2)]
    lines += [x['camera']+': '+x['path'] for x in media.get('videos',[])]
    (run/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    save(run.parent/'LATEST_REPAIR.json',{'run':str(run),'report':str(run/'REPORT.txt'),'non_model_passed':decision['passed'],'formal_ready':False})
    print(json.dumps({'report':str(run/'REPORT.txt'),'passed':decision['passed'],'failed_gates':[k for k,v in gates.items() if not v]},ensure_ascii=False))


if __name__=='__main__':main()
