"""Host-only delivery review. Never imported by a running policy or simulator."""
import collections,gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path

def read(p):return json.loads(p.read_text())
def save(p,v):
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(v,ensure_ascii=False,indent=2));temp.replace(p)
def textsave(p,s):
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(s);temp.replace(p)
def usage(rows):
    result={}
    for key in ('prompt_tokens','completion_tokens','total_tokens'):
        vals=[r.get('usage',{}).get(key) for r in rows]
        known=[v for v in vals if isinstance(v,int)]
        result[key]={'known_sum':sum(known) if known else None,'complete':len(known)==len(vals),'missing_turns':[r['turn'] for r,v in zip(rows,vals) if v is None]}
    return result
def contacts(run):
    pairs={};path=run/'private-drive-diagnostics/physics.jsonl.gz'
    with gzip.open(path,'rt') as stream:
        for line in stream:
            row=json.loads(line)
            if row.get('kind')!='contact':continue
            for c in row.get('contacts',[]):
                force=abs(c['normal_force_N'])
                if force<.05:continue
                key=(row['actor0'],row['actor1']);p=pairs.setdefault(key,{'actor0':key[0],'actor1':key[1],'samples':0,'max_force_N':0.,'minimum_separation_m':None,'action_ids':[]})
                p['samples']+=1
                if force>p['max_force_N']:p['max_force_N']=force;p['peak_physics_step']=row['physics_step'];p['peak_action_id']=row['action_id']
                if row['action_id'] not in p['action_ids']:p['action_ids'].append(row['action_id'])
                sep=c.get('separation_m')
                if sep is not None:p['minimum_separation_m']=sep if p['minimum_separation_m'] is None else min(sep,p['minimum_separation_m'])
    values=list(pairs.values());non=[p for p in values if '/ProductionVials/' not in p['actor1']]
    return {'available':True,'coverage':'sampled robot contact tensor; not complete continuous/cooked mesh coverage','force_filter_abs_N':.05,'completion':read(run/'private-drive-diagnostics/completion.json'),'pairs':values,'non_vial_pairs':non,'max_recorded_penetration_m':max([max(0.,-(p['minimum_separation_m'] or 0.)) for p in values] or [0.]),'penetration_free_certified':False}
def review(run,seed):
    result=read(run/'trial_report.json');assert result['status']=='ended'
    rows=[json.loads(x) for x in (run/'private-vial-motion.jsonl').read_text().splitlines()]
    initial=rows[0];chosen=max(range(2),key=lambda i:max(r['vials'][i]['position'][2]-initial['vials'][i]['position'][2] for r in rows))
    hold_id=rows[-1]['action_id'];hold=[r for r in rows if r['action_id']==hold_id];relative=[]
    for r in hold:
        ee=r['end_effectors_xyz_wxyz']['right'];q=ee[3:];rot=Rotation.from_quat([q[1],q[2],q[3],q[0]])
        relative.append(rot.inv().apply(np.asarray(r['vials'][chosen]['position'])-ee[:3]))
    a=np.asarray(relative);z=np.asarray([r['vials'][chosen]['position'][2] for r in hold]);z0=initial['vials'][chosen]['position'][2]
    motion={'selected_vial_index':chosen+1,'hold_action_id':hold_id,'recorded_hold_span_s':hold[-1]['sim_seconds']-hold[0]['sim_seconds'],'commanded_hold_s':.8,'minimum_height_gain_during_hold_m':float(z.min()-z0),'final_height_gain_m':float(z[-1]-z0),'height_range_during_hold_m':float(np.ptp(z)),'relative_position_drift_in_hold_m':float(np.linalg.norm(a-a[0],axis=1).max()),'final_speed_m_s':float(np.linalg.norm(hold[-1]['vials'][chosen]['velocity'])),'stationary_world_pose_certified':False}
    contact=contacts(run);bilateral=all(any(p['actor0'].endswith('/'+finger) and p['actor1'].endswith('/Vial_'+str(chosen+1)) for p in contact['pairs']) for finger in ('gripper_left','gripper_right'))
    summaries=read(run/'token_usage.json');actions=[]
    for f in sorted((run/'action-results').glob('*.json')):
        r=read(f);r=r.get('receipt',r);actions.append({k:r.get(k) for k in ('action_id','action','execution_status','failure_stage','failure_code','physics_steps','steps_used','sim_steps_total')})
    gates=[json.loads(x) for x in (run/'render-synchronization.jsonl').read_text().splitlines()]
    render={'captures':len(gates),'all_accepted_captures_matched':all(g['matched'] and g['samples'][-1]['robot_geometry']['passed'] for g in gates),'scope':'accepted visible robot links only; not a penetration certificate'}
    obs=sorted((run/'observations').glob('*/observation.json'))
    reviewed=read(run/'manual-visual-review.json')
    supported=reviewed['visual_lift_and_retention_supported'] and bilateral and motion['minimum_height_gain_during_hold_m']>=.1 and motion['relative_position_drift_in_hold_m']<.005
    report=read(run/'delivery/delivery-report.json')
    report['host_review']={'seed':seed,'task_evidence_supported':supported,'clean_collision_free_trial':False if contact['non_vial_pairs'] else None,'short_hold_only':True,'motion':motion,'bilateral_vial_contact_recorded':bilateral,'render':render,'manual_review':reviewed,'limitations':['0.8 seconds of holding is short-term evidence; no long-term retention or absolute stationary-pose qualification.','Robot and bottle oscillate together during hold; a small relative drift does not imply world-frame stillness.','No complete continuous penetration assessment.']}
    report['private_contact_analysis']=contact;report['token_accounting']=usage(summaries);report['action_terminal_summary']=actions
    report['verified_task_success']=None # preserve distinction from official evaluator / model claim
    report['preflight_usage_excluded']=True
    save(run/'delivery/delivery-report.json',report)
    save(run/'delivery/public-step-reports.json',summaries)
    vm=read(run/'delivery/video-time-map.json');token=report['token_accounting']['total_tokens']
    text=[f'B601-RS 玻璃瓶抬高实验 — seed {seed}',f'Run: {run.name}','模型：真实 Codex CLI gpt-6-astra / high；双臂 B601-RS，原 ORA 桌面与两玻璃瓶。',
          '结论：图像、相对位姿与双侧接触支持抓起、抬高超过10厘米并短时保持；不是原版 ORA 剪刀评估器判定。' if supported else '结论：现有证据不足以确认全部抓起条件。',
          '碰撞质量：检测到非目标接触，本次不能算无碰撞通过。' if contact['non_vial_pairs'] else '碰撞质量：已记录受力接触仅涉及瓶子；未覆盖全部连续碰撞，不能认证完全无穿模。',
          f'项目耗时 {result["elapsed_s"]:.2f} 秒；模型调用 {result["model_calls"]} 次；动作提交 {result["actions"]} 次；停止原因 {result["reason"]}。',
          f'保持末高度增量 {motion["final_height_gain_m"]*100:.3f} cm；保持期最低增量 {motion["minimum_height_gain_during_hold_m"]*100:.3f} cm；相对右夹爪最大漂移 {motion["relative_position_drift_in_hold_m"]*1000:.4f} mm。',
          f'保持命令0.8秒，采样首末跨度{motion["recorded_hold_span_s"]:.3f}秒；世界高度波动范围{motion["height_range_during_hold_m"]*1000:.3f}mm，末速度{motion["final_speed_m_s"]:.4f}m/s。仅证明短时随动保持，不能称为绝对静止或长期稳定。',
          f'Token 已知合计 {token["known_sum"]}；完整性 {token["complete"]}；缺失轮次（0起算）{token["missing_turns"]}。缺失为未知，不能按0处理。预检用量另列、未计入本seed。',
          f'顶部/左腕/右腕视频各{vm["expected_duration_seconds"]:.2f}秒，H265/MP4、1280×960；原始RGB-D相机640×480。动作内按仿真秒1倍速，省略CLI等待；25fps展示有帧量化，原始图像/数值证据保留。底栏project以执行采集流起点为原点，不能当作从进程启动计算的总耗时；sim为动作仿真时间。',
          '数据物理存于 STORAGE/Test/_linux-data.ext4；.isaac-test-data 是挂载入口。原始记录不改写；本报告是结束后的独立复核，不回灌任何CLI。','', '动作终态：']
    text.extend(f'{i+1}. {a["action"]} → {a["execution_status"]}；{a["failure_code"] or "无失败码"}；{a["action_id"]}' for i,a in enumerate(actions))
    text+=['','闭爪 not_reached 表示未到空闭合位置。不能单凭该码证明抓到；本轮另有双侧瓶子接触、视觉与随动证据。IK失败是规划拒绝，不等同于动作已执行。两组采用move_pose/set_gripper路径；grasp_execute的强制支撑面门槛不覆盖所有此类手动运动，因此不能从单个门槛推断全路径防碰撞已实施。','','私有离线接触摘要（仅已记录样本，力为模拟值）：']
    for p in contact['pairs']:text.append(f'{p["actor0"].split("/")[-1]} ↔ {p["actor1"]}：峰值{p["max_force_N"]:.3f}N，最小分离{p["minimum_separation_m"]}m，样本{p["samples"]}；峰值动作{p["peak_action_id"]}，物理步{p["peak_physics_step"]}。')
    text+=['','逐轮公开报告（原始模型对外观察/判断摘要；不是隐藏思维链）：']
    for row in summaries:text.extend([f'\n第{row["turn"]+1}轮；调用耗时{row["elapsed_s"]:.3f}秒；usage={json.dumps(row.get("usage"),ensure_ascii=False)}',row.get('summary') or '未提供公开摘要。'])
    textsave(run/'delivery/REPORT.txt','\n'.join(text)+'\n')
    return {'seed':seed,'run_id':run.name,'task_evidence_supported':supported,'motion':motion,'token_accounting':usage(summaries),'non_vial_contact_count':len(contact['non_vial_pairs']),'elapsed_s':result['elapsed_s'],'calls':result['model_calls'],'video_s':vm['expected_duration_seconds']}

if __name__=='__main__':
    b=require_data_path(sys.argv[1]);spec=read(b/'batch.json')
    results=[review(Path(r['directory']),r['seed']) for r in spec['runs']]
    save(b/'review-summary.json',results)
    manifest=read(b/'upload-manifest.json')
    for item in manifest['uploads']:
        raw=Path(item['path']).read_bytes();item.update(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),md5=hashlib.md5(raw).hexdigest())
    save(b/'upload-manifest.json',manifest)
    save(b/'upload-pending.json',{'status':'pending','folder_id':manifest['folder_id'],'manifest_sha256':hashlib.sha256((b/'upload-manifest.json').read_bytes()).hexdigest(),'uploads':manifest['uploads']})
    print(json.dumps(results,ensure_ascii=False,indent=2))
