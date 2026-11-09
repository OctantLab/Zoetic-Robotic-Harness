"""Read-only evaluation of completed parallel trials; writes a user report.

Never supplies evaluation/private reset information to the model or controller.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
from audit import AuditLog
from broker import atomic_json


def summarize(root):
    root=Path(root)
    aggregate=json.loads((root/'parallel_report.json').read_text())
    summaries={}
    lines=['B601 双种子并行测试','',
           f"模型：两组均为 Codex CLI / gpt-6-astra / effort={aggregate['configuration']['reasoning_effort']}。",
           '条件：独立 Isaac Sim 进程、种子、Kit 配置、控制队列、CLI 网关、审计与录像。',
           '模型输入：顶部和腕部 RGB-D、机器人自身反馈、厂家运动学。新几何查询接口已启用。',
           '当前安装没有独立外参标定；相机坐标可用，基座坐标返回 null。',
           '成功判定来自传感器关联的动作/视觉检查清单，不是仿真物体真值。','']
    for seed,trial in aggregate['trials'].items():
        folder=root/f'seed-{seed}';control=folder/'controller'
        def load(path,default): return json.loads(path.read_text()) if path.exists() else default
        trace=load(control/'episode_trace.json',[])
        checklist=load(control/'checklist_report.json',{})
        phases=Counter(x['decision'].get('phase',x['decision'].get('kind')) for x in trace)
        feedback=Counter(x['feedback'].get('status') for x in trace)
        operations=Counter();progress_messages=[]
        trusted_actions={};last_decision={};assessment_rejections=[]
        if (control/'audit/events.jsonl').exists():
            for line in (control/'audit/events.jsonl').read_text().splitlines():
                event=json.loads(line)
                if event['kind'] in ('action_completed','decision','decision_rejected'):
                    payload=load(control/'audit/blobs'/event['blob']['sha256'],{})
                    if event['kind']=='action_completed':
                        trusted_actions[payload['kind']]=payload
                    elif event['kind']=='decision':
                        last_decision=payload
                    elif last_decision.get('kind')=='assessment':
                        reason='not_resolved_by_summary'
                        if last_decision.get('step_id')=='confirm_lift' and 'probe_lift' not in trusted_actions:
                            reason='missing_trusted_completed_probe_lift'
                        assessment_rejections.append({'round':event.get('context',{}).get('turn',-1)+1,
                            'step_id':last_decision.get('step_id'),'reason':reason})
                if event['kind']=='tool_request':
                    operation=event['context']['operation']
                    operations[operation]+=1
                    if operation=='progress':
                        blob=control/'audit/blobs'/event['blob']['sha256']
                        progress_messages.append(load(blob,{}).get('message',''))
        actuator_replies=Counter()
        for reply in (folder/'simulator/command_queue/replies').glob('*.json'):
            response=load(reply,{})
            actuator_replies['completed' if response.get('ok') else response.get('error','unknown')]+=1
        execution_errors=[{'round':i+1,'phase':x['decision'].get('phase'),
                           'status':x['feedback'].get('status'),
                           'duration_s':x['feedback'].get('duration_s'),
                           'stderr':x['feedback'].get('stderr','')}
                          for i,x in enumerate(trace)
                          if x['decision'].get('kind')=='program' and x['feedback'].get('status')!='completed']
        videos=[]
        for manifest in sorted((folder/'simulator/videos').glob('*continuous*.manifest.json')):
            meta=load(manifest,{})
            video=manifest.with_name(manifest.name.replace('.manifest.json',''))
            # VideoRecorder uses <stem>.manifest.json and <stem>.mkv.
            if not video.exists(): video=manifest.with_name(manifest.name.replace('.manifest.json','.mkv'))
            videos.append({'path':str(video.relative_to(root)),'manifest':str(manifest.relative_to(root)),
                           'status':meta.get('status'),'frames':meta.get('frame_count'),
                           'sha256':hashlib.sha256(video.read_bytes()).hexdigest() if video.is_file() else None})
        summary={'seed':int(seed),'task_complete':trial.get('task_complete',False),
                 'completed_decisions':len(trace),'phases':dict(phases),'feedback':dict(feedback),
                 'tool_requests':dict(operations),'checklist':checklist,'tokens':trial.get('tokens'),
                 'actuator_reply_counts':dict(actuator_replies),'execution_errors':execution_errors,
                 'assessment_rejection_diagnostics':assessment_rejections,
                 'model_progress_messages':progress_messages,
                 'termination':trial.get('supervisor_error') or trial.get('run_status'),
                 'sensor_exit':trial.get('sensor_exit'),'videos':videos,
                 'audit':AuditLog(control/'audit').verify() if (control/'audit/events.jsonl').exists() else None,
                 'visual_selection':load(folder/'visual-task/image-selection.json',{})}
        summaries[seed]=summary
        token=trial.get('tokens',{})
        part=[f'种子 {seed}',f'完整任务通过：{summary["task_complete"]}',
              f'完成决策轮数：{len(trace)}',f'结束状态：{json.dumps(summary["termination"],ensure_ascii=False)}',
              f'动作阶段：{json.dumps(dict(phases),ensure_ascii=False)}',
              f'执行反馈：{json.dumps(dict(feedback),ensure_ascii=False)}',
              f'工具调用：{json.dumps(dict(operations),ensure_ascii=False)}',
              f'执行器回复：{json.dumps(dict(actuator_replies),ensure_ascii=False)}',
              f'判定拒绝诊断：{json.dumps(assessment_rejections,ensure_ascii=False)}',
              f'最后模型进度说明（不是独立成功证明）：{progress_messages[-1] if progress_messages else "无"}',
              f'已知 token 用量：{json.dumps(token.get("known_totals"),ensure_ascii=False)}',
              f'用量完整性：{json.dumps(token.get("complete_by_field"),ensure_ascii=False)}',
              f'传感器退出：{json.dumps(summary["sensor_exit"],ensure_ascii=False)}','']
        lines.extend(part)
        for video in videos:
            path=root/video['path']
            path.with_suffix('.txt').write_text('\n'.join(lines[:8]+['']+part+[
                '这是该种子对应通道的 RGB HEVC 录像，原始米制深度单独保留。',
                '播放帧率不代表动作真实耗时；实际时间戳见逐帧索引。',
                '缓存 token 已包含在输入中，推理 token 已包含在输出中；缺失用量不是零。'])+'\n')
    aggregate['evaluation']=summaries
    lines.extend(['合计已知 token：'+json.dumps(aggregate['aggregate_tokens']['known_totals'],ensure_ascii=False),
                  '完整性：'+json.dumps(aggregate['aggregate_tokens']['complete_by_field'],ensure_ascii=False),
                  '缓存输入已含于输入、推理已含于输出，不重复相加。',
                  '若有未返回 usage 的请求，总量只是已知下限。','',
                  '结果解释：动作阶段名和模型的进度描述不能单独证明成功；未完成证据检查的步骤仍为 pending。',
                  '本次执行器要求全部关节到位；夹爪受物体接触阻挡时也可能返回 tracking_failed，不能单凭此判定抓空。',
                  f"生成程序的单次 RPC 等待上限为 {aggregate['configuration'].get('action_rpc_timeout_s',30)} 秒；慢速仿真中可能在动作已经发生后超时，模型需重新观测。",
                  '两组运行使用相同接口和超时设置，测试途中未修改控制程序。'])
    atomic_json(root/'evaluation_report.json',aggregate)
    (root/'report.txt').write_text('\n'.join(lines)+'\n')
    return aggregate


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=summarize(args.out)
    print(json.dumps({seed:{k:r[k] for k in ('task_complete','completed_decisions','phases','tool_requests')}
                      for seed,r in result['evaluation'].items()},ensure_ascii=False))
