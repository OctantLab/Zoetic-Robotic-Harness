"""Host-only, idempotent completed-batch reports. Never model inputs."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def package(root,output_root=None,video_root=None,delivery_tag=''):
    root=Path(root).resolve()
    batch=read(root/'parallel_report.json')
    if not batch:raise ValueError('Completed parallel_report.json required')
    output=Path(output_root).resolve() if output_root else root/'delivery';output.mkdir(parents=True,exist_ok=True)
    name_prefix=root.name+('-'+delivery_tag if delivery_tag else '')
    if (output/'manifest.json').exists():
        existing=read(output/'manifest.json')
        if not all(Path(x['path']).is_file() and sha(Path(x['path']))==x['sha256'] for x in existing['uploads']):
            raise ValueError('Existing completed delivery was altered; preserve it for investigation')
        if existing.get('complete_videos'):return existing
    tools=Path(__file__).resolve().parents[2]/'.tools/cuda128/bin'
    ffprobe=tools/'ffprobe';ffmpeg=tools/'ffmpeg'
    uploads=[];summaries=[]
    fields=[('observations','观察'),('judgment_summary','判断摘要'),('uncertainties','不确定性'),
            ('information_needed','所需信息'),('next_action','下一动作'),('verification_criteria','验证标准'),('previous_result','上步结果')]
    style='body{font:16px/1.6 system-ui;max-width:1000px;margin:32px auto;padding:20px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f7;padding:15px}video,img{max-width:100%}section{margin:28px 0;border-top:1px solid #ddd}'
    for seed in batch['configuration']['seeds']:
        trial=root/f'seed-{seed}';control=trial/'controller';folder=output/f'seed-{seed}';folder.mkdir(exist_ok=True)
        report=read(trial/'trial_report.json',{});check=read(control/'checklist_report.json',{})
        trace=read(control/'episode_trace.json',[])
        rounds=[read(p) for p in sorted((control/'round_reports').glob('*.json'))]
        private=read(trial/'simulator/private_truth/offline-report.json',{})
        penetration={k:private.get(k) for k in ('complete','hash_chain_valid','recorded_steps','tolerance_m',
                      'criterion','physical_penetration_pairs','missing_separation_samples','visual_intersection_status','limitations')}
        summary={'seed':seed,'controller_task_complete':report.get('task_complete',False),
          'status':report.get('run_status'),'supervisor_error':report.get('supervisor_error'),
          'model':report.get('model'),'effort':report.get('reasoning_effort'),
          'project_duration_s':report.get('duration_seconds'),'completed_decisions':len(trace),
          'round_reports':len(rounds),'tokens':report.get('tokens'),
          'device_information':read(control/'agent-run/task/manifest.json',{}).get('device_information'),
          'calibration_availability':read(control/'agent-run/calibration/index.json',{}),
          'phase_counts':dict(Counter(x.get('decision',{}).get('phase',x.get('decision',{}).get('kind')) for x in trace)),
          'checklist':check,'private_offline_penetration':penetration,
          'claim_limit':'Controller checklist is sensor-linked model assessment, not independent ground-truth grasp certification.'}
        notes='本报告仅在实验结束后生成，不反馈给CLI或任何seed。每轮内容为模型当时输出的公开观察和判断摘要，不是隐藏思维链。动作completed、夹爪闭合或扭矩变化不单独证明抓放成功。私有穿透诊断来自PhysX接触分离距离，AABB交叠不作穿模结论；无接触报告不排除高速穿越。缺失项标未知。缓存token包含在输入中，推理token包含在输出中。'
        pretty=lambda x:json.dumps(x,ensure_ascii=False,indent=2)
        text=[f'B601 seed {seed} 实验报告',notes,pretty(summary)]
        parts=[f'<!doctype html><meta charset="utf-8"><title>Seed {seed} 报告</title><style>{style}</style><h1>Seed {seed} 报告</h1>',
            '<p>'+html.escape(notes)+'</p><pre>'+html.escape(pretty(summary))+'</pre>']
        selection=trial/'visual-task/target-selection.png'
        if selection.exists():shutil.copy2(selection,folder/selection.name);parts.append('<img src="target-selection.png" alt="初始目标A与区域B">')
        video_checks=[]
        video_mode=report.get('video_mode',batch['configuration'].get('video_mode','wallclock'))
        for camera in ('fixed','wrist'):
            suffix='motion-simtime' if video_mode=='motion_only' else 'wallclock'
            src=(Path(video_root)/trial.name if video_root else trial/'simulator/videos')/f'{camera}-{suffix}.mp4'
            if not src.exists():
                text.append(f'{camera}录像缺失，未标为验证通过。');continue
            timeline=read(src.with_suffix('.timeline.json'),{})
            info=json.loads(subprocess.check_output([str(ffprobe),'-v','error','-show_streams','-show_format','-of','json',str(src)]))
            stream=next(s for s in info['streams'] if s['codec_type']=='video');duration=float(info['format']['duration'])
            if stream['codec_name']!='hevc' or [stream['width'],stream['height']]!=[1280,960]:raise ValueError('Video codec/size mismatch')
            if abs(duration-timeline['duration_seconds'])>.15:raise ValueError('Video declared timeline duration mismatch')
            subprocess.run([str(ffmpeg),'-v','error','-xerror','-i',str(src),'-fps_mode','passthrough','-enc_time_base','1:1000','-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            name=f'seed-{seed}-{camera}.mp4';dest=folder/name;shutil.copy2(src,dest)
            evidence={'camera':camera,'codec':'hevc','size':[1280,960],'duration_s':duration,'video_mode':video_mode,'time_basis':timeline.get('time_basis'),'decode_check':'passed','sha256':sha(dest)}
            video_checks.append(evidence);parts.append(f'<section><h2>{camera} 相机</h2><video controls preload="metadata" src="{name}"></video></section>')
            uploads.append({'path':str(dest),'name':name_prefix+'-'+name,'mime_type':'video/mp4','sha256':evidence['sha256'],'bytes':dest.stat().st_size})
        video_note=('H265/MP4仅拼接机械动作片段，省略CLI及片段间等待；片段内按simulation_seconds一倍速播放。底栏保留原始项目/仿真采集时间，剪接处会跳时。' if video_mode=='motion_only' else 'H265/MP4覆盖项目墙钟，等待时延长末帧。')
        video_note+='默认decision_step无动作时暂停物理；RGB JPEG75，完整float32深度为无损NPZ另存。视频不包含深度。'
        parts.append('<p>'+video_note+'</p>');text.append(video_note)
        for row in rounds:
            title=f"第 {row.get('turn')} 轮 · {row.get('decision',{}).get('phase',row.get('decision',{}).get('kind','unknown'))}"
            text.append(title);parts.append('<section><h2>'+html.escape(title)+'</h2>')
            for key,label in fields:
                value=(row.get('round_report') or {}).get(key,'未提供')
                text.extend([label,pretty(value)]);parts.append('<h3>'+label+'</h3><pre>'+html.escape(pretty(value))+'</pre>')
            feedback=row.get('execution_feedback',{})
            for label,val in [('执行反馈',{k:v for k,v in feedback.items() if k not in ('stdout','stderr','events')}),('调用耗时',row.get('call_timing')),('本轮token',row.get('usage'))]:
                text.extend([label,pretty(val)]);parts.append('<h3>'+label+'</h3><pre>'+html.escape(pretty(val))+'</pre>')
            parts.append('</section>')
        text.extend(['视频验证',pretty(video_checks)])
        (folder/f'seed-{seed}-report.html').write_text(''.join(parts))
        txt=folder/f'seed-{seed}-report.txt';txt.write_text('\n\n'.join(text))
        for camera in ('fixed','wrist'):
            (folder/f'seed-{seed}-{camera}.txt').write_text(txt.read_text())
        (folder/'summary.json').write_text(pretty(summary));(folder/'video-verification.json').write_text(pretty(video_checks))
        for p in (trial/'trial_report.json',trial/'token_usage.json',trial/'call_timings.json',trial/'project_timeline.json',control/'episode_trace.json',control/'checklist_report.json'):
            if p.exists():shutil.copy2(p,folder/p.name)
        if (control/'round_reports').exists():shutil.copytree(control/'round_reports',folder/'round_reports',dirs_exist_ok=True)
        archive=output/f'seed-{seed}-report-and-videos.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(folder.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(output))
        for p,mime in [(txt,'text/plain'),(archive,'application/zip')]:
            uploads.append({'path':str(p),'name':name_prefix+'-'+p.name,'mime_type':mime,'sha256':sha(p),'bytes':p.stat().st_size})
        summaries.append(summary)
    manifest={'batch':str(root),'seeds':batch['configuration']['seeds'],'uploads':uploads,'summary':summaries,
              'complete_videos':sum(x['mime_type']=='video/mp4' for x in uploads)==2*len(summaries)}
    temp=output/'manifest.tmp';temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2));temp.replace(output/'manifest.json')
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();r=package(a.root)
    print(json.dumps({'manifest':str(Path(a.root)/'delivery/manifest.json'),'files':len(r['uploads']),'complete_videos':r['complete_videos']}))
