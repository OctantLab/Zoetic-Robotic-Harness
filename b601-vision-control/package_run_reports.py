"""Package completed dual trials without altering controller evidence."""
import json,html,shutil,subprocess,hashlib,zipfile
from pathlib import Path
from collections import Counter
from audit import AuditLog
ROOT=Path(__file__).resolve().parents[2]
source=Path(json.loads((ROOT/'.runtime-connections/latest-b601-parallel.json').read_text())['output'])
out=ROOT/'work/b601-vision-control/reports-harness-v2-20261026';out.mkdir(exist_ok=True)
probe=ROOT/'.tools/cuda128/bin/ffprobe';ffmpeg=probe.with_name('ffmpeg')
esc=lambda s:html.escape(str(s))
pretty=lambda v: json.dumps(v,ensure_ascii=False,indent=2) if not isinstance(v,str) else v
style='body{font:16px/1.65 system-ui,sans-serif;max-width:1000px;margin:36px auto;padding:0 22px;color:#233044}h1,h2{line-height:1.3}section,details{border:1px solid #dce3eb;border-radius:10px;padding:18px;margin:18px 0}summary{cursor:pointer;font-weight:650}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6fa;padding:14px}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}table{border-collapse:collapse;width:100%}video,img{width:100%;max-width:960px}a{color:#1657aa}'
fields=[('observations','观察事实及证据'),('judgment_summary','判断摘要'),('uncertainties','不确定之处'),('information_needed','所需信息'),('next_action','下一动作与目的'),('verification_criteria','验证标准'),('previous_result','上一轮结果判断')]
all_summaries=[]
for seed in (2601,2602):
 trial=source/f'seed-{seed}'; controller=trial/'controller';folder=out/f'seed-{seed}';folder.mkdir(exist_ok=True)
 read=lambda p:json.loads(p.read_text())
 report=read(trial/'trial_report.json');check=read(controller/'checklist_report.json');rows=[read(p) for p in sorted((controller/'round_reports').glob('*.json'))]
 for name in ('trial_report.json','project_timeline.json') :shutil.copy2(trial/name,folder/name)
 for name in ('episode_trace.json','checklist_report.json','token_usage.json','run_status.json'):shutil.copy2(controller/name,folder/name)
 shutil.copytree(controller/'round_reports',folder/'round_reports',dirs_exist_ok=True)
 shutil.copy2(trial/'visual-task/target-selection.png',folder/'target-selection.png')
 audit={'controller':AuditLog(controller/'audit').verify(),'native':[{'session':p.name,**AuditLog(p).verify()} for p in sorted((controller/'native-audit').iterdir()) if p.is_dir()]}
 videos=[]
 for camera in ('fixed','wrist'):
  src=trial/f'simulator/videos/{camera}-wallclock.mp4';dest=folder/f'seed-{seed}-{camera}.mp4';shutil.copy2(src,dest)
  info=json.loads(subprocess.check_output([str(probe),'-v','error','-show_streams','-show_format','-of','json',str(dest)]))
  stream=next(s for s in info['streams'] if s['codec_type']=='video');duration=float(info['format']['duration'])
  timeline=read(src.with_suffix('.timeline.json'))
  assert stream['codec_name']=='hevc' and (stream['width'],stream['height'])==(1280,960)
  assert abs(duration-timeline['duration_seconds'])<.1
  subprocess.run([str(ffmpeg),'-v','error','-xerror','-i',str(dest),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
  videos.append({'file':dest.name,'camera':camera,'codec':'hevc','container':'mp4','resolution':[1280,960],'duration_s':duration,'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'decode_check':'passed','timeline':timeline})
 outcome=('未通过抓放验收。第22轮模型主动停止：多种搜索后仍无法确认指定瓶A的位置和身份。瓶子是否掉落尚未证实。' if seed==2601 else '未通过抓放验收。第29轮模型返回时已超过预算，该轮动作未执行；此前试抬后未能可靠定位指定瓶A。不能确认抓起或放置成功。')
 usage=report['tokens']; totals=usage['known_totals']
 summary={'seed':seed,'outcome':outcome,'model':report['model'],'effort':report['reasoning_effort'],'started_at':report['started_at'],'ended_at':report['ended_at'],'round_reports':len(rows),'decisions_processed':report['completed_decisions'],'report_contract_passed':sum(r.get('report_valid') is True for r in rows),'project_duration_s':report['duration_seconds'],'termination':report['run_status'],'phase_counts':dict(Counter(r.get('decision',{}).get('phase',r.get('decision',{}).get('kind','unknown')) for r in rows)),'feedback_counts':dict(Counter(r.get('execution_feedback',{}).get('status','unknown') for r in rows)),'tokens':totals,'token_completeness':usage['complete_by_field'],'upstream_requests':usage.get('requests_attempted'),'unknown_usage_requests':sum(r.get('total_tokens') is None for r in usage['requests']),'score':{'earned':check['earned_points'],'maximum':check['maximum_points'],'status':check['status']},'process_exit':{'controller':report['controller_returncode'],'sensors':report['sensor_supervisor_returncode']}}
 (folder/'summary.json').write_text(pretty(summary));(folder/'verification.json').write_text(pretty({'audit':audit,'videos':videos}))
 title=f'CLI seed {seed} 最终报告与逐轮复盘'
 parts=[f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{style}</style><body><h1>{title}</h1>',f'<section><h2>最终结果</h2><p>{esc(outcome)}</p><pre>{esc(pretty(summary))}</pre><p>评分0/100表示清单尚未得到完整证据评估，不代表没有执行动作。结构验证通过只说明报告字段与引用合法，不保证模型判断正确。命令completed也不等于抓放成功。</p></section>']
 text=[title,'',outcome,pretty(summary)]
 notes='目标A由本次顶部首帧在左侧平台上选定，目标B为右侧平台指定空区。两路1280×960 RGB JPEG质量75，完整米制深度另存；机器人自身厂家资料可用，禁止环境建模和其他运行记忆。无独立相机外参。以下为模型当时实际输出的观察与决策摘要，不是隐藏思维链。缓存输入已包含在输入token中，推理token已包含在输出中。缺失token标未知，已知总量仅是下限。'
 parts += [f'<p>{esc(notes)}</p><h2>初始目标</h2><img src="target-selection.png" alt="本次顶部图像目标A与区域B"><h2>全流程视频</h2>'];text.append(notes)
 for v in videos:
  label='顶部' if v['camera']=='fixed' else '腕部'
  parts.append(f'<section><h3>{label} RGB · {v["duration_s"]:.3f} 秒</h3><video controls preload="metadata" src="{v["file"]}"></video><p><a href="{v["file"]}" download>下载 H.265 MP4</a></p></section>')
 parts.append('<p>视频按项目墙钟，模型等待期间延长上一帧，不连续存截图。底栏显示该帧采集时的项目/仿真时间，冻结段不是新观测。首帧之前显示启动提示。预算从控制阶段计算，在途模型调用不限时，因此总视频可能超过1小时。视频包含RGB，不包含原始深度。</p>')
 parts.append('<h2>验收清单</h2><pre>'+esc(pretty(check))+'</pre><h2>逐轮复盘</h2>')
 for row in rows:
  n=row['turn'];decision=row.get('decision',{});feedback=row.get('execution_feedback',{});phase=decision.get('phase',decision.get('kind','unknown'))
  heading=f'第 {n} 轮 · {phase} · {feedback.get("status","unknown")}'
  parts.append('<details><summary>'+esc(heading)+'</summary>');text+=['',heading]
  for key,label in fields:
   value=row.get('round_report',{}).get(key,'未提供');parts.append(f'<h3>{label}</h3><pre>{esc(pretty(value))}</pre>');text += [label,pretty(value)]
  compact={k:v for k,v in feedback.items() if k not in ('stdout','stderr','events')}
  for label,val in [('实际执行反馈',compact),('调用耗时',row.get('call_timing')),('本轮用量',row.get('usage',{}).get('known_totals'))]:
   parts.append(f'<h3>{label}</h3><pre>{esc(pretty(val))}</pre>');text +=[label,pretty(val)]
  parts.append(f'<p><a href="round_reports/round-{n:03d}.json">完整本轮JSON：动作代码、stdout及工具反馈</a></p></details>')
 parts += ['<h2>调用时间与审计验证</h2><pre>'+esc(pretty(report['call_timings']))+'</pre><p><a href="verification.json">视频解码、时长及审计链验证</a> · <a href="trial_report.json">原始最终报告</a> · <a href="token_usage.json">逐请求token</a></p></body></html>']
 (folder/f'seed-{seed}-report.html').write_text(''.join(parts));(folder/f'seed-{seed}-report.txt').write_text('\n\n'.join(text))
 with zipfile.ZipFile(out/f'seed-{seed}-report-and-videos.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
  for f in sorted(folder.rglob('*')):
   if f.is_file():z.write(f,f.relative_to(out))
 all_summaries.append(summary)
 print(seed,'complete',videos[0]['duration_s'],totals['total_tokens'],flush=True)
(out/'summary.json').write_text(pretty(all_summaries))
(out/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>'+style+'</style><h1>两组独立CLI实验报告</h1>'+''.join(f'<section><h2>Seed {s["seed"]}</h2><p>{esc(s["outcome"])}</p><a href="seed-{s["seed"]}/seed-{s["seed"]}-report.html">报告与双相机视频</a> · <a href="seed-{s["seed"]}-report-and-videos.zip">完整下载包</a></section>' for s in all_summaries))
