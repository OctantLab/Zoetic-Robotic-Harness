"""Host-only report and motion-only HEVC delivery; never feeds data to policy."""
import argparse,json,hashlib,subprocess,sys,time,os
from pathlib import Path

def read(p):return json.loads(p.read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--wait',action='store_true');a=p.parse_args();run=a.run.resolve();job=run.parent.parent;out=job/'delivery';out.mkdir(exist_ok=True)
 while not (run/'result.json').is_file():
  if not a.wait:raise SystemExit('Run is not finished')
  time.sleep(10)
 # Let original supervisor finish its read-only metrics/seal before reading the report.
 for _ in range(30):
  if (run/'seal.json').exists():break
  time.sleep(2)
 ora=Path(__file__).resolve().parents[2]/'ORA'
 tools=ora.parent/'.tools/cuda128/bin'
 ffmpeg=str(tools/'ffmpeg');ffprobe=str(tools/'ffprobe')
 subprocess.run([str(ora/'.venv/bin/python'),'-m','ora.orchestrator.run_report',str(run),'--json',str(out/'official-report.json')],cwd=ora,check=True,stdout=subprocess.DEVNULL)
 result=read(run/'result.json');status=read(run/'status.json');model=read(job/'operator-request.json')['model']
 root=Path(__file__).resolve().parent;session='ora:'+run.name+':native';audit=root/'private/audit/chat'/hashlib.sha256(session.encode()).hexdigest()
 summaries=[]
 for f in audit.glob('*/result.json'):
  d=read(f);timing=read(f.parent/'timing-usage.json');m=d['choices'][0]['message']
  summaries.append({'started_unix':timing['started_unix'],'elapsed_seconds':timing['elapsed_seconds'],'summary':m.get('content'),'tool_calls':m.get('tool_calls',[]),'usage':d.get('usage')})
 summaries.sort(key=lambda x:x['started_unix']);(out/'public-step-reports.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2)+'\n')
 captures=list(run.rglob('execution-capture/timeline.jsonl'))
 videos=[]
 if captures:
  timeline=captures[0];records=[json.loads(s) for s in timeline.read_text().splitlines() if s.strip()];groups={}
  for r in records:
   if r.get('action_id') is not None:groups.setdefault((r.get('round_index'),r['action_id']),[]).append(r)
  segments=[];parts=[];cursor=0.
  for (rnd,act),items in groups.items():
   start=cursor
   for left,right in zip(items,items[1:]):
    dt=right['sim_time_s']-left['sim_time_s']
    if dt>0:parts.append((left,dt,cursor));cursor+=dt
   if cursor>start:segments.append({'round':rnd,'action_id':act,'video_start_s':start,'video_end_s':cursor,'sim_start_s':items[0]['sim_time_s'],'sim_end_s':items[-1]['sim_time_s'],'action_end_recorded':items[-1]['phase']=='action_end'})
  mapping={'mode':'motion_only','clock':'simulation_seconds','speed':1,'expected_duration_seconds':cursor,'segments':segments,'source_timeline':str(timeline),'no_motion':not bool(parts)}
  (out/'video-time-map.json').write_text(json.dumps(mapping,indent=2)+'\n')
  if parts:
   from PIL import Image,ImageDraw,ImageFont
   frames=out/'rendered-frames';frames.mkdir(exist_ok=True);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
   project_start=read(run/'launch.json').get('created_unix_s',records[0]['captured_unix_s'])
   for camera in ('head','left_wrist','right_wrist'):
    target=out/(camera+'-motion-h265.mp4')
    if target.exists():continue
    lines=[]
    for i,(r,dt,vtime) in enumerate(parts):
     source=(timeline.parent/r['images'][camera]['path']).resolve();image=Image.open(source).convert('RGB');image.thumbnail((1280,904))
     # Resize source to fill the available image area with its aspect ratio preserved.
     factor=min(1280/image.width,904/image.height);image=image.resize((round(image.width*factor),round(image.height*factor)))
     canvas=Image.new('RGB',(1280,960));canvas.paste(image,((1280-image.width)//2,(904-image.height)//2));draw=ImageDraw.Draw(canvas)
     draw.text((18,918),f'{camera} | project {r["captured_unix_s"]-project_start:.3f}s | sim {r["sim_time_s"]:.3f}s | frame {r["capture_index"]}',font=font,fill='white')
     name=frames/f'{camera}-{i:06d}.jpg';canvas.save(name,quality=75)
     lines.extend(["file '"+str(name).replace("'","'\\''")+"'",f'duration {dt:.9f}'])
    lines.append(lines[-2]);playlist=out/(camera+'.ffconcat');playlist.write_text('ffconcat version 1.0\n'+'\n'.join(lines)+'\n')
    temporary=out/(camera+'.encoding.mp4');log=out/(camera+'-encode.log')
    with log.open('w') as f:subprocess.run([ffmpeg,'-nostdin','-v','warning','-n','-f','concat','-safe','0','-i',str(playlist),'-t',f'{cursor:.9f}','-vf','fps=25','-c:v','libx265','-preset','fast','-crf','25','-x265-params','log-level=error:pools=2','-tag:v','hvc1','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)],check=True,stdout=f,stderr=f)
    probe=json.loads(subprocess.check_output([ffprobe,'-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height:format=duration','-of','json',str(temporary)]));stream=probe['streams'][0]
    assert stream['codec_name']=='hevc' and stream['width']==1280 and stream['height']==960
    assert abs(float(probe['format']['duration'])-cursor)<.15
    subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(temporary),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    temporary.rename(target);videos.append({'path':str(target),'probe':probe,'complete_decode':True})
 else: (out/'video-time-map.json').write_text(json.dumps({'no_motion':True,'reason':'No execution capture timeline available'}))
 report={'run_id':run.name,'task':'general_pickup','backend':'actual Codex CLI via isolated JSON-envelope adapter','model':model,'effort':'high','status':status,'result':result,'public_model_steps':len(summaries),'videos':videos,'private_contact_analysis':'not available; live collector not integrated','claim':'Official task result is distinct from independent visual grasp verification; no claim of zero penetration'}
 (out/'delivery-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 (out/'REPORT.txt').write_text(f'general_pickup / Codex CLI / {model} high\n\n'+json.dumps(status,ensure_ascii=False,indent=2)+'\n\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n\n逐步公开观察与决策见 public-step-reports.json；耗时和tokens见official-report.json。\n视频仅含动作，仿真时间1倍速，H265/MP4。原始相机640×480不变，审阅视频派生为1280×960并加时间栏。\n本轮未接入逐物理步私有接触采集，不能证明不存在穿模。\n')
 print(json.dumps({'delivery':str(out),'status':'complete'}),flush=True)
if __name__=='__main__':main()
