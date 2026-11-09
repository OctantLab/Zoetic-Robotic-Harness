"""Host-only fast motion video: original execution-capture JPEGs, 1x simulation time, NVENC HEVC."""
import json,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
FF='/srv/zrh/.tools/cuda128/bin/ffmpeg'
def build(run):
    run=Path(run).resolve();cap=run/'execution-capture';rows=[json.loads(l) for l in open(cap/'timeline.jsonl')]
    rows=[r for r in rows if r.get('phase')=='control' and r.get('sim_time_s') is not None]
    out=run/'fast-video';out.mkdir(exist_ok=True);jobs=[];mapping=[];t=0.
    for i,r in enumerate(rows):
        nxt=rows[i+1] if i+1<len(rows) else None
        same=nxt is not None and nxt['action_id']==r['action_id']
        d=(nxt['sim_time_s']-r['sim_time_s']) if same else .1
        d=min(max(d,.004),.5)
        mapping.append({'pts_s':round(t,4),'frame_index':r['frame_index'],'action_id':r['action_id'],'sim_time_s':r['sim_time_s'],'captured_unix_s':r['captured_unix_s']});t+=d
        r['_d']=d
    for cam in ('head','left_wrist','right_wrist'):
        concat=out/f'{cam}.ffconcat'
        with concat.open('w') as f:
            f.write('ffconcat version 1.0\n')
            for r in rows:f.write(f"file '{(cap/r['images'][cam]['path']).as_posix()}'\nduration {r['_d']:.4f}\n")
            f.write(f"file '{(cap/rows[-1]['images'][cam]['path']).as_posix()}'\n")
        target=out/f'{cam}-motion-only.mp4'
        jobs.append(([FF,'-v','error','-y','-safe','0','-f','concat','-i',str(concat),'-fps_mode','vfr','-c:v','hevc_nvenc','-preset','p5','-cq','24','-tag:v','hvc1','-pix_fmt','yuv420p',str(target)],target))
    (out/'video-time-map.json').write_text(json.dumps({'mode':'motion_only','timing':'1x simulation_seconds within each action; 0.1 s between actions','codec':'HEVC (NVENC, lossy)','source':'execution-capture original JPEG75 frames','frames':len(rows),'duration_s':round(t,3),'mapping':mapping}))
    return jobs
jobs=[j for r in sys.argv[1:] for j in build(r)]
def run(j):
    subprocess.run(j[0],check=True);p=subprocess.run([FF.replace('ffmpeg','ffprobe'),'-v','error','-show_entries','format=duration:stream=codec_name,width,height','-of','json',str(j[1])],capture_output=True,text=True)
    dec=subprocess.run([FF,'-v','error','-i',str(j[1]),'-f','null','-'],capture_output=True,text=True)
    return str(j[1]),json.loads(p.stdout),dec.returncode==0 and not dec.stderr.strip()
with ThreadPoolExecutor(6) as ex:
    for name,probe,ok in ex.map(run,jobs):print(name.split('stack_blocks_by_language/')[-1],probe['streams'][0]['codec_name'],probe['format']['duration'],'decoded_ok' if ok else 'DECODE_FAIL')
