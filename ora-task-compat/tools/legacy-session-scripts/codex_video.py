"""Codex-format review video (1280x960, 56 px time bar, libx265, 1x simulation time) at CRF 18 (Codex CRF 24 relaxed)."""
import json,os,subprocess,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
FF='/srv/zrh/.tools/cuda128/bin/ffmpeg';FP=FF.replace('ffmpeg','ffprobe')
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
W,H,BAR=1280,960,56
def compose(job):
    src,dst,text,crop=job if len(job)==4 else (*job,None)
    if os.path.exists(dst):
        try:
            Image.open(dst).verify();return
        except Exception:pass
    im=Image.open(src).convert('RGB')
    if crop:im=im.crop((0,0,im.width,crop))
    s=min(W/im.width,(H-BAR)/im.height)
    im=im.resize((round(im.width*s),round(im.height*s)),Image.LANCZOS)
    out=Image.new('RGB',(W,H));out.paste(im,((W-im.width)//2,0))
    ImageDraw.Draw(out).text((18,H-BAR+14),text,fill='white',font=ImageFont.truetype(FONT,22))
    tmp=dst+'.tmp.jpg';out.save(tmp,quality=95);os.replace(tmp,dst)
def bitrate(p):return float(json.loads(subprocess.run([FP,'-v','error','-show_entries','format=bit_rate,duration','-of','json',str(p)],capture_output=True,text=True).stdout)['format']['bit_rate'])
def run(run):
    run=Path(run).resolve();cap=run/'execution-capture';out=run/'review-video';fr=out/'frames';fr.mkdir(parents=True,exist_ok=True)
    if not (cap/'timeline.jsonl').exists():
        # Recorder motion-frames (640x536 with a native 56 px bar): normalise to the same row schema.
        cap=run;rows=[]
        for l in open(run/'motion-timeline.jsonl'):
            r=json.loads(l)
            rows.append({'phase':'control','sim_time_s':r['simulation_seconds'],'action_id':r['action_id'],'frame_index':r['index'],
                         'captured_unix_s':r['project_wall_seconds'],'images':{c:{'path':p} for c,p in r['paths'].items()},'_crop':480})
    else:
        rows=[json.loads(l) for l in open(cap/'timeline.jsonl')];rows=[r for r in rows if r.get('phase')=='control' and r.get('sim_time_s') is not None]
    t0=0. if rows and rows[0].get('_crop') else None
    for name,key in (('launch-status.json','started'),('status.json','started_unix')):
        if t0 is not None:break
        try:t0=json.loads((run/name).read_text()).get(key)
        except FileNotFoundError:pass
    t0=rows[0]['captured_unix_s'] if t0 is None else t0
    jobs=[];mapping=[]
    for i,r in enumerate(rows):
        nxt=rows[i+1] if i+1<len(rows) else None
        d=(nxt['sim_time_s']-r['sim_time_s']) if nxt is not None and nxt['action_id']==r['action_id'] else .1
        r['_d']=min(max(d,.004),.5)
        for cam in ('head','left_wrist','right_wrist'):
            jobs.append((str(cap/r['images'][cam]['path']),str(fr/f'{cam}-{i:06d}.jpg'),
                f"{cam} | project {r['captured_unix_s']-t0:.3f}s | sim {r['sim_time_s']:.3f}s | frame {r['frame_index']}",r.get('_crop')))
        mapping.append({'frame':i,'source_frame_index':r['frame_index'],'action_id':r['action_id'],'sim_time_s':r['sim_time_s'],'project_s':round(r['captured_unix_s']-t0,3)})
    with ProcessPoolExecutor(14) as ex:list(ex.map(compose,jobs,chunksize=64))
    report={'format':'Codex review standard: 1280x960, 56 px bottom time bar, HEVC libx265, motion_only at 1x simulation time','videos':[]}
    for cam in ('head','left_wrist','right_wrist'):
        concat=out/f'{cam}.ffconcat'
        with concat.open('w') as f:
            f.write('ffconcat version 1.0\n')
            for i,r in enumerate(rows):f.write(f"file '{fr}/{cam}-{i:06d}.jpg'\nduration {r['_d']:.6f}\n")
            f.write(f"file '{fr}/{cam}-{len(rows)-1:06d}.jpg'\n")
        base=['-safe','0','-f','concat','-i',str(concat),'-vf','fps=25','-fps_mode','cfr','-c:v','libx265','-preset','fast','-tag:v','hvc1','-video_track_timescale','250000','-pix_fmt','yuv420p']
        # Codex delivery used CRF 24; compression relaxed one step (CRF -6 ~ 2x bitrate) per user.
        final=out/f'{cam}-motion-only.mp4'
        subprocess.run([FF,'-v','error','-y',*base,'-crf','18','-x265-params','log-level=error',str(final)],check=True)
        dec=subprocess.run([FF,'-v','error','-i',str(final),'-f','null','-'],capture_output=True,text=True)
        report['videos'].append({'camera':cam,'file':final.name,'crf':18,'fps':25,'codex_reference_crf':24,
            'bitrate_bps':int(bitrate(final)),'fully_decoded':dec.returncode==0 and not dec.stderr.strip()})
    (out/'video-time-map.json').write_text(json.dumps({'mapping':mapping,'between_actions_s':.1},indent=0))
    (out/'video-report.json').write_text(json.dumps(report,indent=1));print(run.name,json.dumps(report['videos']))
if __name__=="__main__":
    for r in sys.argv[1:]:run(r)
