"""Codex-format review video (1280x960, 56 px time bar, 1x simulation time) at CRF 18 (Codex CRF 24 relaxed).

Codec: H.264 (libx264) by default from v0.4.33 (user 2026-11-15: "视频合成为H264格式"; plays in every browser).
REVIEW_VIDEO_CODEC=hevc gives the HEVC (libx265, hvc1) files of v0.4.32 and earlier."""
import io,json,os,subprocess,sys,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robodojo_generic"))
from motion_chunks import open_frame, recover
_BIN = Path(__file__).resolve().parents[3] / ".tools/cuda128/bin"
FF = str(_BIN / "ffmpeg")
FP = str(_BIN / "ffprobe")
import os as _os
CODECS={'h264':(['-c:v','libx264','-preset','fast'],[],'H.264 libx264'),
        'hevc':(['-c:v','libx265','-preset','fast','-tag:v','hvc1'],['-x265-params','log-level=error'],'HEVC libx265')}
def codec():
    name=_os.environ.get('REVIEW_VIDEO_CODEC','h264').lower()
    if name not in CODECS:raise ValueError('REVIEW_VIDEO_CODEC must be h264 or hevc')
    return name
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
W,H,BAR=1280,960,56
_FONT_CACHE=None
def _font():
    global _FONT_CACHE
    if _FONT_CACHE is None:_FONT_CACHE=ImageFont.truetype(FONT,22)
    return _FONT_CACHE
def _render_frame(src,text,crop=None):
    with open_frame(src) as source, Image.open(source) as raw:
        im=raw.convert('RGB')
    if crop:im=im.crop((0,0,im.width,crop))
    s=min(W/im.width,(H-BAR)/im.height)
    im=im.resize((round(im.width*s),round(im.height*s)),Image.LANCZOS)
    out=Image.new('RGB',(W,H));out.paste(im,((W-im.width)//2,0))
    ImageDraw.Draw(out).text((18,H-BAR+14),text,fill='white',font=_font())
    return out
def compose(job):
    src,dst,text,crop=job if len(job)==4 else (*job,None)
    if os.path.exists(dst):
        try:
            Image.open(dst).verify();return
        except Exception:pass
    out=_render_frame(src,text,crop)
    tmp=dst+'.tmp.jpg';out.save(tmp,quality=95);os.replace(tmp,dst)
def compose_pipe(job):
    src,text,crop,repeats=job
    if repeats<=0:return b'',0
    out=_render_frame(src,text,crop)
    buf=io.BytesIO();out.save(buf,format='JPEG',quality=95)
    return buf.getvalue(),repeats
def frame_repeats(holds):
    """Exact 25 fps CFR frame counts per timeline row without cumulative rounding drift."""
    if not holds:return []
    counts=[];acc=0.0;prev=0
    for d in holds:
        acc+=d;nxt=round(acc*25)
        counts.append(nxt-prev);prev=nxt
    if sum(counts)==0:counts[-1]=1
    return counts
def probe(p):return json.loads(subprocess.run([FP,'-v','error','-show_entries','format=bit_rate,duration','-of','json',str(p)],capture_output=True,text=True).stdout)['format']
def bitrate(p):return float(probe(p)['bit_rate'])
def put(path,text):
    # temporary file + rename: the data container's mount does not shorten a file that is rewritten
    tmp=Path(str(path)+'.tmp');tmp.write_text(text);os.replace(tmp,path)
BETWEEN_ACTIONS_S=.1
def hold_seconds(rows):
    """How long each frame is shown. Inside one action: the simulated time until the next frame, in full (v0.4.21; until
    v0.4.20 this was cut at 0.5 s, so sparsely captured motion played faster than 1x). Between actions, and for the last
    frame: BETWEEN_ACTIONS_S (waiting between actions is left out of a motion_only video)."""
    out=[]
    for i,r in enumerate(rows):
        nxt=rows[i+1] if i+1<len(rows) else None
        same=nxt is not None and nxt['action_id']==r['action_id']
        out.append(max(nxt['sim_time_s']-r['sim_time_s'],.004) if same else BETWEEN_ACTIONS_S)
    return out
def run(run):
    run=Path(run).resolve();cap=run/'execution-capture';out=run/'review-video';out.mkdir(parents=True,exist_ok=True)
    if not (cap/'timeline.jsonl').exists():
        # Recorder motion-frames (640x536 with a native 56 px bar): normalise to the same row schema.
        cap=run;rows=[]
        if any((run/"motion-frames").glob("chunk-*.sqlite")):
            recover(run)
        with open(run/'motion-timeline.jsonl') as tl_file:
            for l in tl_file:
                r=json.loads(l)
                rows.append({'phase':'control','sim_time_s':r['simulation_seconds'],'action_id':r['action_id'],'frame_index':r['index'],
                             'captured_unix_s':r['project_wall_seconds'],'images':{c:{'path':p} for c,p in r['paths'].items()},'_crop':480})
    else:
        with open(cap/'timeline.jsonl') as tl_file:
            rows=[json.loads(l) for l in tl_file]
        rows=[r for r in rows if r.get('phase')=='control' and r.get('sim_time_s') is not None]
    t0=0. if rows and rows[0].get('_crop') else None
    for name,key in (('launch-status.json','started'),('status.json','started_unix')):
        if t0 is not None:break
        try:t0=json.loads((run/name).read_text()).get(key)
        except FileNotFoundError:pass
    t0=rows[0]['captured_unix_s'] if t0 is None else t0
    mapping=[];holds=hold_seconds(rows);repeats=frame_repeats(holds)
    for i,r in enumerate(rows):
        r['_d']=holds[i]
        mapping.append({'frame':i,'source_frame_index':r['frame_index'],'action_id':r['action_id'],'sim_time_s':r['sim_time_s'],'project_s':round(r['captured_unix_s']-t0,3)})
    timeline=sum(holds);inside=sum(h for i,h in enumerate(holds) if i+1<len(rows) and rows[i+1]['action_id']==rows[i]['action_id'])
    kind=codec();encoder,extra,label=CODECS[kind]
    report={'format':f'Codex review standard: 1280x960, 56 px bottom time bar, {label}, motion_only at 1x simulation time','codec':kind,
        'time_rule':'inside an action every frame is shown for the simulated time until the next frame; %.1f s between actions; waiting between actions is left out'%BETWEEN_ACTIONS_S,
        'frames':len(rows),'simulated_seconds_inside_actions':round(inside,3),'timeline_seconds':round(timeline,3),'videos':[]}
    workers=min(8,os.cpu_count() or 4)
    with ThreadPoolExecutor(workers) as ex:
        for cam in ('head','left_wrist','right_wrist'):
            cam_jobs=[(str(cap/r['images'][cam]['path']),
                       f"{cam} | project {r['captured_unix_s']-t0:.3f}s | sim {r['sim_time_s']:.3f}s | frame {r['frame_index']}",
                       r.get('_crop'),repeats[i]) for i,r in enumerate(rows) if repeats[i]>0]
            base=['-f','image2pipe','-framerate','25','-c:v','mjpeg','-i','pipe:0','-vf','fps=25','-fps_mode','cfr',*encoder,'-video_track_timescale','250000','-pix_fmt','yuv420p']
            # Codex delivery used CRF 24; compression relaxed one step (CRF -6 ~ 2x bitrate) per user.
            final=out/f'{cam}-motion-only.mp4'
            tmp_final=out/f'.{cam}-motion-only.{os.getpid()}.tmp.mp4'
            try:
                proc=subprocess.Popen([FF,'-v','error','-y',*base,'-crf','18',*extra,str(tmp_final)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
                err_chunks=[]
                err_thread=threading.Thread(target=lambda p=proc.stderr:err_chunks.append(p.read()) if p else None,daemon=True)
                err_thread.start()
                try:
                    for start in range(0,len(cam_jobs),128):
                        for payload,count in ex.map(compose_pipe,cam_jobs[start:start+128]):
                            for _ in range(count):
                                proc.stdin.write(payload)
                finally:
                    if proc.stdin:proc.stdin.close()
                rc=proc.wait();err_thread.join(timeout=5)
                err=(err_chunks[0] if err_chunks else b'').decode('utf-8',errors='replace')
                if rc!=0:raise subprocess.CalledProcessError(rc,proc.args,stderr=err)
                os.replace(tmp_final,final)
            finally:
                tmp_final.unlink(missing_ok=True)
            dec=subprocess.run([FF,'-v','error','-i',str(final),'-f','null','-'],capture_output=True,text=True)
            seconds=float(probe(final)['duration'])
            # the encoded length must equal the timeline it was built from (a constant-rate video rounds to whole frames)
            report['videos'].append({'camera':cam,'file':final.name,'codec':kind,'crf':18,'fps':25,'codex_reference_crf':24,
                'bitrate_bps':int(bitrate(final)),'fully_decoded':dec.returncode==0 and not dec.stderr.strip(),
                'video_seconds':round(seconds,3),'timeline_seconds':round(timeline,3),
                'duration_matches_timeline':abs(seconds-timeline)<=max(.25,.005*timeline)})
    put(out/'video-time-map.json',json.dumps({'mapping':mapping,'between_actions_s':BETWEEN_ACTIONS_S,'shown_seconds':[round(h,6) for h in holds]},indent=0))
    put(out/'video-report.json',json.dumps(report,indent=1));print(run.name,json.dumps(report['videos']))
if __name__=="__main__":
    for r in sys.argv[1:]:run(r)
