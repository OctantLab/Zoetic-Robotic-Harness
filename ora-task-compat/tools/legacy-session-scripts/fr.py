# usage: fr.py timeline.json outdir cam spec...   spec: frame number, 'last', or action_id prefix ':first'/':last' / 'end'
import json,sys,subprocess,os
FF='/srv/zrh/.tools/cuda128/bin/ffmpeg'
d=json.load(open(sys.argv[1])); v=d['review_video_dir']; out=sys.argv[2]; cam=sys.argv[3]
os.makedirs(out,exist_ok=True)
m=json.load(open(v+'/video-time-map.json'))['mapping']
tag=f"{d['config']}_{d['seed']}"
import re
def starts(cam):
    L=open(f"{v}/{cam}.ffconcat").read().split('\n'); st={}; t=0.0; idx=None
    for l in L:
        mm=re.search(r"-(\d+)\.jpg'",l)
        if mm: idx=int(mm.group(1)); st[idx]=t
        elif l.startswith('duration') and idx is not None: t+=float(l.split()[1])
    return st
ST=starts(cam)
for spec in sys.argv[4:]:
    if spec=='last': fr=m[-1]['frame']
    elif ':' in spec:
        aid,w=spec.split(':'); fs=[x['frame'] for x in m if x['action_id'] and x['action_id'].startswith('action-'+aid)]
        if not fs: print('noaction',spec); continue
        fr=fs[0] if w=='first' else fs[-1]
    else: fr=int(spec)
    o=f"{out}/{tag}_{cam}_f{fr}.png"
    sfi=[x['source_frame_index'] for x in m if x['frame']==fr][0]; t=ST[sfi]
    seek=['-sseof','-0.06'] if spec=='last' else ['-ss',str(t+0.001)]
    subprocess.run([FF,'-v','error','-y',*seek,'-i',f"{v}/{cam}-motion-only.mp4",'-frames:v','1','-vf',os.environ.get('VF','scale=640:-1'),o])
    print(o)
