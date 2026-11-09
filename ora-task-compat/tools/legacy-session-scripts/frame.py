# usage: frame.py <timeline.json> <outdir> <tag> <round|last> [toolidx] [first|last] [cam]
import json,sys,subprocess,os
TL='/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108/timelines/'
FF='/srv/zrh/.tools/cuda128/bin/ffmpeg'
d=json.load(open(TL+sys.argv[1])); out=sys.argv[2]; tag=sys.argv[3]; rnd=sys.argv[4]
which=sys.argv[6] if len(sys.argv)>6 else 'last'; cam=sys.argv[7] if len(sys.argv)>7 else 'head'
vd=d['review_video_dir']; m=json.load(open(vd+'/video-time-map.json'))['mapping']
if rnd=='last': fr=m[-1]['frame']
else:
    t=[x for x in d['rounds'][int(rnd)]['tools'] if 'action_id' in x][int(sys.argv[5])]
    fs=[x['frame'] for x in m if x.get('action_id')==t['action_id']]
    if not fs: print('noframes'); sys.exit()
    fr=fs[-1] if which=='last' else fs[0]
durs=[float(l.split()[1]) for l in open(vd+'/head.ffconcat') if l.startswith('duration')]
cum=[0.0]
for x in durs: cum.append(cum[-1]+x)
ts=min(cum[fr], cum[-1]-0.05)
os.makedirs(out,exist_ok=True)
p=f"{out}/{d['config']}__s{d['seed']}__{tag}_{cam}.jpg"
subprocess.run([FF,'-v','error','-y','-ss',f"{ts:.3f}",'-i',f"{vd}/{cam}-motion-only.mp4",'-frames:v','1','-vf','scale=640:-1','-q:v','4',p])
print(p,fr)
