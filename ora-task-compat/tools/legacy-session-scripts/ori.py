import json,gzip,sys,glob,numpy as np
run=sys.argv[1]; lab=sys.argv[2]
f=glob.glob('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/*/'+run+'/private-physics.jsonl.gz')[0]
last=None;out=[]
for line in gzip.open(f,'rt'):
    r=json.loads(line); a=r.get('action_id')
    for b in r['blocks']:
        if b['label']==lab:
            w,x,y,z=b['orientation_wxyz']; zup=1-2*(x*x+y*y)
            s=(a[-6:] if a else None, round(zup,2), tuple(round(v,3) for v in b['position_m']))
            if last is None or last[0]!=s[0]: out.append(s)
            else: out[-1]=s
            last=s
for s in out: print(s)
