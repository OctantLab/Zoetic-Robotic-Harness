import json,gzip,sys,glob
run=sys.argv[1]
f=glob.glob('/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/*/'+run+'/private-physics.jsonl.gz')[0]
acts=[];cur=None
for line in gzip.open(f,'rt'):
    r=json.loads(line); a=r.get('action_id')
    pos={b['label']:tuple(round(x,3) for x in b['position_m']) for b in r['blocks']}
    if cur is None or cur[0]!=a:
        cur=[a,pos,pos]; acts.append(cur)
    cur[2]=pos
last=acts[0][1]
for a,s,e in acts:
    ch={k:e[k] for k in e if max(abs(x-y) for x,y in zip(e[k],last[k]))>0.004}
    if ch: print(a[-6:] if a else None, ch)
    last=e
