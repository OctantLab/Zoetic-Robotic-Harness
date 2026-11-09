import json,sys,glob
B={'L':(-0.15,-0.17),'M':(0.0,-0.17),'Bl':(0.15,-0.17)}
for f in sorted(glob.glob('*press_by_number*')):
    d=json.load(open(f)); print('=====',f)
    seq=[]
    for r in d['rounds']:
        for t in r.get('tools',[]):
            if t['tool'] in('move_pose','move_relative','move_joints','recover_pose','press','push') or 'status' in t:
                a=t.get('args',{})
                for arm in ('left','right'):
                    if isinstance(a.get(arm),dict) and 'position_m' in a[arm]:
                        p=a[arm]['position_m']; mode=a[arm].get('position_mode')
                        near=[k for k,(x,y) in B.items() if abs(p[0]-x)<0.03 and abs(p[1]-y)<0.03]
                        seq.append((r['round'],t['tool'],arm,mode,[round(v,3) for v in p],near,t.get('status'),t.get('action_id','')[7:15]))
                if t['tool'] not in('move_pose',) and 'status' in t:
                    seq.append((r['round'],t['tool'],json.dumps(a)[:80],t.get('status'),t.get('failure'),t.get('action_id','')[7:15]))
    for s in seq: print(s)
