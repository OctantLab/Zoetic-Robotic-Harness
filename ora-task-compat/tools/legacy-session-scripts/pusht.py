import json,gzip,glob,os,sys,numpy as np,math
D='/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108/timelines'
L='/srv/zrh/ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0'
def yaw(q):
    w,x,y,z=q; return math.degrees(math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))
def tilt(q):
    w,x,y,z=q; return math.degrees(math.acos(max(-1,min(1,1-2*(x*x+y*y)))))
def wrap(a): return (a+180)%360-180
def analyze(f):
    d=json.load(open(f)); seed=d['seed']
    lay=json.load(open(f'{L}/push_T_{seed}.json'))
    pad=lay['Geometry']['t_cushion'][0]; pp=np.array(pad['default_pos'][:2]); py=yaw(pad['default_ori'])
    run=os.path.dirname(d['review_video_dir'])
    recs=[json.loads(l) for l in gzip.open(run+'/private-physics.jsonl.gz','rt')]
    per=[]
    for r in recs:
        t=[b for b in r['blocks'] if b['label']=='t'][0]
        p=np.array(t['position_m']); q=t['orientation_wxyz']
        per.append((r['action_id'],r['step'],np.linalg.norm(p[:2]-pp)*1000,wrap(yaw(q)-py),p[2],tilt(q)))
    return d,pp,py,per
if __name__=='__main__':
    for f in sorted(glob.glob(D+'/*push_T*')):
        d,pp,py,per=analyze(f)
        e0=per[0];e1=per[-1]
        best=min(per,key=lambda x:x[2])
        ee=d['objects_final_m']['t']
        print(os.path.basename(f),'pad',np.round(pp,3),round(py,1),'init %.0fmm %.1fdeg'%(e0[2],e0[3]),'final %.0fmm %.1fdeg z%.3f tilt%.1f'%(e1[2],e1[3],e1[4],e1[5]),'best %.0fmm %.1f'%(best[2],best[3]),'maxtilt %.1f'%max(x[5] for x in per),'nrec',len(per), 'tl final',ee)
