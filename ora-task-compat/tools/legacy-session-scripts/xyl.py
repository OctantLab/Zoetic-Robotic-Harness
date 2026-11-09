import json,gzip,glob,os,sys,numpy as np
D='/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108/timelines'
L='/srv/zrh/ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0'
def qrot(q,v):
    w,x,y,z=q; R=np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]]); return R@np.asarray(v)
bars=[]  # x range, y range in xylophone local
meta=json.load(open('/srv/zrh/ora-runtime/robodojo-runtime/assets/Assets/Object/RoboDojo/Geometry/xylophone/00000/metadata.json'))['passive']['functional']
for i in range(8):
    f=np.array(meta[f'bbox_{i}']['frame'])[:,:3]; bars.append((f[:,0].min(),f[:,0].max(),f[:,1].min(),f[:,1].max()))
def analyze(f, verbose=False):
    d=json.load(open(f)); seed=d['seed']
    lay=json.load(open(f'{L}/play_Xylophone_{seed}.json'))
    xo=lay['Geometry']['xylophone'][0]; xp=np.array(xo['default_pos']); xq=np.array(xo['default_ori'])
    xqi=xq*np.array([1,-1,-1,-1])
    run=os.path.dirname(d['review_video_dir'])
    recs=[json.loads(l) for l in gzip.open(run+'/private-physics.jsonl.gz','rt')]
    out=[]
    for r in recs:
        b={x['label']:x for x in r['blocks']}
        m=b['mallet']; p=np.array(m['position_m']); q=np.array(m['orientation_wxyz'])
        head=p; beat=p+qrot(q,[0,-0.001,-0.01])
        hl=qrot(xqi,head-xp); bl=qrot(xqi,beat-xp)
        bar=-1
        for i,(x0,x1,y0,y1) in enumerate(bars):
            if x0-0.002<=hl[0]<=x1+0.002 and y0<=hl[1]<=y1: bar=i
        bbar=-1
        for i,(x0,x1,y0,y1) in enumerate(bars):
            if x0<=bl[0]<=x1 and y0<=bl[1]<=y1: bbar=i
        ee={k:np.array(v['pose_xyz_xyzw'][:3]) for k,v in r['robot']['end_effectors'].items()}
        out.append(dict(step=r['step'],aid=r['action_id'],head=hl,beat=bl,bar=bar,bbar=bbar,z=p[2],dee={k:np.linalg.norm(v-p) for k,v in ee.items()},grip={k:v['gripper'] for k,v in r['robot']['end_effectors'].items()}))
    return d,out
if __name__=='__main__':
    f=sys.argv[1]; d,out=analyze(f)
    aids=[]
    for o in out:
        if not aids or aids[-1]!=o['aid']: aids.append(o['aid'])
    for a in aids:
        oo=[o for o in out if o['aid']==a]
        zs=np.array([o['z'] for o in oo]); hz=np.array([o['head'][2] for o in oo])
        bset=sorted(set(o['bar'] for o in oo if o['bar']>=0 and o['head'][2]<0.045))
        print(a[7:15],len(oo),'malletz %.3f-%.3f end %.3f'%(zs.min(),zs.max(),zs[-1]),'headzloc min %.3f'%hz.min(),'bars<45mm',bset,'dEE L %.3f R %.3f'%(oo[-1]['dee']['left'],oo[-1]['dee']['right']),'grip L%.2f R%.2f'%(oo[-1]['grip']['left'],oo[-1]['grip']['right']),'headloc end',np.round(oo[-1]['head'],3))
