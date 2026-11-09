import json,gzip,glob,numpy as np
T='/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108/timelines'
G='/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/arrange_largest_number/'
val={1:{'digit_0':1,'digit_1':7,'digit_2':0,'digit_3':3},29:{'digit_0':8,'digit_1':5,'digit_2':3,'digit_3':9}}
pady={1:-0.087,29:-0.073}; padx=[-0.1275,-0.0425,0.0425,0.1275]
def R(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
for f in sorted(glob.glob(T+'/*arrange*.json')):
    d=json.load(open(f)); s=d['seed']
    last=None
    for line in gzip.open(G+d['run']+'/private-physics.jsonl.gz','rt'): last=line
    rec=json.loads(last)
    order=sorted(val[s],key=lambda k:-val[s][k])
    print(d['config'],s,d['run'])
    for b in rec['blocks']:
        M=R(b['orientation_wxyz']); p=b['position_m']
        yang=np.degrees(np.arccos(np.clip(M[1,1],-1,1))); xang=np.degrees(np.arccos(np.clip(M[0,0],-1,1))); up=M[2,2]
        tgt=order.index(b['label']); dx=p[0]-padx[tgt]; dy=p[1]-pady[s]
        near=min(range(4),key=lambda i:abs(p[0]-padx[i]))
        print(f"  {b['label']}={val[s][b['label']]} tgt_mat{tgt} pos=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) dx={dx*1000:.0f} dy~{dy*1000:.0f} nearestmat{near} yAng={yang:.0f} xAng={xang:.0f} zup={up:.2f}")
    ee=rec['robot']['end_effectors']
    print('  grip',{k:round(v['gripper'],2) for k,v in ee.items()},'qpos_norm',{k:round(float(np.abs(v['arm_joint_qpos']).max()),2) for k,v in ee.items()})
