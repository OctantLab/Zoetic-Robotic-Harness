"""CPU-only robot-design IK. No collision/path certificate and no model loading."""
import argparse,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--base-y',type=float,default=-.45);p.add_argument('--spacing',type=float,default=.30);p.add_argument('--height',type=float,default=.90);p.add_argument('--output',default='cpu-workspace-ik.json');args=p.parse_args();run=require_data_path(args.run)
    tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot();joints={j.find('child').get('link'):j for j in tree.findall('joint')}
    chain=[];link='gripper_end'
    while link in joints:
        j=joints[link];chain.append(j);link=j.find('parent').get('link')
    chain.reverse();active=[f'joint{i}' for i in range(1,7)];lo=[];hi=[]
    for name in active:
        lim=tree.find(f"joint[@name='{name}']/limit");lo.append(float(lim.get('lower')));hi.append(float(lim.get('upper')))
    def tf(q):
        m=np.eye(4);values=dict(zip(active,q))
        for j in chain:
            o=j.find('origin');local=np.eye(4)
            if o is not None:
                local[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ');local[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
            motion=np.eye(4)
            if j.get('type') in ('revolute','continuous'):
                axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');motion[:3,:3]=Rotation.from_rotvec(axis*values.get(j.get('name'),0.)).as_matrix()
            m=m@local@motion
        return m
    # Exact layout-0 points from the user's explicitly authorized private host
    # task audit. Never export these probes or solutions to an experiment CLI.
    layout=json.loads((ROOT/'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_by_language_0.json').read_text())
    points=[('center',[0.,-.12,args.height])]+[(x['label'],x['default_pos'][:2]+[args.height]) for x in layout['Rigid']['cube']]
    rng=np.random.default_rng(83182);rows=[]
    for arm,xbase in [('left',-args.spacing),('right',args.spacing)]:
        base=np.eye(4);base[:3,3]=[xbase,args.base_y,.765];base[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
        for label,target in points:
            def err(q):
                m=base@tf(q)
                return np.r_[m[:3,3]-target,.2*(m[:3,0]-[0,0,-1])]
            best=None
            for seed in [np.array([0.,-1.,-1.2,0.,0.,0.]),*rng.uniform(lo,hi,(8,6))]:
                sol=least_squares(err,np.clip(seed,np.array(lo)+1e-6,np.array(hi)-1e-6),bounds=(lo,hi),max_nfev=150,ftol=1e-8,gtol=1e-8,xtol=1e-8)
                norm=float(np.linalg.norm(err(sol.x)))
                if best is None or norm<best[0]:best=(norm,sol.x)
                if norm<1e-5:break
            m=base@tf(best[1]);row={'arm':arm,'label':label,'requested_position':target,'residual':best[0],'joints':best[1].tolist(),
                'pose':np.r_[m[:3,3],Rotation.from_matrix(m[:3,:3]).as_quat()].tolist(),'position_error_m':float(np.linalg.norm(m[:3,3]-target)),
                'approach_error':float(np.linalg.norm(m[:3,0]-[0,0,-1])),'collision_tested':False}
            rows.append(row)
            temp=run/(args.output+'.tmp');temp.write_text(json.dumps(rows,indent=2));temp.replace(run/args.output)
            print(arm,label,row['position_error_m'],row['approach_error'],flush=True)
if __name__=='__main__':main()
