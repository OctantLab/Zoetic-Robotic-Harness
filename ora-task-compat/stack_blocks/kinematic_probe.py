"""CPU manufacturer-URDF reach probe; no collision or physics certificate."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def model():
    tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot()
    by_child={j.find('child').get('link'):j for j in tree.findall('joint')}
    chain=[];link='gripper_end'
    while link!='base_link':
        joint=by_child[link];chain.append(joint);link=joint.find('parent').get('link')
    chain.reverse();fixed=[]
    for j in chain:
        origin=j.find('origin');m=np.eye(4)
        if origin is not None:
            m[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            m[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
        axis=np.fromstring(j.find('axis').get('xyz','1 0 0'),sep=' ') if j.find('axis') is not None else None
        fixed.append((j.get('name'),j.get('type'),m,axis))
    bounds=np.array([[float(tree.find(f"joint[@name='joint{i}']/limit").get(k)) for k in ('lower','upper')] for i in range(1,7)])
    def fk(q,arm):
        t=np.eye(4);t[:3,3]=[(-.3 if arm=='left' else .3),-.45,.765]
        t[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
        for name,typ,m,axis in fixed:
            t=t@m
            if typ=='revolute':
                r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(axis*q[int(name[5:])-1]).as_matrix();t=t@r
        return t
    return fk,bounds


def main():
    sys.path.insert(0,str(ROOT/'work'))
    from isaac_storage import new_run
    out=new_run('ora-task-compat/stack_blocks','cpu-kinematic-probe')
    fk,bounds=model();home=np.array([0.,-1.,-1.2,0.,0.,0.])
    layout=json.loads((ROOT/'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_0.json').read_text())
    points=[(x['label'],np.array(x['default_pos'])-np.array([0.,0.,.0075])) for x in layout['Rigid']['block']]
    points += [('empty_stack_'+str(i),np.array([.2,-.1,.775+.035*i])) for i in range(3)]
    top=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    rows=[]
    for arm in ('left','right'):
        for name,p in points:
            found=None;best=None
            for yaw in (0.,90.,180.,270.,45.,135.,225.,315.):
                goal=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@top
                def cost(q):
                    t=fk(q,arm)
                    return np.r_[(t[:3,3]-p)*4,Rotation.from_matrix(goal.T@t[:3,:3]).as_rotvec()]
                for seed in (home,[-.2,-2.,-1.5,.7,0.,0.],[.2,-2.,-1.5,.7,0.,1.5]):
                    fit=least_squares(cost,np.clip(seed,bounds[:,0]+1e-6,bounds[:,1]-1e-6),bounds=(bounds[:,0],bounds[:,1]),max_nfev=150)
                    t=fk(fit.x,arm);pe=float(np.linalg.norm(t[:3,3]-p));re=float(np.linalg.norm(Rotation.from_matrix(goal.T@t[:3,:3]).as_rotvec()))
                    candidate={'arm':arm,'site':name,'position_m':p.tolist(),'yaw_deg':yaw,'joint_solution':fit.x.tolist(),
                        'position_error_m':pe,'orientation_error_rad':re,'kinematic_reachable':pe<.001 and re<.02}
                    if best is None or pe+re<best['position_error_m']+best['orientation_error_rad']:best=candidate
                    if candidate['kinematic_reachable']:found=candidate;break
                if found:break
            rows.append(found or best)
            print(arm,name,rows[-1]['kinematic_reachable'],rows[-1]['position_error_m'],flush=True)
    result={'manufacturer_urdf_only':True,'collision_checked':False,'physics_executed':False,
        'home_fk':{arm:fk(home,arm).tolist() for arm in ('left','right')},'rows':rows}
    temp=out/'result.json.tmp';temp.write_text(json.dumps(result,indent=2));temp.replace(out/'result.json')
    print('RESULT',out,flush=True)


if __name__=='__main__':main()
