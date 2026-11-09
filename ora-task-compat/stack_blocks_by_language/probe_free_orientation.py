"""CPU-only position IK with frozen source collision screening, free orientation."""
import json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'work'),str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import require_data_path
from self_collision_guard import B601SelfCollisionModel
run=require_data_path(sys.argv[1]);tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot();joints={j.find('child').get('link'):j for j in tree.findall('joint')};chain=[];link='gripper_end'
while link in joints:
    j=joints[link];chain.append(j);link=j.find('parent').get('link')
chain.reverse();active=[f'joint{i}' for i in range(1,7)];lo=[];hi=[]
for name in active:
    lim=tree.find(f"joint[@name='{name}']/limit");lo.append(float(lim.get('lower')));hi.append(float(lim.get('upper')))
constants=[]
for j in chain:
    o=j.find('origin');local=np.eye(4)
    if o is not None:local[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ');local[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
    axis=np.fromstring(j.find('axis').get('xyz'),sep=' ') if j.find('axis') is not None else None
    constants.append((j,local,axis))
def tf(q):
    m=np.eye(4);values=dict(zip(active,q))
    for j,local,axis in constants:
        motion=np.eye(4)
        if j.get('type') in ('revolute','continuous'):motion[:3,:3]=Rotation.from_rotvec(axis*values.get(j.get('name'),0.)).as_matrix()
        m=m@local@motion
    return m
k=yaml.safe_load((ROOT/'work/ora-b601-pickup/robot/curobo.yml').read_text())['robot_cfg']['kinematics']
for name,value in k.get('lock_joints',{}).items():
    j=tree.find(f"joint[@name='{name}']");o=j.find('origin');xyz=np.fromstring(o.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(o.get('rpy','0 0 0'),sep=' ');axis=np.fromstring(j.find('axis').get('xyz'),sep=' ')
    xyz+=Rotation.from_euler('xyz',rpy).apply(axis*value);o.set('xyz',' '.join(map(str,xyz)));j.set('type','fixed')
text=ET.tostring(tree,encoding='unicode');model=B601SelfCollisionModel.from_solver_kinematics(k,urdf_text=text,active_joint_names=active).configure_source_mesh_guard(text)
request=run/'diagnostic-request.json';layout_id=json.loads(request.read_text())['layout_id'] if request.exists() else 0
layout=json.loads((ROOT/f'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_by_language_{layout_id}.json').read_text());points=[('center',[0.,-.12,.96])]+[(x['label'],x['default_pos'][:2]+[.96]) for x in layout['Rigid']['cube']]
rng=np.random.default_rng(18532);rows=[]
for arm,xbase in [('left',-.3),('right',.3)]:
    base=np.eye(4);base[:3,3]=[xbase,-.45,.765];base[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
    for label,target in points:
        candidates=[]
        for seed in [np.array([0.,-1.,-1.2,0.,0.,0.]),*rng.uniform(lo,hi,(40,6))]:
            sol=least_squares(lambda q:(base@tf(q))[:3,3]-target,np.clip(seed,np.array(lo)+1e-6,np.array(hi)-1e-6),bounds=(lo,hi),max_nfev=100)
            m=base@tf(sol.x);gap,pair=model.clearance(sol.x);err=float(np.linalg.norm(m[:3,3]-target))
            if err<.001 and gap>0.001:
                candidates.append({'joints':sol.x.tolist(),'self_clearance_m':gap,'limiting_pair':pair,'pose':np.r_[m[:3,3],Rotation.from_matrix(m[:3,:3]).as_quat()].tolist(),'approach_axis':m[:3,0].tolist()})
                if len(candidates)>=3:break
        row={'arm':arm,'point':label,'target':target,'candidates':candidates,'scope':'source FK plus conservative self-collision; no inter-arm/scene/path certificate'};rows.append(row)
        print(arm,label,len(candidates),flush=True)
        temp=run/'free-orientation-cpu.json.tmp';temp.write_text(json.dumps(rows,indent=2));temp.replace(run/'free-orientation-cpu.json')
