"""Read-only source robot collision screen of CPU IK candidates."""
import json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'work'),str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import require_data_path
from self_collision_guard import B601SelfCollisionModel
run=require_data_path(sys.argv[1]);k=yaml.safe_load((ROOT/'work/ora-b601-pickup/robot/curobo.yml').read_text())['robot_cfg']['kinematics']
tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot()
for name,value in k.get('lock_joints',{}).items():
    joint=tree.find(f"joint[@name='{name}']");o=joint.find('origin');xyz=np.fromstring(o.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(o.get('rpy','0 0 0'),sep=' ');axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
    xyz+=Rotation.from_euler('xyz',rpy).apply(axis*value);o.set('xyz',' '.join(map(str,xyz)));joint.set('type','fixed')
text=ET.tostring(tree,encoding='unicode');model=B601SelfCollisionModel.from_solver_kinematics(k,urdf_text=text,active_joint_names=[f'joint{i}' for i in range(1,7)]).configure_source_mesh_guard(text)
rows=[]
for p in sorted(run.glob('cpu-*.json')):
    if 'clearance' in p.name:continue
    for row in json.loads(p.read_text()):
        gap,pair=model.clearance(row['joints']);row={**row,'source':p.name,'self_clearance_m':gap,'limiting_pair':pair};rows.append(row)
        print(p.name,row['arm'],row['label'],row['position_error_m'],gap,pair,flush=True)
temp=run/'cpu-clearance.json.tmp';temp.write_text(json.dumps(rows,indent=2));temp.replace(run/'cpu-clearance.json')
