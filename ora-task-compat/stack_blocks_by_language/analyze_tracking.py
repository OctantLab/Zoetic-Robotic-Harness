"""Offline CPU-only comparison of this run's planned and measured joint path."""
import argparse,gzip,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import require_data_path
from self_collision_guard import B601SelfCollisionModel
from bootstrap import bind_process_paths

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);run=require_data_path(p.parse_args().run)
    bind_process_paths(run/'runtime')
    k=yaml.safe_load((ROOT/'work/ora-b601-pickup/robot/curobo.yml').read_text())['robot_cfg']['kinematics']
    tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot()
    for name,value in k.get('lock_joints',{}).items():
        j=tree.find(f"joint[@name='{name}']");o=j.find('origin');xyz=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
        xyz+=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).apply(np.fromstring(j.find('axis').get('xyz'),sep=' ')*value)
        o.set('xyz',' '.join(map(str,xyz)));j.set('type','fixed')
    text=ET.tostring(tree,encoding='unicode');model=B601SelfCollisionModel.from_solver_kinematics(k,urdf_text=text,active_joint_names=[f'joint{i}' for i in range(1,7)]).configure_source_mesh_guard(text)
    receipts=[x['receipt'] for x in json.loads((run/'motion-receipts.json').read_text())]
    action=next(x for x in receipts if x['action']=='move_pose' and x['execution_status']=='not_reached' and x['target_arms']==['right'])
    start=np.array(action['before']['right']['arm_joint_qpos']);target=np.array(action['arms']['right']['segments'][0]['joint_target']);direction=target-start
    planned=[]
    for fraction in np.linspace(0,1,501):
        q=start+fraction*direction;planned.append({'fraction':float(fraction),'link3_link5_guard_gap_m':model._mesh_gap(tuple(q))-.0005})
    measured=[]
    with gzip.open(run/'private-drive-diagnostics/physics.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line)
            if row['kind']!='physics' or row['action_id']!=action['action_id']:continue
            arm=row['arms']['right'];q=np.array(arm['q'])[arm['arm_indices']]
            f=float(np.clip(np.dot(q-start,direction)/np.dot(direction,direction),0,1));nearest=start+f*direction
            measured.append({'physics_step':row['physics_step'],'q':q.tolist(),'nearest_fraction':f,'max_joint_deviation_from_line_rad':float(np.max(np.abs(q-nearest))),'link3_link5_guard_gap_m':model._mesh_gap(tuple(q))-.0005})
    output={'host_only':True,'offline':True,'cpu_only':True,'action_id':action['action_id'],'planned_sample_count':len(planned),'measured_sample_count':len(measured),
            'planned_minimum_guard_gap_m':min(x['link3_link5_guard_gap_m'] for x in planned),'measured_minimum_guard_gap_m':min(x['link3_link5_guard_gap_m'] for x in measured),
            'measured_guard_refusal_samples':sum(x['link3_link5_guard_gap_m']<=0 for x in measured),'maximum_joint_deviation_from_straight_line_rad':max(x['max_joint_deviation_from_line_rad'] for x in measured),
            'limitation':'Source hull separating-face-axis test minus 0.5mm margin; negative is conservative refusal, not measured penetration. No table/objects or continuous-path certificate.',
            'planned':planned,'measured':measured}
    p=run/'private-tracking-analysis.json';t=p.with_suffix('.json.tmp');t.write_text(json.dumps(output,indent=2));t.replace(p)
    print(json.dumps({k:v for k,v in output.items() if k not in ('planned','measured')},indent=2))

if __name__=='__main__':main()
