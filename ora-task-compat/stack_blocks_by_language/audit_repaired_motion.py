"""Post-exit contact/encoder evidence audit. Never imported by the policy."""
import argparse,gzip,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import require_data_path
from self_collision_guard import B601SelfCollisionModel
from formal_io import save


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);run=require_data_path(p.parse_args().run)
    if json.loads((run/'status.json').read_text()).get('state')!='finished':raise RuntimeError('offline audit requires exited worker')
    k=yaml.safe_load((ROOT/'work/ora-b601-pickup/robot/curobo.yml').read_text())['robot_cfg']['kinematics']
    tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot()
    for name,value in k.get('lock_joints',{}).items():
        j=tree.find(f"joint[@name='{name}']");o=j.find('origin');xyz=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
        xyz+=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).apply(np.fromstring(j.find('axis').get('xyz'),sep=' ')*value)
        o.set('xyz',' '.join(map(str,xyz)));j.set('type','fixed')
    text=ET.tostring(tree,encoding='unicode')
    model=B601SelfCollisionModel.from_solver_kinematics(k,urdf_text=text,active_joint_names=[f'joint{i}' for i in range(1,7)]).configure_source_mesh_guard(text)
    raw=[]
    for name in ('motion-receipts.json','low-motion-receipts.json'):
        if (run/name).exists():raw+=json.loads((run/name).read_text())
    receipts={x['receipt']['action_id']:x['receipt'] for x in raw}
    # The tool-channel actions are already public-projected but retain actual
    # robot before/after states. Their detailed native evidence is separate.
    pairs={};actions={};count=0;minimum={a:float('inf') for a in ('left','right')};refused={a:0 for a in minimum};last_q={};last_gap={}
    with gzip.open(run/'private-drive-diagnostics/physics.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line);aid=row.get('action_id')
            if row['kind']=='contact' and row.get('source')=='physics_tensor_per_step':
                key=tuple(sorted((row['actor0'],row['actor1'])))
                value=pairs.setdefault(key,{'actors':list(key),'events':0,'force_bearing_events':0,'peak_normal_force_N':0.,'minimum_separation_m':None,'action_ids':set()})
                value['events']+=1;value['action_ids'].add(aid)
                forces=[abs(c['normal_force_N']) for c in row['contacts'] if c.get('normal_force_N') is not None]
                gaps=[c['separation_m'] for c in row['contacts'] if c.get('separation_m') is not None]
                if forces:
                    value['peak_normal_force_N']=max(value['peak_normal_force_N'],max(forces))
                    value['force_bearing_events']+=max(forces)>.1
                if gaps:value['minimum_separation_m']=min(gaps+[value['minimum_separation_m']]) if value['minimum_separation_m'] is not None else min(gaps)
            if row['kind']!='physics':continue
            count+=1
            for arm,v in row['arms'].items():
                q=np.asarray(v['q'])[v['arm_indices']];cache=tuple(q)
                if last_q.get(arm)!=cache:last_q[arm]=cache;last_gap[arm]=model.clearance(q)[0]
                gap=last_gap[arm];minimum[arm]=min(minimum[arm],gap);refused[arm]+=gap<=0
                receipt=receipts.get(aid,{})
                segments=receipt.get('arms',{}).get(arm,{}).get('segments',[])
                if arm not in receipt.get('target_arms',[]) or not segments or 'joint_target' not in segments[0]:continue
                start=np.asarray(receipt['before'][arm]['arm_joint_qpos']);goal=np.asarray(segments[0]['joint_target']);delta=goal-start
                f=float(np.clip(np.dot(q-start,delta)/max(float(np.dot(delta,delta)),1e-20),0,1))
                deviation=float(np.max(abs(q-start-f*delta)))
                item=actions.setdefault((aid,arm),{'action_id':aid,'arm':arm,'action':receipt['action'],'status':receipt['execution_status'],
                    'samples':0,'max_joint_deviation_from_line_rad':0.,'minimum_source_self_guard_gap_m':float('inf')})
                item['samples']+=1;item['max_joint_deviation_from_line_rad']=max(item['max_joint_deviation_from_line_rad'],deviation)
                item['minimum_source_self_guard_gap_m']=min(item['minimum_source_self_guard_gap_m'],gap)
    contact=[]
    for item in pairs.values():
        item['action_ids']=sorted(item['action_ids']);contact.append(item)
    result={'host_only':True,'offline':True,'physics_samples':count,'source_self_guard_minimum_m':minimum,
        'source_self_guard_refused_samples':refused,'action_tracking':list(actions.values()),'contact_pairs':contact,
        'recorder_completion':json.loads((run/'private-drive-diagnostics/completion.json').read_text()),
        'limitations':['sampled 250Hz contact data; no continuous or tunnelling certificate',
            'source collision margins are conservative geometry, not measured penetration',
            'contact reporting availability and errors determine coverage; absence of reports alone is insufficient',
            'repeated-reset clock restarts are separated by unique action IDs']}
    save(run/'private-repaired-motion-audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('action_tracking','contact_pairs')},indent=2))
    print('FORCE_BEARING_PAIRS',json.dumps([v for v in contact if v['force_bearing_events']]))


if __name__=='__main__':main()
