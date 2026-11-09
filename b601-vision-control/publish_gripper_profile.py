"""Freeze independently measured sensor summaries for new CLI runs only."""
import argparse,hashlib,json,shutil
from pathlib import Path
from gripper_profile import validate_profile
HERE=Path(__file__).resolve().parent

def publish(source,destination):
    source=Path(source);destination=Path(destination)
    v=json.loads((source/'validation.json').read_text())
    if not v.get('complete') or not v.get('all_no_implicit_open') or v.get('trials',0)<18:raise ValueError('Complete 18-trial physical characterization required')
    required=('empty','single_contact','bilateral_contact','lift','slip')
    if not all(v.get('coverage',{}).get(s) is True for s in required):raise ValueError('Required physical conditions not yet verified; do not publish as calibration')
    if (source/'failure.txt').exists():raise ValueError('Failed bench cannot publish')
    f=source/'gripper_sensor_profile.json';p=json.loads(f.read_text());robot=json.loads((HERE/'robot.json').read_text())
    validate_profile(p,robot['source_sha256'])
    for key,name in [('queue_sha256','robot_queue.py'),('bench_sha256','gripper_bench.py')]:
        if p['provenance'][key]!=hashlib.sha256((HERE/name).read_bytes()).hexdigest():raise ValueError('Stale bench code')
    dependencies={}
    for name in ('robot_feedback.py','geometry.py'):
        recorded=source/'source'/name
        if not recorded.is_file() or recorded.read_bytes()!=(HERE/name).read_bytes():raise ValueError('Stale bench dependency')
        dependencies[name]=hashlib.sha256(recorded.read_bytes()).hexdigest()
    for row in p['measurements']:
        raw=source/f"{row['condition']}-{row['repeat']}"/'private-samples.jsonl'
        if not raw.is_file() or raw.stat().st_size==0:raise ValueError('Missing raw evidence')
    destination.mkdir(parents=True,exist_ok=True)
    dest=destination/f.name
    if dest.exists() and dest.read_bytes()!=f.read_bytes():raise ValueError('Preserve existing frozen profile; select a new version explicitly')
    shutil.copyfile(f,dest)
    approval={'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'source':'independent_simulation_sensor_bench',
      'coverage':v['coverage'],'certified_contact_threshold':False,'not_task_seed_history':True,
      'controller_dependencies':dependencies}
    (destination/'approved.json').write_text(json.dumps(approval,indent=2))
    return approval
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--destination',default=str(HERE/'calibration_profiles'))
    p.add_argument('--select-current',action='store_true',help='Select a new version directory under calibration_profiles')
    a=p.parse_args()
    destination=Path(a.destination).resolve()
    if a.select_current:
        import re
        if destination.parent!=(HERE/'calibration_profiles').resolve() or not re.fullmatch(r'[A-Za-z0-9_-]+',destination.name):
            p.error('Use a version directory directly under calibration_profiles')
    result=publish(a.source,destination)
    if a.select_current:
        from broker import atomic_json
        atomic_json(destination.parent/'current.json',{'version':destination.name})
    print(json.dumps(result))
