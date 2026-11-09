"""CPU-only geometry replay using approved recorded sensor packets, no simulator."""
import argparse
import json
from pathlib import Path
import re
from audit import AuditLog
from broker import Broker, atomic_json
from observations import SensorStore


def replay(sensor_dir, output, observation_ids, robot, task):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Use a new empty replay directory')
    audit = AuditLog(output/'audit')
    results = []
    for oid in observation_ids:
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', oid):
            raise ValueError('Invalid observation ID')
        directory = (Path(sensor_dir)/oid).resolve()
        if not directory.is_relative_to(Path(sensor_dir).resolve()):
            raise ValueError('Observation escaped approved sensor archive')
        store = SensorStore(directory, audit)
        observation = store.read(packet_file='observation.json')
        if observation['packet']['observation_id'] != oid:
            raise ValueError('Observation ID mismatch')
        broker = Broker(store, audit, robot)
        k = observation['packet']['cameras']['wrist']['intrinsics']
        # Initial user-selected pixels are replay probes, not tracking claims
        # about target identity in later frames. All regions come from RGB input.
        goal = task['visual_goal']
        target = goal['target_A']['initial_center_uv']
        region = goal['destination_B']['polygon_uv']
        target_measurement = broker.call('mark_point', {'camera':'fixed', 'point':target,
            'name':'initial_A_pixel_probe','observation_id':oid})
        support = broker.call('geometry_query', {'camera':'fixed','region':region,'observation_id':oid})
        wrist = broker.call('geometry_query', {'camera':'wrist','points':[[k['cx'],k['cy']]],'observation_id':oid})
        # A numerical footprint probe, NOT a recovered bottle radius or a plan.
        placement = broker.call('placement_query', {'camera':'fixed','support_region':region,
            'candidate_regions':[region],'footprint_radius_m':.02,'clearance_m':.005,'observation_id':oid})
        results.append({'observation_id':oid, 'target_pixel_probe':target_measurement,
                        'destination_surface':support, 'wrist_center_probe':wrist,
                        'placement_20mm_radius_probe':placement})
    report = {'status':'geometry_replay_completed','simulation_started':False,'model_called':False,
              'motion_requested':False,'calibration_loaded':False,'task_complete':False,
              'notes':['Camera coordinates verified against saved depth; no independent base calibration exists yet.',
                       'Initial task pixels are not a tracker; 20 mm radius is a numerical test input, not a scene-derived dimension.'],
              'observations':results,'audit':audit.verify()}
    atomic_json(output/'report.json',report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sensor-dir',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--observation-id',action='append',required=True)
    p.add_argument('--robot',type=Path,default=Path(__file__).with_name('robot.json'))
    p.add_argument('--task',type=Path,default=Path(__file__).with_name('task.json'))
    args = p.parse_args()
    report = replay(args.sensor_dir,args.output,args.observation_id,
                    json.loads(args.robot.read_bytes()),json.loads(args.task.read_bytes()))
    print(json.dumps({'status':report['status'],'observations':len(report['observations']),
                      'model_called':False,'motion_requested':False}))
