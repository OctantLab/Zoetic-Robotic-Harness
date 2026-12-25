"""Host-side measurements of where the gripper was when it closed and of how far every object was moved (v0.4.34).

Reads the simulator's own record of a finished task run (private-physics.jsonl.gz: object poses and the robot state on
every recorded control step) and writes <run>/private-spatial-measure.json. HOST ONLY: the output holds object poses
taken from the simulator; it is never mounted for a model, never read by the experience tools (they skip every
private-* file) and is not a score.

Two measurements (user 2026-11-15, six-scene comparison):

1. Closing position ("定位误差"). Every time an arm's gripper command changes to close: where the gripper end was, which
   object centre was nearest, the horizontal and vertical distance to it, and whether an object then rose with the
   gripper. For B601 the gripper end is the fingertip (robots/b601.json: fingertip_offset_m 0). This is where the gripper
   actually was, not the coordinate the model wrote: the records have no direct link from a written target to an action.
   An object centre is not always where an object should be gripped (a broom is gripped at its handle).
2. Objects moved ("非目标物体被碰动多少"). For every object: net displacement and rotation from the first to the last
   recorded step, the largest displacement from the start, and the path length split into steps on which a closed
   gripper was within NEAR_M of the object centre ("near a closed gripper") and all other steps. The script does not know
   which objects the task is about; the reader does.

v0.4.35 (Codex review 2026-11-16, R06): rows are physics steps (0.004 s), not control steps. The path length used to
drop every row-to-row motion below 0.5 mm and still move its reference point, so slow steady motion (an object pushed at
a few cm/s moves well under 0.5 mm per row) added up to nothing. A path now grows whenever the object is PATH_STEP_M from
the last COUNTED point, and only then does the reference move: slow motion accumulates, jitter smaller than the threshold
around a resting place does not. A stretch is credited to "near a closed gripper" or "elsewhere" by the row on which it is
counted. "Rose" is a coincidence in time, not a confirmed grasp: objects_that_rose_m lists every object that rose while
this gripper was commanded closed; objects_that_rose_with_gripper_m keeps only those for which the gripper end itself had
risen by then. Neither checks that the object stayed held. Schema spatial-measure.v2.

Usage: spatial_measure.py measure <run> [<run> ...] [--out DIR]     # default: write into each run folder
       spatial_measure.py show <run>                                # print the summary of a measured run
"""
import argparse
import gzip
import json
import math
import os
from pathlib import Path

NEAR_M = .08          # a closed gripper this close to an object centre counts as "near" for the path split
PATH_STEP_M = .0005   # motion is added to a path once the object is this far from the last counted point
ROSE_M = .01          # an object that rose this much while the gripper stayed closed counts as "rose"
WITH_GRIPPER_M = .005 # ... and it "rose with the gripper" only if the gripper end rose at least this much by then
SCHEMA = 'spatial-measure.v2'


def _dist(a, b): return math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))
def _horizontal(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_deg(q0, q1):
    """Rotation angle between two quaternions (any consistent component order)."""
    dot = abs(sum(x*y for x, y in zip(q0, q1))); n = math.sqrt(sum(x*x for x in q0)*sum(y*y for y in q1)) or 1.
    return math.degrees(2*math.acos(max(-1., min(1., dot/n))))


def read_steps(run):
    """One row per recorded physics step: step, action_id, objects {label: (position, quaternion)}, arms {arm: state}."""
    path = Path(run)/'private-physics.jsonl.gz'
    if not path.is_file(): return []
    rows = []
    with gzip.open(path, 'rt') as handle:
        for line in handle:
            if not line.strip(): continue
            r = json.loads(line)
            arms = {}
            for arm, state in ((r.get('robot') or {}).get('end_effectors') or {}).items():
                pose = state.get('pose_xyz_xyzw')
                if not pose: continue
                arms[arm] = {'position': [float(v) for v in pose[:3]], 'closing': state.get('gripper_command_target') == 'close',
                             'opening': state.get('gripper')}
            rows.append({'step': r.get('step'), 'action_id': r.get('action_id'), 'arms': arms,
                         'objects': {b['label']: ([float(v) for v in b['position_m']], [float(v) for v in b.get('orientation_wxyz') or (1, 0, 0, 0)])
                                     for b in r.get('blocks') or [] if b.get('position_m')}})
    return rows


def closing_events(rows):
    """Each change of an arm's gripper command to close, with the nearest object centre at that step."""
    events = []; was = {}
    for i, row in enumerate(rows):
        for arm, state in row['arms'].items():
            if state['closing'] and not was.get(arm, False):
                tip = state['position']
                near = sorted(((_dist(tip, pos), label, pos) for label, (pos, _) in row['objects'].items()), key=lambda item: item[0])
                # hold interval: until this arm's command is no longer close
                end = next((j for j in range(i + 1, len(rows)) if arm in rows[j]['arms'] and not rows[j]['arms'][arm]['closing']), len(rows))
                rose = {}; with_gripper = {}
                for label, (pos, _) in row['objects'].items():
                    top, at = max(((rows[j]['objects'][label][0][2], j) for j in range(i, end) if label in rows[j]['objects']), default=(pos[2], i))
                    if top - pos[2] < ROSE_M: continue
                    rose[label] = round(top - pos[2], 4)
                    then = rows[at]['arms'].get(arm)                    # where this gripper end was when the object was highest
                    if then is not None and then['position'][2] - tip[2] >= WITH_GRIPPER_M: with_gripper[label] = rose[label]
                last = rows[end - 1]['arms'].get(arm, state)
                event = {'arm': arm, 'step': row['step'], 'action_id': row['action_id'], 'gripper_end_m': [round(v, 4) for v in tip],
                         'held_until_step': rows[end - 1]['step'], 'opening_at_end_of_hold': None if last['opening'] is None else round(float(last['opening']), 4),
                         'objects_that_rose_m': rose, 'objects_that_rose_with_gripper_m': with_gripper}
                if near:
                    d, label, pos = near[0]
                    event.update(nearest_object=label, distance_m=round(d, 4), horizontal_m=round(_horizontal(tip, pos), 4),
                                 gripper_above_centre_m=round(tip[2] - pos[2], 4), nearest_object_rose=label in rose, nearest_object_rose_with_gripper=label in with_gripper,
                                 all_objects_m={name: round(dist, 4) for dist, name, _ in near})
                events.append(event)
            was[arm] = state['closing']
    return events


def objects_moved(rows):
    """Per object: net and largest displacement, net rotation, and path length near a closed gripper and elsewhere."""
    out = {}
    if not rows: return out
    labels = sorted({label for row in rows for label in row['objects']})
    for label in labels:
        seen = [(i, row['objects'][label]) for i, row in enumerate(rows) if label in row['objects']]
        (first_i, (p0, q0)), (_, (p1, q1)) = seen[0], seen[-1]
        largest = 0.; near_path = 0.; other_path = 0.; counted = p0
        for i, (pos, _) in seen[1:]:
            largest = max(largest, _dist(pos, p0)); step = _dist(pos, counted)
            if step < PATH_STEP_M: continue      # the reference stays where it is: slow motion keeps adding up to the threshold
            counted = pos
            near = any(state['closing'] and _dist(state['position'], pos) <= NEAR_M for state in rows[i]['arms'].values())
            if near: near_path += step
            else: other_path += step
        out[label] = {'net_displacement_m': round(_dist(p0, p1), 4), 'net_horizontal_m': round(_horizontal(p0, p1), 4),
                      'net_height_change_m': round(p1[2] - p0[2], 4), 'largest_displacement_m': round(largest, 4),
                      'net_rotation_deg': round(_angle_deg(q0, q1), 1), 'path_near_closed_gripper_m': round(near_path, 4),
                      'path_elsewhere_m': round(other_path, 4), 'recorded_steps': len(seen)}
    return out


def _median(values):
    values = sorted(values); n = len(values)
    return None if not n else round(values[n//2] if n % 2 else (values[n//2 - 1] + values[n//2])/2, 4)


def measure(run):
    run = Path(run); rows = read_steps(run)
    config = json.loads((run/'config.json').read_text()) if (run/'config.json').is_file() else {}
    events = closing_events(rows); moved = objects_moved(rows)
    with_object = [e for e in events if 'nearest_object' in e]
    summary = {'recorded_steps': len(rows), 'closes': len(events), 'closes_after_which_an_object_rose': sum(1 for e in events if e['objects_that_rose_m']),
               'closes_after_which_an_object_rose_with_the_gripper': sum(1 for e in events if e['objects_that_rose_with_gripper_m']),
               'closing_horizontal_m_median': _median([e['horizontal_m'] for e in with_object]),
               'closing_horizontal_m_first': with_object[0]['horizontal_m'] if with_object else None,
               'closing_distance_m_median': _median([e['distance_m'] for e in with_object]),
               'objects': len(moved), 'objects_net_moved_over_5mm': sorted(k for k, v in moved.items() if v['net_displacement_m'] > .005),
               'objects_moved_away_from_a_closed_gripper_over_5mm': sorted(k for k, v in moved.items() if v['path_elsewhere_m'] > .005)}
    return {'schema': SCHEMA, 'host_only': True, 'run': run.name, 'task': config.get('task'), 'layout_id': config.get('layout_id'),
            'robot': config.get('robot'), 'harness_release': config.get('harness_release'),
            'switches': {'depth_camera': config.get('depth_camera', True), 'privileged_scene_info': bool(config.get('privileged_scene_info')),
                         'model_backends': config.get('model_backends'), 'single_run_memory_hindsight': bool(config.get('single_run_memory_hindsight'))},
            'thresholds': {'near_closed_gripper_m': NEAR_M, 'path_step_m': PATH_STEP_M, 'rose_m': ROSE_M, 'rose_with_gripper_m': WITH_GRIPPER_M},
            'source': 'private-physics.jsonl.gz' if rows else None,
            'gaps': [] if rows else ['no private-physics.jsonl.gz or no recorded step: nothing measured'],
            'reading_notes': ['closing position is where the gripper end was, not the coordinate the model wrote',
                              'an object centre is not always the place to grip; a large object can be gripped far from its centre',
                              'steps are recorded during actions only; motion between actions (physics paused) does not exist',
                              'rows are physics steps; a path grows when the object is path_step_m from the last counted point, so jitter below that around a resting place is not counted',
                              '"rose" means an object rose while this gripper was commanded closed; it is a coincidence in time, not a confirmed grasp, and says nothing about the object staying held',
                              'which objects the task is about is not known to this script'],
            'summary': summary, 'closing_events': events, 'objects_moved': moved}


def write(run, out=None):
    data = measure(run); folder = Path(out) if out else Path(run); folder.mkdir(parents=True, exist_ok=True)
    name = 'private-spatial-measure.json' if out is None else f'{Path(run).parent.name}-{Path(run).name}-spatial-measure.json'
    target = folder/name; temporary = target.with_name(target.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=1, ensure_ascii=False)); os.replace(temporary, target)
    return target, data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0]); commands = parser.add_subparsers(dest='command', required=True)
    m = commands.add_parser('measure'); m.add_argument('runs', nargs='+'); m.add_argument('--out')
    s = commands.add_parser('show'); s.add_argument('run')
    args = parser.parse_args(argv)
    if args.command == 'measure':
        for run in args.runs:
            target, data = write(run, args.out); print(target, json.dumps(data['summary'], ensure_ascii=False))
    else:
        print(json.dumps(measure(args.run)['summary'], indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
