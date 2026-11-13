"""Run one active probe inside a live harness session (simulation today; the same steps on a real backend later).

Every robot motion is a normal tool call through the harness tool entry (TaskTools.invoke -> execution channel),
so IK, collision screening, stall rules and budgets all apply.  This module reads only what the model could read:
the published observation files and the tool results.  It never touches simulator objects.

Master switch: nothing moves unless the environment variable ACTIVE_PROBE_ENABLE is exactly '1'.
"""
import json, os, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from adapters.harness_recorded import load_frame
from blobs import table_from_world_points, extract_blobs, footprint
from probe_plan import SafetyZone, Tool, plan_push
from probe_analyze import analyze_probe


def _status(out):
    r = (out or {}).get('action_result') or {}; i = r.get('result') or {}
    return {'status': i.get('execution_status') or r.get('state') or (out or {}).get('bench_exception'), 'failure': i.get('failure_code'),
            'line': {k: (i.get('line_motion') or {}).get('executed', {}).get(k) for k in ('reached', 'stalled', 'position_error_m')}}


class HarnessProbeExecutor:
    """ProbeExecutor on top of a `call(tool_name, arguments)` function (the harness tool entry)."""

    def __init__(self, call, public_root, current_observation_id, arm, tip_offset_m=0., keep=None):
        self.call, self.public, self.current, self.arm, self.tip, self.keep = call, Path(public_root), current_observation_id, arm, float(tip_offset_m), keep
        self.log = []

    def observe(self, tag):
        self.call('observe', {'views': ['head', 'left_wrist', 'right_wrist']})
        oid = self.current()
        if self.keep: self.keep()
        self.log.append({'op': 'observe', 'tag': tag, 'observation_id': oid}); return oid

    def frames(self, oid, cameras=('head',)):
        return [f for c in cameras if (f := load_frame(self.public / 'observations' / oid, c)) is not None]

    def _move(self, position, mode, jaw=None):
        tgt = {'position_mode': 'absolute', 'position_m': [round(float(position[0]), 5), round(float(position[1]), 5), round(float(position[2]) + self.tip, 5)],
               'interaction': 'free_space' if mode == 'free' else 'precision'}
        if jaw is None: tgt['orientation_mode'] = 'hold_current'
        else: tgt.update(orientation_mode='world_axes', approach_world=[0, 0, -1], jaw_line_world=[float(jaw[0]), float(jaw[1]), 0.])
        return self.call('move_pose', {'targets': {self.arm: tgt}})

    def run_step(self, step, jaw=None):
        t0 = time.time()
        if step['op'] == 'gripper': out = self.call('set_gripper', {'targets': {self.arm: step['state']}})
        elif step['op'] == 'move_tip': out = self._move(step['position'], step.get('mode', 'careful'), jaw if step.get('tag') == 'above_start' else None)
        elif step['op'] == 'park': out = self.park()
        else: raise ValueError('step not supported by this executor: ' + step['op'])
        rec = {'op': step['op'], 'tag': step.get('tag'), **_status(out), 'wall_s': round(time.time() - t0, 2)}
        if step.get('max_speed_m_s') is not None: rec['speed_limit'] = 'requested %.3f m/s; NOT enforceable through the current tools' % step['max_speed_m_s']
        self.log.append(rec); return rec

    def park(self): return self.call('recover_pose', {'targets': {'left': 'home', 'right': 'home'}})

    def abort(self, reason):
        self.log.append({'op': 'abort', 'reason': reason})
        self.call('move_pose', {'targets': {self.arm: {'position_mode': 'delta', 'translation_m': [0, 0, 0.08], 'position_frame': 'world', 'orientation_mode': 'hold_current', 'interaction': 'free_space'}}})
        return self.park()


def run_push_probe(ex, zone, tool, home_xy, reach_m=0.33, rng=None):
    """Observe, pick a pushable blob, plan, execute, observe, analyse. Returns a JSON-able dict."""
    rng = rng or np.random.default_rng(0)
    ex.park(); oid0 = ex.observe('before'); before = ex.frames(oid0)
    P, _ = before[0].points_world(2)
    table = table_from_world_points(P, rng)
    res = {'observation_before': oid0, 'table': {'normal': table.n.tolist(), 'offset': table.d, 'rms_m': table.inlier_rms_m, 'source': 'head depth plane fit'}}
    on = np.abs(table.height(P)) < 0.004
    lo = np.percentile(P[on, :2], 1, axis=0); hi = np.percentile(P[on, :2], 99, axis=0)
    zone.keep_in_xy = ((float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1])))
    res['allowed_area_xy'] = {'value': zone.keep_in_xy, 'source': 'extent of the table plane seen by the head camera'}
    blobs = extract_blobs(P, table, max_height=0.6)
    res['blobs'] = [{'id': b.blob_id, 'points': len(b.points_world), 'centroid': b.centroid.tolist(), **{k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in footprint(b, table).items()}} for b in blobs]
    cands = [b for b in blobs if len(b.points_world) >= 60 and 0.008 <= footprint(b, table)['height_m'] <= 0.08 and footprint(b, table)['length_m'] <= 0.25
             and np.linalg.norm(b.centroid[:2] - np.asarray(home_xy)) <= reach_m]
    cands.sort(key=lambda b: np.linalg.norm(b.centroid[:2] - np.asarray(home_xy)))
    res['candidates'] = [b.blob_id for b in cands]; plan = None
    for b in cands:
        pl = plan_push(b, [o for o in blobs if o is not b], table, zone, tool)
        res.setdefault('plans_tried', []).append({'blob': b.blob_id, 'permitted': pl.permitted, 'refused': pl.refused()})
        if pl.permitted or not zone.enabled:
            plan, target = pl, b
            if pl.permitted: break
    if plan is None or not plan.permitted:
        res['outcome'] = 'no_probe: ' + ('master switch is off' if not zone.enabled else 'no blob passed the safety checks'); res['steps'] = ex.log
        if plan is not None: res['plan'] = asdict(plan)
        return res
    res['plan'] = asdict(plan); res['target'] = target.blob_id
    d = np.asarray(plan.params['direction_xy']); jaw = np.array([-d[1], d[0]])       # fingertips side by side across the push direction
    ok = True
    for step in plan.steps:
        if step['op'] == 'observe': continue
        rec = ex.run_step(step, jaw)
        if step['op'] == 'move_tip' and rec['status'] != 'reached':
            # a stalled push is information (the object resisted); anything else before contact is a failed approach
            if step.get('tag') == 'push': res['push_incomplete'] = rec
            else: ok = False; ex.abort('step %s ended as %s' % (step.get('tag'), rec['status'])); break
    oid1 = ex.observe('after'); after = ex.frames(oid1)
    res['observation_after'] = oid1; res['steps'] = ex.log; res['executed'] = ok
    others = [o for o in blobs if o is not target]
    an = analyze_probe(before, after, target, table, plan if ok else None, zone, others, rng=np.random.default_rng(1))
    an.pop('_points', None); res['analysis'] = an
    res['outcome'] = an.get('verdict') if ok else 'approach_failed'
    return res


def plan_active_probe(bench, arms):
    """Entry used as a host bench plan (Bench.plan_active_probe). `bench` gives the tool entry; nothing else of it is read
    except the robot's own home pose and fingertip offset."""
    arm = arms[0]
    enabled = os.environ.get('ACTIVE_PROBE_ENABLE') == '1'
    zone = SafetyZone(enabled=enabled, max_push_m=float(os.environ.get('ACTIVE_PROBE_PUSH_M', '0.010')))
    tool = Tool(radius_m=0.012, max_aperture_m=0.08, source='assumed closed-fingertip half width; not measured')
    bench.home()
    home_xy = bench.pose(arm)[:2]                       # robot's own reading
    ex = HarnessProbeExecutor(lambda n, a: bench.call(n, a), bench.pub.public, lambda: bench.pub.current['observation_id'], arm, bench.tip, bench.keep_current)
    res = run_push_probe(ex, zone, tool, home_xy)
    res['arm'] = arm; res['master_switch'] = enabled
    (bench.run / 'active-probe-result.json').write_text(json.dumps(res, indent=1, default=float))
    return {'outcome': res.get('outcome'), 'target': res.get('target'), 'motion': (res.get('analysis') or {}).get('motion'), 'within_safety_zone': (res.get('analysis') or {}).get('within_safety_zone')}
