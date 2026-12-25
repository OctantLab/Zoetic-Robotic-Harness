"""Robot calibration bench (harness v0.3; host only, no LLM, no perception models).

Measures, through the same tool channel a policy uses, the numbers the robot
profile needs: empty-close finger reading, finger reading vs known object width,
hold/carry slip vs mass and friction, descent lag in free air vs contact,
arrival error vs settle ticks, pick-place repeatability and the camera
back-projection error. Test pieces are the dedicated gauges of calibration_gauges.

Only the resulting statistics (and their validity range) go into robots/<id>.json.
Nothing here is shown to a policy; gauge poses are simulator ground truth and are
used for host-side measurement only.
"""
from pathlib import Path
import json
import math
import shutil
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from formal_io import save
import calibration_gauges as cg

PINCH_Z = .028          # fingertip height above the table when pinching a fin (fin spans 10..60 mm)
OK = ('reached', 'completed')
WIDTH_GAUGES = ('w02', 'w03', 'w05', 'w10', 'w20', 'w40', 'w60', 'w75')
LOAD_GAUGES = ('w20', 'm020', 'm100', 'm200', 'm400', 'f05', 'f03')


def stats(values):
    v = [float(x) for x in values if x is not None and np.isfinite(x)]
    if not v: return {'n': 0}
    a = np.asarray(v)
    return {'n': len(v), 'min': round(float(a.min()), 5), 'median': round(float(np.median(a)), 5), 'max': round(float(a.max()), 5),
            'mean': round(float(a.mean()), 5), 'sd': round(float(a.std()), 5)}


class Bench:
    def __init__(self, run, session, publisher, tools, channel, cfg):
        self.run, self.s, self.pub, self.t, self.ch, self.cfg = run, session, publisher, tools, channel, cfg
        self.p = tools.profile; self.tip = float(tools.profile.fingertip)
        session.max_sim_steps = 10 ** 9   # host bench: lift the per-episode physics cap (no reward is evaluated)
        channel.capture = None            # no motion frames, no per-step physics log
        import truth_tools
        truth = truth_tools.scene_truth(session, {}, host_bench=True)   # no policy model in this mode
        table = truth.get('table') if isinstance(truth.get('table'), dict) else {}
        self.table_z = float(table.get('height', .765))
        self.obstacles = [np.asarray(o['position_m'][:2], float) for o in truth.get('objects', []) if o.get('position_m')]
        self.gauges = cg.Gauges(session, cfg['calibration_gauges'], self.table_z)
        self.spec = self.gauges.spec
        self.keep = set(); self.sites = {}; self.n_calls = 0; self.tool_wall = {}
        # where the wall time of a tool call goes (host timing only; behaviour unchanged)
        self.phase = {}
        def timed(obj, attr, label):
            fn = getattr(obj, attr)
            def wrapper(*a, **k):
                t = time.monotonic()
                try: return fn(*a, **k)
                finally:
                    w = self.phase.setdefault(label, [0, 0.]); w[0] += 1; w[1] += time.monotonic() - t
            setattr(obj, attr, wrapper)
        for obj, attr, label in ((publisher, 'publish', 'publish_observation'), (tools, 'refresh_pointer', 'refresh_pointer'), (channel, 'execute', 'execute_action'),
                                 (tools.runtime, 'invoke', 'runtime_compile'), (session, 'observe', 'session_observe'), (session.environment, 'get_obs', 'render_get_obs')):
            try: timed(obj, attr, label)
            except Exception: pass
        self.log = (run/'calibration-calls.jsonl').open('a')
        save(run/'calibration-setup.json', {'table_z_m': self.table_z, 'table': table, 'scene_objects': len(self.obstacles),
                                            'fingertip_offset_m': self.tip, 'robot': self.p['id'], 'pinch_fingertip_above_table_m': PINCH_Z,
                                            'physics_device': session.config.get('physics_device'), 'gauges': cfg['calibration_gauges'],
                                            'observation_retention': 'rolling: only the current observation and one per trial are kept'})

    # -- plumbing ------------------------------------------------------------
    def call(self, name, args, inner=False):
        self.s.environment.take_action_cnt[0] = 0
        t0 = time.monotonic()
        try:
            out = (self.t._invoke_inner if inner else self.t.invoke)(name, args)
        except Exception as exc:
            out = {'bench_exception': f'{type(exc).__name__}: {str(exc)[:200]}'}
        if self.t.composite is not None: self.t.composite.interrupt_round = None
        dt = time.monotonic() - t0; self.n_calls += 1
        w = self.tool_wall.setdefault(name, [0, 0.]); w[0] += 1; w[1] += dt
        res = (out or {}).get('action_result') or {}; inner_res = res.get('result') or {}
        self.log.write(json.dumps({'i': self.n_calls, 'tool': name, 'args': args, 'wall_s': round(dt, 3),
                                   'status': inner_res.get('execution_status') or res.get('state'), 'failure': inner_res.get('failure_code'),
                                   'steps': res.get('executed_physics_steps'), 'exception': (out or {}).get('bench_exception'),
                                   'summary': {k: out.get(k) for k in ('grip_state', 'finger_sum_m', 'gripper_opened', 'retreated', 'released', 'stop_reason', 'reason', 'reached', 'remaining_m') if k in (out or {})}},
                                  default=str) + '\n'); self.log.flush()
        if self.n_calls % 10 == 0: self.prune()
        return out

    def prune(self):
        """Rolling observation buffer: this bench does not retain routine camera frames."""
        try:
            cur = {self.pub.current['observation_id'], self.pub.raw[0]['observation_id']} | self.keep
            for root in (self.run/'private-observations', self.pub.public/'observations'):
                for d in root.iterdir():
                    if d.is_dir() and d.name not in cur: shutil.rmtree(d, ignore_errors=True)
        except Exception: pass

    def keep_current(self):
        self.keep.add(self.pub.current['observation_id'])

    @staticmethod
    def st(out):
        r = (out or {}).get('action_result') or {}; i = r.get('result') or {}
        return [i.get('execution_status') or r.get('state') or (out or {}).get('bench_exception'), i.get('failure_code'), r.get('executed_physics_steps')]

    def ee(self, arm): return self.s._proprioception()['end_effectors'][arm]
    def pose(self, arm): return np.asarray(self.ee(arm)['pose_xyz_xyzw'], float)
    def fingers(self, arm): return [float(x) for x in self.ee(arm).get('gripper_finger_qpos', [])]
    def gap(self, arm):
        f = self.fingers(arm); state, gap = self.p.grip_state(f)
        return float(gap), state, f
    def tip_point(self, arm):
        p = self.pose(arm); return p[:3] + self.tip*Rotation.from_quat(p[3:]).as_matrix()[:, 0]
    def rel(self, arm, gid):
        """Gauge origin in the gripper frame (for slip)."""
        p = self.pose(arm); g, _, tilt = self.gauges.pose(gid)
        return Rotation.from_quat(p[3:]).as_matrix().T @ (g - self.tip_point(arm)), g, tilt

    def move(self, arm, xyz, q=None, interaction='free_space'):
        tgt = {'position_mode': 'absolute', 'position_m': [round(float(x), 5) for x in xyz], 'interaction': interaction}
        if q is None: tgt['orientation_mode'] = 'hold_current'
        else: tgt.update(orientation_mode='absolute_quaternion', orientation_xyzw=[float(x) for x in q])
        return self.st(self.call('move_pose', {'targets': {arm: tgt}}))

    def delta(self, arm, d, interaction='precision'):
        return self.st(self.call('move_pose', {'targets': {arm: {'position_mode': 'delta', 'translation_m': [round(float(x), 5) for x in d],
                       'position_frame': 'world', 'orientation_mode': 'hold_current', 'interaction': interaction}}}))

    def grip(self, arm, what): return self.st(self.call('set_gripper', {'targets': {arm: what}}, inner=True))
    def wait(self, n): return self.call('wait_ticks', {'ticks': int(n)})
    def home(self): return self.st(self.call('recover_pose', {'targets': {'left': 'home', 'right': 'home'}}))

    # -- pinch sites -----------------------------------------------------------
    def site(self, arm):
        """Two table points this arm can pinch at with a near-vertical approach, away from scene objects."""
        if arm in self.sites: return self.sites[arm]
        hp = self.pose(arm); centre = self.tip_point(arm)[:2]; tipz = self.table_z + PINCH_Z; ready = []; tried = []
        out_sign = -1. if centre[0] < 0 else 1.      # outward = away from the other arm
        def probe(xy, q):
            R = Rotation.from_quat(q).as_matrix(); approach = R[:, 0]; jaw = R[:, 1]
            c = {'xy': np.asarray(xy, float), 'q': [float(x) for x in q], 'ctrl': np.array([xy[0], xy[1], tipz]) - self.tip*approach,
                 'yaw': math.atan2(-jaw[0], jaw[1]), 'approach_z': round(float(approach[2]), 3), 'jaw_z': round(float(jaw[2]), 3)}
            self.grip(arm, 'open')
            a = self.move(arm, c['ctrl'] + [0, 0, .08], c['q']); d = [None]; err = None
            if a[0] in OK:
                d = self.move(arm, c['ctrl'], c['q'], 'contact_approach'); err0 = float(np.linalg.norm(self.pose(arm)[:3] - c['ctrl']))
                self.wait(3); err = float(np.linalg.norm(self.pose(arm)[:3] - c['ctrl']))
                c['error_immediate_mm'] = round(err0*1000, 2)
                self.delta(arm, [0, 0, .08])
            c['probe'] = {'above': a, 'descend': d, 'error_mm': None if err is None else round(err*1000, 2), 'error_immediate_mm': c.get('error_immediate_mm')}
            tried.append({'xy': [round(float(x), 3) for x in xy], 'approach_z': c['approach_z'], **c['probe']})
            return c if a[0] in OK and d[0] in OK and err < .012 else None
        cache = self.cfg.get('calibration_site_cache')
        cached = None
        try: cached = json.loads(open(f'{cache}-{arm}.json').read()) if cache else None
        except Exception: cached = None
        if cached:
            for key in ('A', 'B'):
                c = probe(cached[key]['xy'], cached[key]['q']) if cached.get(key) else None
                if c: ready.append(c)
        if len(ready) < 2:
            for ox, oy in ((.09, -.09), (.09, -.17), (.09, 0.), (.17, -.09), (0., -.09), (.17, -.17), (0., -.17), (.09, .08), (.17, 0.), (0., .08), (-.08, -.09), (.25, -.09)):
                xy = centre + [out_sign*ox, oy]
                if any(np.linalg.norm(xy - o) < .13 for o in self.obstacles) or any(np.linalg.norm(xy - r['xy']) < .07 for r in ready): continue
                rm = self.call('reach_map', {'arm': arm, 'x_range_m': [float(xy[0])]*2, 'y_range_m': [float(xy[1])]*2, 'step_m': .05,
                                             'fingertip_z_m': float(tipz)}, inner=True)
                options = [f['orientation_xyzw'] for pt in rm.get('points', []) or [] for f in pt.get('admitted') or []]
                options = [q for q in options if Rotation.from_quat(q).as_matrix()[2, 0] < -.6 and abs(Rotation.from_quat(q).as_matrix()[2, 1]) < .2]
                for q in options[:3]:
                    c = probe(xy, q)
                    if c: ready.append(c); break
                if len(ready) >= 2: break
        save(self.run/f'calibration-site-search-{arm}.json', tried)
        if not ready: raise RuntimeError(f'no pinch site found for {arm}: {tried}')
        A = ready[0]; B = next((c for c in ready[1:] if np.linalg.norm(c['xy'] - A['xy']) >= .07), None)
        pub = lambda c: None if c is None else {'xy': [round(float(x), 4) for x in c['xy']], 'q': c['q'], 'approach_z': c['approach_z'], 'jaw_z': c['jaw_z'],
                                                'yaw_deg': round(math.degrees(c['yaw']), 1), 'probe': c['probe']}
        if cache and not cached and B is not None:
            try: open(f'{cache}-{arm}.json', 'w').write(json.dumps({'A': pub(A), 'B': pub(B)}))
            except Exception: pass
        self.sites[arm] = (A, B)
        save(self.run/f'calibration-site-{arm}.json', {'arm': arm, 'A': pub(A), 'B': pub(B), 'home_pose': hp.round(4).tolist(), 'probes': len(tried), 'from_cache': bool(cached)})
        return A, B

    # -- primitives ------------------------------------------------------------
    def pick(self, arm, gid, site, lift=.05, hold=8, jitter=None):
        """jitter = (offset along the jaw axis m, offset along the fin m, yaw rad): presentation error of the gauge under the fingers."""
        row = {'gauge': gid, 'width_mm': round(self.spec[gid]['width_m']*1000, 1), 'mass_g': round(self.spec[gid]['mass_kg']*1000), 'friction': self.spec[gid]['friction']}
        self.grip(arm, 'open')
        xy = np.asarray(site['xy'], float); yaw = site['yaw']
        if jitter:
            c, s_ = math.cos(yaw), math.sin(yaw)
            xy = xy + jitter[0]*np.array([-s_, c]) + jitter[1]*np.array([c, s_]); yaw = yaw + jitter[2]
            row['jitter_mm_mm_deg'] = [round(jitter[0]*1000, 1), round(jitter[1]*1000, 1), round(math.degrees(jitter[2]), 1)]
        self.gauges.place(gid, xy, yaw); self.wait(3)
        g0, _, tilt0 = self.gauges.pose(gid)
        row['above'] = self.move(arm, site['ctrl'] + [0, 0, .08], site['q'])
        row['descend'] = self.move(arm, site['ctrl'], site['q'], 'contact_approach')
        self.wait(self.p['motion']['settle_ticks'])
        row['descend_error_mm'] = round(float(np.linalg.norm(self.pose(arm)[:3] - site['ctrl']))*1000, 2)
        row['fingertip_to_gauge_xy_mm'] = round(float(np.linalg.norm(self.tip_point(arm)[:2] - g0[:2]))*1000, 2)
        row['open_gap_mm'] = round(self.gap(arm)[0]*1000, 2)
        g = self.call('grasp_and_verify', {'arm': arm, 'lift_m': lift, 'hold_ticks': hold})
        g1, _, tilt1 = self.gauges.pose(gid)
        row.update(grip_state=g.get('grip_state'), finger_sum_mm=None if g.get('finger_sum_m') is None else round(g['finger_sum_m']*1000, 2),
                   finger_qpos_mm=[round(x*1000, 2) for x in g.get('finger_qpos_m') or []], lift_achieved_mm=round((g.get('lift_achieved_m') or 0)*1000, 1),
                   rise_mm=round(float(g1[2] - g0[2])*1000, 1), tilt_deg=round(tilt1, 1), settle_tilt_deg=round(tilt0, 1),
                   close_status=next((s for s in g.get('stages', []) if s['stage'] == 'close'), {}).get('execution_status'))
        row['lifted'] = bool(row['rise_mm'] > 600*lift)
        self.keep_current()
        return row

    def drop(self, arm, gid, up=.05):
        self.grip(arm, 'open'); self.delta(arm, [0, 0, up]); self.gauges.park(gid)

    def trial(self, rows, fn, arm=None, gid=None):
        try:
            row = fn(); rows.append(row)
        except Exception:
            rows.append({'error': traceback.format_exc()[-600:], 'gauge': gid})
            try:
                if arm: self.grip(arm, 'open'); self.delta(arm, [0, 0, .06])
                if gid: self.gauges.park(gid)
            except Exception: pass
        save(self.run/'calibration-rows-partial.json', rows)

    # -- plans ------------------------------------------------------------------
    def plan_empty_close(self, arms):
        out = {}
        for arm in arms:
            rows = []
            def cycle(where):
                o = self.grip(arm, 'open'); og = self.gap(arm)
                c = self.grip(arm, 'close'); g0 = self.gap(arm); self.wait(5); g1 = self.gap(arm)
                return {'where': where, 'open_status': o[:2], 'close_status': c[:2], 'close_steps': c[2], 'open_gap_mm': round(og[0]*1000, 3),
                        'closed_gap_mm_immediate': round(g0[0]*1000, 3), 'closed_gap_mm_settled': round(g1[0]*1000, 3),
                        'fingers_mm': [round(x*1000, 3) for x in g1[2]], 'grip_state': g1[1]}
            for _ in range(8): self.trial(rows, lambda: cycle('home'), arm)
            A, _ = self.site(arm)
            self.move(arm, A['ctrl'] + [0, 0, .10], A['q'])
            for _ in range(8): self.trial(rows, lambda: cycle('above_site'), arm)
            def composite():
                g = self.call('grasp_and_verify', {'arm': arm, 'lift_m': .02, 'hold_ticks': 4})
                self.grip(arm, 'open')
                return {'where': 'grasp_and_verify', 'closed_gap_mm_settled': round((g.get('finger_sum_m') or 0)*1000, 3), 'grip_state': g.get('grip_state')}
            for _ in range(4): self.trial(rows, composite, arm)
            closed = [r.get('closed_gap_mm_settled') for r in rows]
            out[arm] = {'rows': rows, 'closed_gap_mm': stats(closed), 'closed_gap_immediate_mm': stats([r.get('closed_gap_mm_immediate') for r in rows]),
                        'open_gap_mm': stats([r.get('open_gap_mm') for r in rows]),
                        'misreported_not_empty': sum(1 for r in rows if r.get('grip_state') not in (None, 'empty'))}
            self.home()
        return out

    def plan_width_scan(self, arms, reps=3):
        out = {}
        for arm in arms:
            A, _ = self.site(arm); rows = []
            for gid in WIDTH_GAUGES:
                for rep in range(reps):
                    def one():
                        row = self.pick(arm, gid, A, jitter=(None, (.004, 0., math.radians(6)), (-.003, .005, math.radians(-6)))[rep % 3]); row['rep'] = rep
                        self.wait(20); g, _, _ = self.gauges.pose(gid)
                        row['finger_sum_mm_after_20_ticks'] = round(self.gap(arm)[0]*1000, 2)
                        row['still_held_after_20_ticks'] = bool(g[2] > self.table_z + .03)
                        self.drop(arm, gid); return row
                    self.trial(rows, one, arm, gid)
            per = {}
            for gid in WIDTH_GAUGES:
                r = [x for x in rows if x.get('gauge') == gid and 'error' not in x]
                per[gid] = {'width_mm': round(self.spec[gid]['width_m']*1000, 1), 'trials': len(r), 'lifted': sum(1 for x in r if x.get('lifted')),
                            'finger_sum_mm': stats([x.get('finger_sum_mm') for x in r if x.get('lifted')]),
                            'finger_sum_mm_not_lifted': stats([x.get('finger_sum_mm') for x in r if not x.get('lifted')]),
                            'grip_states': sorted({str(x.get('grip_state')) for x in r})}
            pts = [(v['width_mm'], v['finger_sum_mm']['median']) for v in per.values() if v['finger_sum_mm'].get('n')]
            fit = None
            if len(pts) >= 3:
                k, b = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
                fit = {'finger_sum_mm_per_width_mm': round(float(k), 4), 'offset_mm': round(float(b), 3),
                       'max_residual_mm': round(float(max(abs(k*p[0] + b - p[1]) for p in pts)), 3)}
            out[arm] = {'rows': rows, 'per_gauge': per, 'linear_fit': fit}
            self.home()
        return out

    def plan_hold_carry(self, arms):
        out = {}
        for arm in arms:
            A, B = self.site(arm); rows = []
            vec = (B['xy'] - A['xy']) if B is not None else np.array([0., .08])
            vec = np.r_[vec/np.linalg.norm(vec)*min(.12, float(np.linalg.norm(vec))), 0.]
            for gid in LOAD_GAUGES:
                def one():
                    row = self.pick(arm, gid, A, lift=.08); row['modes'] = []
                    if not row['lifted']: self.drop(arm, gid); return row
                    start = self.pose(arm)[:3].copy()
                    row['lift_sag_mm'] = round(float(A['ctrl'][2] + .08 - start[2])*1000, 2)
                    for mode in ('carry_to_2cm_steps', 'move_to_single', 'move_to_single_x3', 'move_pose_free_space_x3'):
                        r0, g0, _ = self.rel(arm, gid); t0 = time.monotonic(); c0 = self.s._clock(); sts = []
                        n = 3 if mode.endswith('x3') else 1
                        for _ in range(n):
                            for target in (start + vec, start):
                                if mode.startswith('carry_to'):
                                    o = self.call('carry_to', {'arm': arm, 'position_m': [round(float(x), 5) for x in target]}); sts.append(o.get('reached'))
                                elif mode.startswith('move_to'):
                                    sts.append(self.st(self.call('move_to', {'targets': {arm: {'position_m': [round(float(x), 5) for x in target]}}}))[0])
                                else:
                                    sts.append(self.move(arm, target, None, 'free_space')[0])
                        self.wait(3); r1, g1, tilt = self.rel(arm, gid)
                        held = bool(g1[2] > self.table_z + .04)
                        row['modes'].append({'mode': mode, 'statuses': sts, 'held': held, 'slip_mm': round(float(np.linalg.norm(r1 - r0))*1000, 2),
                                             'slip_along_approach_mm': round(float(r1[0] - r0[0])*1000, 2), 'tilt_deg': round(tilt, 1),
                                             'finger_sum_mm': round(self.gap(arm)[0]*1000, 2), 'sim_s': round((self.s._clock() - c0)*.004, 2),
                                             'wall_s': round(time.monotonic() - t0, 1), 'distance_m': round(float(np.linalg.norm(vec))*2*n, 3)})
                        if not held: break
                    self.drop(arm, gid); return row
                self.trial(rows, one, arm, gid)
            out[arm] = {'rows': rows, 'carry_vector_m': vec.round(4).tolist()}
            self.home()
        return out

    def lag_series(self, arm, target_z):
        z = []
        z.append(float(self.pose(arm)[2] - target_z))
        for _ in range(3):
            self.wait(1); z.append(float(self.pose(arm)[2] - target_z))
        return [round(x*1000, 3) for x in z]

    def plan_contact_descent(self, arms):
        out = {}
        for arm in arms:
            A, _ = self.site(arm); res = {'free_air': [], 'table_press': [], 'place': []}
            # (a) free-air descent in 1 cm contact_approach steps: lag of measured height behind the command after 0..3 settle ticks
            self.grip(arm, 'open'); self.move(arm, A['ctrl'] + [0, 0, .14], A['q'])
            for i in range(8):
                def one():
                    tz = float(A['ctrl'][2] + .14 - .01*(i + 1))
                    s = self.move(arm, [A['ctrl'][0], A['ctrl'][1], tz], None, 'contact_approach')
                    return {'step': i, 'status': s, 'lag_mm_after_0_1_2_3_ticks': self.lag_series(arm, tz)}
                self.trial(res['free_air'], one, arm)
            # (b) closed empty gripper pressed onto the bare table: commanded fingertip from +30 mm to -20 mm relative to the table
            self.grip(arm, 'close'); base = A['ctrl'][2] - PINCH_Z
            self.move(arm, [A['ctrl'][0], A['ctrl'][1], base + .04], None, 'precision')
            for h in (.03, .02, .01, .005, 0., -.005, -.01, -.02):
                def one():
                    tz = float(base + h)
                    s = self.move(arm, [A['ctrl'][0], A['ctrl'][1], tz], None, 'contact_approach')
                    return {'commanded_fingertip_above_table_mm': round(h*1000, 1), 'status': s, 'lag_mm_after_0_1_2_3_ticks': self.lag_series(arm, tz),
                            'measured_fingertip_above_table_mm': round(float(self.tip_point(arm)[2] - self.table_z)*1000, 2)}
                self.trial(res['table_press'], one, arm)
            try: self.ch.hold_measured([arm], gripper=False)
            except Exception: pass
            self.delta(arm, [0, 0, .08]); self.grip(arm, 'open')
            # (c) place_and_release with a wrong support-height estimate: contact must stop the descent
            for err in (0., -.01, -.02, .01):
                for rep in range(2):
                    def one():
                        row = self.pick(arm, 'm100', A, lift=.06); row.update(support_estimate_error_mm=round(err*1000), rep=rep)
                        if not row['lifted']: self.drop(arm, 'm100'); return row
                        g0 = np.array([A['xy'][0], A['xy'][1]])
                        p = self.call('place_and_release', {'arm': arm, 'target_xy': [float(A['xy'][0]), float(A['xy'][1])],
                                                            'support_surface_z_m': float(self.table_z + err), 'clearance_m': .004,
                                                            'held_below_fingertip_m': PINCH_Z})
                        self.wait(5); g, _, tilt = self.gauges.pose('m100')
                        row.update(released=p.get('gripper_opened', p.get('released')), stop_reason=p.get('stop_reason'), abort_reason=p.get('reason'),
                                   release_fingertip_above_table_mm=None if not p.get('release_fingertip_m') else round((p['release_fingertip_m'][2] - self.table_z)*1000, 2),
                                   descent_lags_mm=[round(s['settled_lag_m']*1000, 2) for s in p.get('stages', []) if s.get('settled_lag_m') is not None],
                                   descent_statuses=[(s['execution_status'], s.get('failure_code')) for s in p.get('stages', []) if s['stage'] == 'descend'],
                                   final_xy_error_mm=round(float(np.linalg.norm(g[:2] - g0))*1000, 2), final_tilt_deg=round(tilt, 1),
                                   final_bottom_above_table_mm=round(float(g[2] - self.table_z)*1000, 2), upright=bool(tilt < 15))
                        if p.get('gripper_opened', p.get('released')) is False: self.drop(arm, 'm100')
                        else: self.gauges.park('m100')
                        return row
                    self.trial(res['place'], one, arm, 'm100')
            fa = [r['lag_mm_after_0_1_2_3_ticks'] for r in res['free_air'] if 'lag_mm_after_0_1_2_3_ticks' in r and r['status'][0] in OK]
            res['free_air_lag_mm_by_settle_ticks'] = [stats([abs(x[k]) for x in fa]) for k in range(4)]
            out[arm] = res
            self.home()
        return out

    def plan_table_contact(self, arms):
        """Host diagnostic: do this robot's fingers physically collide with the table? Stage readback, scene queries and a press per arm."""
        import omni.usd, omni.physx
        from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
        stage = omni.usd.get_context().get_stage(); out = {'colliders': [], 'filters': [], 'groups': [], 'scene': {}, 'press': {}}
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide'])
        def describe(prim):
            row = {'path': str(prim.GetPath()), 'type': prim.GetTypeName(), 'instance_proxy': prim.IsInstanceProxy(), 'active': prim.IsActive()}
            try:
                row['enabled'] = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                row['approximation'] = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None
                pc = PhysxSchema.PhysxCollisionAPI(prim)
                row['contact_offset'] = str(pc.GetContactOffsetAttr().Get()); row['rest_offset'] = str(pc.GetRestOffsetAttr().Get())
                b = cache.ComputeWorldBound(prim).ComputeAlignedRange(); row['world_min'] = [str(round(float(x), 4)) for x in b.GetMin()]; row['world_max'] = [str(round(float(x), 4)) for x in b.GetMax()]
                row['purpose'] = UsdGeom.Imageable(prim).ComputePurpose()
            except Exception as exc: row['error'] = repr(exc)
            return row
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
                out['filters'].append({'path': path, 'targets': [str(t) for t in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()]})
            if prim.IsA(UsdPhysics.CollisionGroup):
                g = UsdPhysics.CollisionGroup(prim)
                out['groups'].append({'path': path, 'filtered': [str(t) for t in g.GetFilteredGroupsRel().GetTargets()],
                                      'includes': [str(t) for t in g.GetCollidersCollectionAPI().GetIncludesRel().GetTargets()]})
            if prim.IsA(UsdPhysics.Scene):
                out['scene'][path] = {a.GetName(): str(a.Get()) for a in prim.GetAttributes() if a.HasAuthoredValue()}
            if prim.HasAPI(UsdPhysics.CollisionAPI) and ('/robot' in path or '/Table' in path):
                out['colliders'].append(describe(prim))
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and ('/robot' in path or '/Table' in path) and ('gripper' in path or '/Table' in path):
                out['colliders'].append({'rigid_body': path, 'attrs': {a.GetName(): str(a.Get()) for a in prim.GetAttributes() if a.HasAuthoredValue() and ('physx' in a.GetName() or 'physics' in a.GetName())}})
        save(self.run/'table-contact-stage.json', out)
        sq = omni.physx.get_physx_scene_query_interface(); org = self.gauges.origin
        def ray(xy):
            h = sq.raycast_closest((float(xy[0] + org[0]), float(xy[1] + org[1]), float(self.table_z + .3 + org[2])), (0., 0., -1.), 1.0)
            return {'hit': bool(h.get('hit')), 'collision': h.get('collision'), 'rigid_body': h.get('rigidBody'), 'z': None if not h.get('hit') else round(float(h['position'][2] - org[2]), 4)}
        def overlap(centre, half):
            hits = []
            def report(hit): hits.append(str(hit.collision)); return True
            sq.overlap_box((float(half), float(half), float(half)), tuple(float(x) for x in (np.asarray(centre) + org)), (0., 0., 0., 1.), report, False)
            return sorted(set(hits))
        for arm in arms:
            A, B = self.site(arm); res = {'ray_before': {'A': ray(A['xy'])}, 'rows': []}
            for label, site, grip in (('A_closed', A, 'close'), ('A_open', A, 'open')) + ((('B_closed', B, 'close'),) if B is not None else ()):
                self.grip(arm, 'open'); self.move(arm, site['ctrl'] + [0, 0, .10], site['q']); self.grip(arm, grip)
                base = site['ctrl'][2] - PINCH_Z
                for h in (.02, .005, 0., -.005, -.012):
                    def one():
                        s = self.move(arm, [site['ctrl'][0], site['ctrl'][1], float(base + h)], None, 'contact_approach'); tip = self.tip_point(arm)
                        return {'case': label, 'commanded_mm': round(h*1000, 1), 'status': s, 'measured_tip_above_table_mm': round(float(tip[2] - self.table_z)*1000, 2),
                                'tip_xy': [round(float(x), 4) for x in tip[:2]], 'overlap_at_tip_3cm_box': [x[-60:] for x in overlap(tip, .03)], 'ray_under_tip': ray(tip[:2] + [.06, 0])}
                    self.trial(res['rows'], one, arm)
                try: self.ch.hold_measured([arm], gripper=False)
                except Exception: pass
                self.delta(arm, [0, 0, .08])
            self.grip(arm, 'open'); out['press'][arm] = res
            save(self.run/'table-contact-stage.json', out)
        return {'press': out['press'], 'filters': out['filters'], 'groups': out['groups'], 'collider_count': len(out['colliders'])}

    def plan_table_sweep(self, arms):
        """Host diagnostic: closed-gripper press on the bare table at a grid of offsets around site A (is the pass-through local or everywhere?)."""
        out = {}
        for arm in arms:
            A, _ = self.site(arm); rows = []; base = A['ctrl'][2] - PINCH_Z; self.grip(arm, 'close')
            for dx in self.cfg.get('table_sweep_dx', (-.03, 0., .03)):
                for dy in (0.,):
                    def one():
                        x, y = float(A['ctrl'][0] + dx), float(A['ctrl'][1] + dy)
                        a = self.move(arm, [x, y, base + .06], A['q']); b = self.move(arm, [x, y, base + .005], None, 'contact_approach')
                        c = self.move(arm, [x, y, base - .010], None, 'contact_approach'); tip = self.tip_point(arm)
                        row = {'dx_mm': dx*1000, 'dy_mm': dy*1000, 'status': [a[0], b[0], c[:2]], 'tip_xy': [round(float(v), 4) for v in tip[:2]],
                               'measured_tip_above_table_mm': round(float(tip[2] - self.table_z)*1000, 2)}
                        try: self.ch.hold_measured([arm], gripper=False)
                        except Exception: pass
                        self.delta(arm, [0, 0, .06]); return row
                    self.trial(rows, one, arm)
            self.grip(arm, 'open'); out[arm] = rows
        return out

    def plan_robot_diff(self, arms):
        """Host diagnostic: authored physics differences between the two robot instances, joints touching the table, articulation roots."""
        import omni.usd
        from pxr import Usd, UsdPhysics
        stage = omni.usd.get_context().get_stage(); per = {}; joints = []; roots = []
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            if prim.IsA(UsdPhysics.Joint):
                j = UsdPhysics.Joint(prim); b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]; b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
                if 'Table' in str(b0 + b1) or not b0 or not b1 or 'base_link' in str(b0 + b1):
                    joints.append({'path': path, 'type': prim.GetTypeName(), 'body0': b0, 'body1': b1, 'collisionEnabled': str(j.GetCollisionEnabledAttr().Get()),
                                   'excludeFromArticulation': str(j.GetExcludeFromArticulationAttr().Get()), 'enabled': str(j.GetJointEnabledAttr().Get())})
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI): roots.append({'path': path, 'attrs': {a.GetName(): str(a.Get()) for a in prim.GetAttributes() if a.HasAuthoredValue() and 'phys' in a.GetName().lower()}})
            for r in ('robot0', 'robot1'):
                tag = f'/World/envs/env_0/{r}'
                if path == tag or path.startswith(tag + '/'):
                    rel = path[len(tag):]; d = per.setdefault(r, {})
                    d[rel] = {'apis': sorted(str(x) for x in prim.GetAppliedSchemas()), 'type': prim.GetTypeName(), 'instance': prim.IsInstance(), 'proxy': prim.IsInstanceProxy(),
                              'attrs': {a.GetName(): str(a.Get())[:80] for a in prim.GetAttributes() if a.HasAuthoredValue() and ('phys' in a.GetName().lower() or 'collision' in a.GetName().lower())},
                              'rels': {x.GetName(): [str(t).replace(tag, '<robot>') for t in x.GetTargets()] for x in prim.GetRelationships() if 'phys' in x.GetName().lower() or 'collision' in x.GetName().lower()}}
        a, b = per.get('robot0', {}), per.get('robot1', {}); diff = []
        for rel in sorted(set(a) | set(b)):
            if rel not in a or rel not in b: diff.append({'only_in': 'robot0' if rel in a else 'robot1', 'prim': rel}); continue
            for key in ('apis', 'type', 'instance', 'proxy', 'rels'):
                if a[rel][key] != b[rel][key]: diff.append({'prim': rel, key: [a[rel][key], b[rel][key]]})
            for name in sorted(set(a[rel]['attrs']) | set(b[rel]['attrs'])):
                if a[rel]['attrs'].get(name) != b[rel]['attrs'].get(name) and 'xformOp' not in name: diff.append({'prim': rel, 'attr': name, 'robot0': a[rel]['attrs'].get(name), 'robot1': b[rel]['attrs'].get(name)})
        table = []
        p = stage.GetPrimAtPath('/World/envs/env_0/Table/material_0122/material_0122_0_5')
        while p and str(p.GetPath()) != '/':
            table.append({'path': str(p.GetPath()), 'apis': sorted(str(x) for x in p.GetAppliedSchemas()), 'attrs': {x.GetName(): str(x.Get())[:80] for x in p.GetAttributes() if x.HasAuthoredValue() and 'phys' in x.GetName().lower()}})
            p = p.GetParent()
        out = {'prims': [len(a), len(b)], 'diff_count': len(diff), 'diff': diff[:80], 'joints': joints, 'articulation_roots': roots, 'table_chain': table}
        save(self.run/'robot-diff.json', out); return out

    def plan_codex_replay(self, arms):
        """Host diagnostic, no physics: feed joint targets that another controller physically executed
        (Codex direct-control study) back through this harness's move_pose admission (solve_ik + path
        screen) and record what it would have refused. The other arm stays at its measured joints here,
        which differs from the source runs."""
        from collections import Counter
        from ora.environment.backends.robodojo import reach_check as rc
        from ora.environment.backends.robodojo.ik import path_screen, articulation_limits
        from ora.environment.backends.robodojo.reachability import fk_link6
        from ora.environment.backends.robodojo.sparse_motion import within_local_envelope
        from ora.environment.backends.robodojo.common import pose_error
        src = Path(self.cfg.get('codex_replay_cases') or self.run.parent.parent.parent/'_ops'/'codex-replay-20261110'/'cases.json')
        cases = json.loads(src.read_text())['cases']; budget = float(self.cfg.get('codex_replay_budget_s', 2400)); t0 = time.monotonic()
        screens = {a: path_screen(self.s, a)[0] for a in self.s.robots}; limits = {a: np.asarray(articulation_limits(self.s, a), float) for a in self.s.robots}
        rows = []; skipped = 0
        def brief(solved, reason):
            sel = solved.get('ik_selection', {}); cand = [c for c in solved.get('candidates', []) if isinstance(c, dict)]
            jt = solved.get('joint_target')
            return {'reason': reason, 'outcome': sel.get('outcome'), 'joint_delta_rad': solved.get('joint_delta_rad'),
                    'candidates': len(cand), 'rejections': dict(Counter(str(c.get('rejection')) for c in cand)),
                    'path_status': dict(Counter(str((c.get('path_clearance') or {}).get('status')) for c in cand if c.get('path_clearance'))),
                    'joint_target': None if jt is None else [round(float(x), 5) for x in jt]}
        def sdk_detail(a, q0, pose):
            # why the SDK (cuRobo) IK returned no usable seed: not converged vs converged-but-infeasible (its own collision/limit check)
            from utils.transformer import calculate_target_pose
            from ora.environment.backends.robodojo.ik import native_pose
            robot = self.s.robots[a]; planner = self.s.environment.robot_manager.ik_solver[robot.robot_name]
            target = calculate_target_pose(robot.entity_origin_pose, planner.robot_origin_pose, native_pose(pose))
            position, quaternion = planner._trans_from_world_to_base(np.asarray(planner.robot_origin_pose, dtype=np.float32), np.asarray(target, dtype=np.float32))
            position = np.asarray(position).copy() + np.asarray(planner.frame_bias); n = int(planner.ik_solver.config.num_seeds)
            res = planner.ik_solver.solve_pose(goal_tool_poses=planner._build_goal_pose(position, quaternion), current_state=planner._build_joint_state(q0), return_seeds=n)
            arr = lambda v: np.asarray(v.detach().cpu().numpy(), float).reshape(-1)
            pe, re_, ok, fe = arr(res.position_error), arr(res.rotation_error), arr(res.success) > 0, arr(res.feasible) > 0
            pt, rt = float(planner.ik_solver.config.position_tolerance), float(planner.ik_solver.config.orientation_tolerance)
            conv = (pe <= pt) & (re_ <= rt)
            return {'seeds': int(len(pe)), 'success': int(ok.sum()), 'feasible': int(fe.sum()), 'converged': int(conv.sum()), 'converged_and_infeasible': int((conv & ~fe).sum()),
                    'best_position_error_m': round(float(pe.min()), 5), 'best_rotation_error': round(float(re_.min()), 5), 'tolerances': [pt, rt]}
        for c in cases:
            if time.monotonic() - t0 > budget: skipped += 1; continue
            a = c['arm']; q0 = np.asarray(c['q_start'], float); q1 = np.asarray(c['q_target'], float); row = {k: c[k] for k in ('task', 'line', 't', 'arm')}
            try:
                pose = fk_link6(self.s, a, q1.tolist()); start_pose = fk_link6(self.s, a, q0.tolist())
                row['target_pose'] = [round(float(x), 5) for x in pose]; row['source_step_rad'] = round(float(np.max(np.abs(q1 - q0))), 4)
                lim = limits[a]; row['source_target_in_limits'] = bool(np.all(q1 >= lim[:, 0] - 1e-6) and np.all(q1 <= lim[:, 1] + 1e-6))
                ev = dict(screens[a](q0.tolist(), q1.tolist())); row['source_path_screen'] = {k: ev.get(k) for k in ('status', 'limiting_pair', 'limiting_fraction', 'min_clearance_m', 'start_clearance_m') if k in ev}
                solved, reason = rc._solve(self.s, a, pose, q0.tolist(), local=False); row['global'] = brief(solved, reason)
                if row['global']['joint_target'] is not None: row['global']['delta_to_source_rad'] = round(float(np.max(np.abs(np.asarray(row['global']['joint_target']) - q1))), 4)
                if reason == 'ik_failed': row['sdk_detail'] = sdk_detail(a, q0, pose)
                row['local_envelope'] = bool(within_local_envelope(*pose_error(pose, start_pose)))
                if row['local_envelope']:
                    solved, reason = rc._solve(self.s, a, pose, q0.tolist(), local=True); row['local'] = brief(solved, reason)
            except Exception as exc: row['error'] = repr(exc)[:300]
            rows.append(row)
            if len(rows) % 100 == 0:
                save(self.run/'codex-replay-rows.json', rows); print('REPLAY', len(rows), '/', len(cases), round(time.monotonic() - t0), 's', flush=True)
        save(self.run/'codex-replay-rows.json', rows)
        summary = {}
        for r in rows:
            t = summary.setdefault(r['task'], {'cases': 0, 'errors': 0, 'global': Counter(), 'local': Counter(), 'source_path_screen': Counter(), 'source_target_outside_limits': 0})
            t['cases'] += 1
            if 'error' in r: t['errors'] += 1; continue
            t['global'][str(r['global']['reason'])] += 1
            if 'local' in r: t['local'][str(r['local']['reason'])] += 1
            t['source_path_screen'][str(r['source_path_screen'].get('status'))] += 1
            t['source_target_outside_limits'] += not r['source_target_in_limits']
        return {'cases_file': str(src), 'cases': len(cases), 'evaluated': len(rows), 'skipped_over_budget': skipped,
                'summary': {k: {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()} for k, v in summary.items()},
                'note': 'reason None = this harness would admit the same target from the same start; other arm at bench joints'}

    def plan_ik_timing(self, arms):
        """Host timing of one move_pose admission solve: SDK (cuRobo) candidates vs candidate selection + path screens."""
        from ora.environment.backends.robodojo.ik import solve_ik, sdk_candidates, path_screen
        from ora.environment.backends.robodojo.reachability import fk_link6
        src = Path(self.cfg.get('codex_replay_cases') or self.run.parent.parent.parent/'_ops'/'codex-replay-20261110'/'cases.json')
        cases = json.loads(src.read_text())['cases'][::45]; mgr = self.s.environment.robot_manager; rows = []
        for c in cases:
            a = c['arm']; robot = self.s.robots[a]; pose = fk_link6(self.s, a, c['q_target'])
            t = time.monotonic(); sdk_candidates(mgr.ik_solver[robot.robot_name], np.asarray(c['q_start'], float), pose, robot.entity_origin_pose); sdk = time.monotonic() - t
            t = time.monotonic(); solve_ik(self.s, a, pose, current=c['q_start']); full = time.monotonic() - t
            scr = path_screen(self.s, a)[0]; t = time.monotonic(); scr(c['q_start'], c['q_target']); one = time.monotonic() - t
            rows.append({'sdk_s': sdk, 'solve_ik_s': full, 'one_path_screen_s': one, 'step_rad': float(np.max(np.abs(np.asarray(c['q_target']) - c['q_start'])))})
        rows = rows[2:]   # first calls include warm-up
        return {'cases': len(rows), **{k: stats([r[k] for r in rows]) for k in ('sdk_s', 'solve_ik_s', 'one_path_screen_s', 'step_rad')}}

    def plan_line_motion(self, arms):
        """v0.4 line executor: straight translations, wrist turns at fixed position (dip check), an unreachable target
        (partial execution), a wrist turn past the joint6 limit, a press onto the table (stall), and the composites built on it."""
        out = {}
        def path(arm):
            """Measured controlled-frame path of the last action: deviation from the straight segment and lowest point."""
            try:
                trace = json.loads((self.run/self.s.last_receipt['receipt']['control_trace']['path']).read_text())['samples']
                pts = np.array([x['measured'][arm]['pose_xyz_xyzw'][:3] for x in trace], float)
            except Exception as exc: return {'trace_error': repr(exc)}
            if len(pts) < 2: return {'samples': len(pts)}
            a, b = pts[0], pts[-1]; d = b - a; L = float(np.linalg.norm(d))
            off = np.linalg.norm(np.cross(pts - a, d/L), axis=1) if L > 1e-4 else np.linalg.norm(pts - a, axis=1)
            return {'samples': len(pts), 'ticks': len(pts), 'length_mm': round(L*1000, 1), 'max_off_line_mm': round(float(off.max())*1000, 2),
                    'dip_below_both_ends_mm': round(float(min(a[2], b[2]) - pts[:, 2].min())*1000, 2)}
        def do(arm, label, target, q, interaction):
            t0 = time.monotonic(); p0 = self.pose(arm)
            tgt = {'position_mode': 'absolute', 'position_m': [round(float(x), 5) for x in target], 'interaction': interaction}
            if q is None: tgt['orientation_mode'] = 'hold_current'
            else: tgt.update(orientation_mode='absolute_quaternion', orientation_xyzw=[float(x) for x in q])
            res = self.call('move_pose', {'targets': {arm: tgt}})
            inner = ((res or {}).get('action_result') or {}).get('result') or {}; lm = inner.get('line_motion') or {}
            p1 = self.pose(arm)
            return {'case': label, 'interaction': interaction, 'status': inner.get('execution_status'), 'code': inner.get('failure_code'),
                    'strategy': inner.get('motion_strategy'), 'path_used': lm.get('path'), 'planned_fraction': lm.get('planned_fraction'),
                    'blocked': lm.get('blocked'), 'ik_solves': lm.get('ik_solves'), 'executed': lm.get('executed'),
                    'end_joint_margin': lm.get('end_joint_margin'), 'moved_mm': round(float(np.linalg.norm(p1[:3] - p0[:3]))*1000, 1),
                    'end_error_mm': round(float(np.linalg.norm(p1[:3] - np.asarray(target, float)))*1000, 2),
                    'wall_s': round(time.monotonic() - t0, 2), 'trace': path(arm), 'exception': (res or {}).get('bench_exception')}
        for arm in arms:
            rows = []; A, B = self.site(arm); q = A['q']; R = Rotation.from_quat(q)
            top = np.asarray(A['ctrl'], float) + [0, 0, .12]; low = np.asarray(A['ctrl'], float) + [0, 0, .05]
            inward = np.array([1. if top[0] < 0 else -1., 0., 0.])
            self.grip(arm, 'open')
            self.trial(rows, lambda: do(arm, 'to_top', top, q, 'free_space'), arm)
            for dist in (.05, .15):
                self.trial(rows, lambda: do(arm, f'lateral_{int(dist*100)}cm', top + inward*dist, None, 'precision'), arm)
                self.trial(rows, lambda: do(arm, f'lateral_back_{int(dist*100)}cm', top, None, 'free_space'), arm)
            self.trial(rows, lambda: do(arm, 'down_to_low', low, None, 'precision'), arm)
            # v0.4.8: short corrections used to be ended inside the 10 mm arrival radius after about half the commanded displacement.
            for mm in (5, 8, 11, 20):
                self.trial(rows, lambda: do(arm, f'short_{mm}mm', np.asarray(self.pose(arm)[:3], float) + inward*mm/1000., None, 'precision'), arm)
            self.trial(rows, lambda: do(arm, 'short_back_to_low', low, None, 'precision'), arm)
            # Wrist turns at a fixed low position: the stock executor could swing the hand below both ends here.
            jaw = R.as_matrix()[:, 1]
            for deg in (30, 60, -45):
                turned = (Rotation.from_rotvec(math.radians(deg)*jaw)*R).as_quat()
                self.trial(rows, lambda: do(arm, f'tilt_{deg}deg_in_place', low, turned, 'free_space'), arm)
                self.trial(rows, lambda: do(arm, f'tilt_back_from_{deg}', low, q, 'free_space'), arm)
            # Turn about the approach axis, twice by 170 degrees: the second turn runs into the joint6 range.
            approach = R.as_matrix()[:, 0]; cur = R
            for i in range(3):
                cur = Rotation.from_rotvec(math.radians(170)*approach)*cur
                self.trial(rows, lambda: do(arm, f'yaw_plus170_step{i+1}', low, cur.as_quat(), 'free_space'), arm)
            self.trial(rows, lambda: do(arm, 'back_to_top', top, q, 'free_space'), arm)
            # A target far outside the workspace along the table: expect a partial move that stops at the reach limit.
            far = top - inward*.45
            self.trial(rows, lambda: do(arm, 'unreachable_outward_45cm', far, None, 'precision'), arm)
            self.trial(rows, lambda: do(arm, 'back_to_top_2', top, q, 'free_space'), arm)
            # Press onto the table with closed jaws: expect a stall, not "reached".
            self.grip(arm, 'close')
            press = np.asarray(A['ctrl'], float) + [0, 0, -.03]
            self.trial(rows, lambda: do(arm, 'press_3cm_below_contact_pose', press, None, 'contact_approach'), arm)
            self.wait(3)
            def after_press():
                return {'case': 'after_press', 'tip_z_above_table_mm': round(float(self.tip_point(arm)[2] - self.table_z)*1000, 2)}
            self.trial(rows, after_press, arm)
            self.trial(rows, lambda: do(arm, 'retreat_to_top', top, None, 'precision'), arm)
            self.grip(arm, 'open')
            def composite_carry():
                t0 = time.monotonic(); c0 = self.s._clock()
                r = self.call('carry_to', {'arm': arm, 'position_m': [round(float(x), 4) for x in top + inward*.12]})
                return {'case': 'carry_to_12cm', 'reached': r.get('reached'), 'remaining_m': r.get('remaining_m'), 'steps': r.get('steps'),
                        'wall_s': round(time.monotonic() - t0, 2), 'sim_s': round((self.s._clock() - c0)*.004, 2), 'trace': path(arm)}
            self.trial(rows, composite_carry, arm)
            self.trial(rows, lambda: do(arm, 'return_top', top, q, 'free_space'), arm)
            save(self.run/f'line-motion-rows-{arm}.json', rows); out[arm] = rows
        self.home()
        return out

    def plan_stop_conditions(self, arms):
        """Host check of the execution channel's stop conditions (T2 step 5 regression): cancel after N control ticks, the
        per-action tick deadline and the wall-clock deadline, on arm moves through the line executor, a joint-space return,
        a two-arm move, the gripper, a wait and two composites. Each row keeps what the channel returned, how many physics
        steps ran, where the arm was when the action ended and how far its joints moved during the next 20 held ticks, then
        whether an ordinary move works afterwards. Cancel counts are control ticks and the shortened deadlines are set for
        one call only (module constants restored right after), so every case repeats exactly; wall time decides nothing
        except in the wall_limit=0 case, where the first check already stops the action."""
        import formal_execution as fe
        out = {'tick_deadline_mode': bool(getattr(self.ch, 'tick_deadline', None)),
               'limits': {'action_tick_limit': fe.ACTION_TICK_LIMIT, 'action_wall_limit_s': fe.ACTION_WALL_LIMIT_S}}
        def joints(arm):
            e = self.ee(arm); return np.asarray(e['arm_joint_qpos'], float), np.asarray(e.get('gripper_finger_qpos', []), float)
        def brief(res):
            res = res or {}; r = res.get('action_result') or {}; i = r.get('result') or {}
            row = {'state': r.get('state'), 'status': i.get('execution_status'), 'code': i.get('failure_code'), 'steps': r.get('executed_physics_steps'),
                   'strategy': i.get('motion_strategy'), 'exception': res.get('bench_exception')}
            row.update({k: res.get(k) for k in ('reached', 'remaining_m', 'stop_reason', 'grip_state', 'gripper_opened', 'retreated', 'released', 'reason', 'skipped', 'refused') if k in res})
            if isinstance(res.get('stages'), list):
                row['stages'] = [[x.get('stage'), x.get('execution_status') or x.get('status'), x.get('failure_code')] for x in res['stages'] if isinstance(x, dict)]
            identifier = r.get('action_id')
            if identifier:
                try: row['query_state'] = self.ch.query(identifier).get('state')
                except Exception as exc: row['query_state'] = repr(exc)
            return row
        def case(arm, label, name, args, cancel=None, tick_limit=None, wall_limit=None, inner=False, watch=None):
            watch = watch or [arm]; saved = fe.ACTION_TICK_LIMIT, fe.ACTION_WALL_LIMIT_S
            p0 = {a: self.pose(a) for a in watch}; c0 = self.s.backend.physics_step()
            try:
                if tick_limit is not None: fe.ACTION_TICK_LIMIT = tick_limit
                if wall_limit is not None: fe.ACTION_WALL_LIMIT_S = wall_limit
                self.ch.cancel_after_ticks = cancel
                res = self.call(name, args, inner=inner)
            finally:
                self.ch.cancel_after_ticks = None; fe.ACTION_TICK_LIMIT, fe.ACTION_WALL_LIMIT_S = saved
            c1 = self.s.backend.physics_step(); p1 = {a: self.pose(a) for a in watch}; j1 = {a: joints(a) for a in watch}
            self.wait(20)
            p2 = {a: self.pose(a) for a in watch}; j2 = {a: joints(a) for a in watch}
            row = {'case': label, 'tool': name, 'cancel_after_ticks': cancel, 'tick_limit': tick_limit, 'wall_limit_s': wall_limit,
                   'result': brief(res), 'physics_steps': int(c1 - c0), 'ended': {}, 'held_20_ticks': {}}
            for a in watch:
                row['ended'][a] = {'moved_mm': round(float(np.linalg.norm(p1[a][:3] - p0[a][:3]))*1000, 3), 'pose': [round(float(x), 6) for x in p1[a]],
                                   'arm_joints': [round(float(x), 6) for x in j1[a][0]], 'fingers_mm': [round(float(x)*1000, 3) for x in j1[a][1]]}
                row['held_20_ticks'][a] = {'max_joint_change_rad': round(float(np.max(np.abs(j2[a][0] - j1[a][0]))), 6),
                                           'position_change_mm': round(float(np.linalg.norm(p2[a][:3] - p1[a][:3]))*1000, 3),
                                           'max_finger_change_mm': round(float(np.max(np.abs(j2[a][1] - j1[a][1])))*1000, 3) if len(j1[a][1]) else None}
            return row
        def target(xyz, q=None, interaction='precision'):
            tgt = {'position_mode': 'absolute', 'position_m': [round(float(x), 5) for x in xyz], 'interaction': interaction}
            if q is None: tgt['orientation_mode'] = 'hold_current'
            else: tgt.update(orientation_mode='absolute_quaternion', orientation_xyzw=[float(x) for x in q])
            return tgt
        tops = {}
        for arm in arms:
            rows = []; A, _ = self.site(arm); q = A['q']; R = Rotation.from_quat(q)
            top = np.asarray(A['ctrl'], float) + [0, 0, .12]; inward = np.array([1. if top[0] < 0 else -1., 0., 0.]); tops[arm] = (top, q)
            side = top + inward*.10; low = top - [0, 0, .08]
            def back(rows=rows, arm=arm, top=top, q=q):
                rows[-1]['move_afterwards'] = self.move(arm, top, q)
            def run(label, name, args, **kw):
                self.trial(rows, lambda: case(arm, label, name, args, **kw), arm)
                try: back()
                except Exception as exc: rows[-1]['move_afterwards'] = repr(exc)
                save(self.run/f'stop-conditions-rows-{arm}.json', rows)
            self.grip(arm, 'open')
            rows.append({'case': 'to_top', 'status': self.move(arm, top, q)})
            lateral = {'targets': {arm: target(side)}}   # 10 cm toward the other arm; on B601 the straight line ends early by itself (kept as the reference row)
            run('reference_lateral_10cm_not_stopped', 'move_pose', lateral)
            run('cancel_1_lateral_precision', 'move_pose', lateral, cancel=1)
            run('cancel_4_lateral_precision', 'move_pose', lateral, cancel=4)
            run('cancel_3_lateral_free_space', 'move_pose', {'targets': {arm: target(side, None, 'free_space')}}, cancel=3)
            run('tick_limit_3_down_8cm', 'move_pose', {'targets': {arm: target(low)}}, tick_limit=3)
            run('wall_limit_0_lateral', 'move_pose', lateral, wall_limit=0.)
            turned = (Rotation.from_rotvec(math.radians(30)*R.as_matrix()[:, 1])*R).as_quat()
            run('cancel_3_tilt_30deg_in_place', 'move_pose', {'targets': {arm: target(top, turned, 'free_space')}}, cancel=3)
            run('cancel_3_recover_home', 'recover_pose', {'targets': {arm: 'home'}}, cancel=3)
            run('cancel_5_wait_20', 'wait_ticks', {'ticks': 20}, cancel=5)
            run('cancel_1_close', 'set_gripper', {'targets': {arm: 'close'}}, cancel=1, inner=True)
            # The arm moves after a cancelled close must keep the fingers where they stopped (old mechanism check).
            def after_close():
                f0 = joints(arm)[1]; s = self.delta(arm, [0, 0, .025]); f1 = joints(arm)[1]
                return {'case': 'arm_move_after_cancelled_close', 'status': s, 'max_finger_change_mm': round(float(np.max(np.abs(f1 - f0)))*1000, 3)}
            self.trial(rows, after_close, arm)
            rows.append({'case': 'open_after_cancelled_close', 'status': self.grip(arm, 'open')}); self.move(arm, top, q)
            run('cancel_3_close', 'set_gripper', {'targets': {arm: 'close'}}, cancel=3, inner=True)
            rows.append({'case': 'open_again', 'status': self.grip(arm, 'open')})
            run('cancel_6_carry_to_12cm', 'carry_to', {'arm': arm, 'position_m': [round(float(x), 4) for x in top + inward*.12]}, cancel=6)
            run('cancel_2_grasp_and_verify', 'grasp_and_verify', {'arm': arm, 'lift_m': .03, 'hold_ticks': 4}, cancel=2)
            rows.append({'case': 'open_after_grasp', 'status': self.grip(arm, 'open')})
            run('tick_limit_3_carry_to_12cm', 'carry_to', {'arm': arm, 'position_m': [round(float(x), 4) for x in top + inward*.12]}, tick_limit=3)
            save(self.run/f'stop-conditions-rows-{arm}.json', rows); out[arm] = rows
        if len(arms) >= 2:
            # Two arms in one action go through the stock executor (one segment per arm), not the line executor.
            rows = []; pair = list(arms[:2])
            for a in pair: self.move(a, *tops[a])
            both = {'targets': {a: {'position_mode': 'delta', 'translation_m': [0., 0., -.04], 'position_frame': 'world',
                                    'orientation_mode': 'hold_current', 'interaction': 'precision'} for a in pair}}
            for label, kw in (('reference_two_arm_down_4cm_not_stopped', {}), ('cancel_2_two_arm_down_4cm', {'cancel': 2}), ('tick_limit_2_two_arm_down_4cm', {'tick_limit': 2})):
                self.trial(rows, lambda: case(pair[0], label, 'move_pose', both, watch=pair, **kw))
                rows[-1]['move_afterwards'] = [self.move(a, *tops[a]) for a in pair]
            save(self.run/'stop-conditions-rows-two-arm.json', rows); out['two_arm'] = rows
        self.home()
        return out

    def plan_first_moves(self, arms):
        """v0.4.3: the free-space moves from the home pose that stalled on link3/link5 contact in the v0.4.1 batch (commands taken
        from push_T, sweep_blocks, insert_tubes and arrange_largest_number runs), each followed by a return home. Right arm: mirrored."""
        cases = (('push_T_first', [-.32, -.23, .86], [0, .70710678, 0, .70710678]),
                 ('sweep_first', [-.32, .04, 1.25], [.05452788, .27129434, .53909891, .7954863]),
                 ('tubes_first', [-.28, .15, 1.2], [0, 0, .70710678, .70710678]),
                 ('arrange_first', [-.3897, -.1735, .88], [0, .70710678, 0, .70710678]))
        out = {}
        for arm in arms:
            rows = []
            for label, pos, quat in cases:
                if arm == 'right':
                    # Mirror in the cell's YZ plane; the jaw axis sign is flipped so the result is a proper rotation (symmetric jaws).
                    M = np.diag([-1., 1., 1.]); mirrored = M @ Rotation.from_quat(quat).as_matrix() @ np.diag([1., -1., 1.])
                    pos, quat = [-pos[0], pos[1], pos[2]], [float(v) for v in Rotation.from_matrix(mirrored).as_quat()]
                def case():
                    t0 = time.monotonic(); c0 = self.s._clock(); q0 = [round(float(v), 3) for v in self.ee(arm).get('arm_joint_qpos', [])]
                    res = self.call('move_pose', {'targets': {arm: {'position_mode': 'absolute', 'position_m': pos, 'orientation_mode': 'absolute_quaternion',
                                                                     'orientation_xyzw': quat, 'interaction': 'free_space'}}})
                    inner = ((res or {}).get('action_result') or {}).get('result') or {}; lm = inner.get('line_motion') or {}
                    return {'case': label, 'status': inner.get('execution_status'), 'code': inner.get('failure_code'), 'action_id': inner.get('action_id'),
                            'path_used': lm.get('path'), 'planned_fraction': lm.get('planned_fraction'), 'detour': lm.get('detour'),
                            'blocked': lm.get('blocked'), 'alternatives': lm.get('alternatives'), 'executed': lm.get('executed'),
                            'start_joints': q0, 'end_joints': [round(float(v), 3) for v in ((inner.get('after') or {}).get(arm) or {}).get('arm_joint_qpos', [])],
                            'ticks': (self.s._clock() - c0)//10, 'wall_s': round(time.monotonic() - t0, 2), 'exception': (res or {}).get('bench_exception')}
                self.trial(rows, case, arm)
                def back():
                    t0 = time.monotonic(); c0 = self.s._clock(); st = self.home()
                    return {'case': label + '_home', 'status': st[0], 'code': st[1], 'end_joints': [round(float(v), 3) for v in self.ee(arm).get('arm_joint_qpos', [])],
                            'ticks': (self.s._clock() - c0)//10, 'wall_s': round(time.monotonic() - t0, 2)}
                self.trial(rows, back, arm)
            save(self.run/f'first-moves-rows-{arm}.json', rows); out[arm] = rows
        return out

    def plan_truth_todos(self, arms):
        """scene_truth_todos export check: files written, mesh sizes of the gauge blocks against their known dimensions, resting height against the table."""
        t0 = time.monotonic(); r = self.call('scene_read_all', {}, inner=True); first = time.monotonic() - t0
        t0 = time.monotonic(); r2 = self.call('scene_read_all', {}, inner=True); second = time.monotonic() - t0
        if r.get('bench_exception'): return {'error': r['bench_exception']}
        folder = self.t.publisher.public/'task'/'scene_read_all'
        files = sorted(str(p.relative_to(folder)) + f' ({p.stat().st_size} B)' for p in folder.rglob('*') if p.is_file())
        rows = []
        for o in r.get('objects', []):
            g = o.get('actual_geometry') or {}; now = g.get('world_now') or {}
            rows.append({'label': o['label'], 'type': o.get('type'), 'metadata_extents': ((o.get('geometry') or {}).get('aligned_bbox') or {}).get('extents'),
                         'physics_size': o.get('physics_size'), 'mesh_extents': (g.get('collider_bbox_object_frame_m') or {}).get('extents'),
                         'meshes': g.get('meshes'), 'shapes': g.get('analytic_shapes'), 'lowest_z_minus_table_mm': None if 'lowest_z_m' not in now else round((now['lowest_z_m'] - self.table_z)*1000, 2),
                         'bodies': len(g.get('bodies_and_joints') or []), 'usda': bool(g.get('usda_file')), 'error': g.get('error')})
        return {'first_call_s': round(first, 2), 'second_call_s': round(second, 2), 'export_errors': r.get('export_errors'), 'files': len(files), 'file_list': files[:80],
                'static_groups': {k: {kk: v.get(kk) for kk in ('meshes', 'vertices', 'analytic_shapes')} for k, v in (r.get('static_scene') or {}).items()},
                'robots': {k: {kk: v.get(kk) for kk in ('meshes', 'vertices', 'root_prim')} for k, v in ((r.get('robots') or {}).get('geometry') or {}).items()},
                'objects': rows, 'table': r.get('table'), 'env_origin': r.get('env_origin_stage_m')}

    def plan_reach_grid(self, arms):
        """Robot-only endpoint reach grid over the table for layout fitting: which fingertip poses each arm can hold, per orientation
        family, with the smallest joint-limit margin. Used offline to compare robot base placements (a base shift is a shift of the query)."""
        import pinch_tools
        cfg = self.cfg.get('reach_grid') or {}
        step = float(cfg.get('step_m', .05)); heights = cfg.get('heights_above_table_m', [.02, .12, .22])
        xs = np.arange(-.75, .7501, step); ys = np.arange(-.45, .4001, step); out = {}
        for arm in arms:
            base = np.asarray(self.s.robots[arm].entity_origin_pose[:3], float); check = pinch_tools.endpoint_checker(self.s, arm); rows = []; t0 = time.monotonic(); solves = 0
            for x in xs:
                for y in ys:
                    if np.hypot(x - base[0], y - base[1]) > .78: continue
                    for h in heights:
                        tip = [float(x), float(y), float(self.table_z + h)]; hit = {}
                        for label, q in pinch_tools.families(base[:2], tip[:2]):
                            solves += 1
                            r = check([*pinch_tools.ee_for_tip(tip, q), *q])
                            if r is not None: hit[label] = r['joint_margin_rad']
                        rows.append([round(float(x), 3), round(float(y), 3), h, hit])
            out[arm] = {'base_xyz': base.round(4).tolist(), 'points': len(rows), 'solves': solves, 'seconds': round(time.monotonic() - t0, 1)}
            save(self.run/f'reach-grid-{arm}.json', {'arm': arm, 'base_xyz': base.tolist(), 'base_pose': [float(v) for v in self.s.robots[arm].entity_origin_pose],
                 'table_z': self.table_z, 'step_m': step, 'heights_above_table_m': heights, 'families': [l for l, _ in pinch_tools.families(base[:2], [0., 0.])],
                 'rows': rows, 'note': 'fingertip position; endpoint-only (joint limits, self and other-arm clearance at home); robot only'})
        return out

    def plan_reach_timing(self, arms):
        """v0.4 endpoint-only reach_map: wall time per IK solve near and far from the current pose."""
        out = {}
        for arm in arms:
            A, _ = self.site(arm); rows = []
            for dx in (0., .1, .2):
                x = float(A['xy'][0] + (dx if A['xy'][0] < 0 else -dx)); y = float(A['xy'][1])
                for z in (.78, .90):
                    t0 = time.monotonic()
                    r = self.call('reach_map', {'arm': arm, 'x_range_m': [x - .02, x + .02], 'y_range_m': [y, y], 'fingertip_z_m': self.table_z - .765 + z, 'step_m': .02}, inner=True)
                    rows.append({'dx': dx, 'z': z, 'wall_s': round(time.monotonic() - t0, 3), 'solves': r.get('ik_solves'),
                                 'admitted': sum(len(p.get('admitted') or []) for p in r.get('points', [])), 'points': len(r.get('points', [])),
                                 'check': bool(r.get('check')), 'exception': r.get('bench_exception')})
            out[arm] = {'rows': rows, 'seconds_per_solve': stats([x['wall_s']/max(x['solves'] or 1, 1) for x in rows])}
        return out

    def plan_tracking(self, arms):
        out = {}
        for arm in arms:
            A, B = self.site(arm); rows = []
            lateral = (B['xy'] - A['xy']) if B is not None else np.array([0., .08]); lateral = np.r_[lateral/np.linalg.norm(lateral), 0.]
            start = A['ctrl'] + [0, 0, .10]
            def leg(target, label, interaction, q):
                t0 = time.monotonic(); c0 = self.s._clock()
                s = self.move(arm, target, q, interaction)
                errs = [float(np.linalg.norm(self.pose(arm)[:3] - target))]
                for _ in range(3): self.wait(1); errs.append(float(np.linalg.norm(self.pose(arm)[:3] - target)))
                dz = float(self.pose(arm)[2] - target[2])
                return {'leg': label, 'interaction': interaction, 'status': s, 'error_mm_after_0_1_2_3_ticks': [round(e*1000, 3) for e in errs],
                        'z_error_mm': round(dz*1000, 3), 'action_sim_s': round(s[2]*.004, 3) if isinstance(s[2], (int, float)) else 'unknown', 'wall_s': round(time.monotonic() - t0, 2)}
            self.grip(arm, 'open'); self.trial(rows, lambda: leg(start, 'to_start', 'free_space', A['q']), arm)
            for interaction in ('free_space', 'precision'):
                for d in (.02, .05, .10, .20):
                    for name, direction in (('lateral', lateral), ('up', np.array([0., 0., 1.]))):
                        if name == 'up' and d > .10: continue
                        self.trial(rows, lambda: dict(leg(start + d*direction, f'{name}_{int(d*100)}cm_out', interaction, None), distance_m=d), arm)
                        self.trial(rows, lambda: dict(leg(start, f'{name}_{int(d*100)}cm_back', interaction, None), distance_m=d), arm)
            # loaded: the heaviest gauge held, same 10 cm lateral leg; z error is payload sag
            loaded = []
            for gid in ('m100', 'm400'):
                def one():
                    row = self.pick(arm, gid, A, lift=.08)
                    if row['lifted']:
                        row['legs'] = [dict(leg(start + .10*lateral, 'loaded_lateral_10cm_out', 'precision', None)),
                                       dict(leg(start, 'loaded_lateral_10cm_back', 'precision', None))]
                        g, _, _ = self.gauges.pose(gid); row['held_after'] = bool(g[2] > self.table_z + .04)
                    self.drop(arm, gid); return row
                self.trial(loaded, one, arm, gid)
            okr = [r for r in rows if r.get('status') and r['status'][0] in OK]
            out[arm] = {'rows': rows, 'loaded': loaded,
                        'error_mm_by_settle_ticks': [stats([r['error_mm_after_0_1_2_3_ticks'][k] for r in okr]) for k in range(4)],
                        'failed_legs': [(r['leg'], r['interaction'], r['status'][:2]) for r in rows if r.get('status') and r['status'][0] not in OK]}
            self.home()
        return out

    def plan_repeat_cycle(self, arms, n=6):
        out = {}
        for arm in arms:
            A, B = self.site(arm); rows = []
            if B is None: out[arm] = {'error': 'no second site'}; continue
            for i in range(n):
                def one():
                    t0 = time.monotonic(); c0 = self.s._clock()
                    rng = np.random.default_rng(1000 + i)
                    row = self.pick(arm, 'm100', A, lift=.06, jitter=None if i == 0 else (rng.uniform(-.004, .004), rng.uniform(-.005, .005), math.radians(rng.uniform(-8, 8)))); row['cycle'] = i
                    if not row['lifted']: self.drop(arm, 'm100'); return row
                    g, _, _ = self.gauges.pose('m100'); offset = g[:2] - self.tip_point(arm)[:2]; yaw0 = self.yaw('m100')
                    p = self.call('place_and_release', {'arm': arm, 'target_xy': [float(B['xy'][0]), float(B['xy'][1])],
                                                        'support_surface_z_m': float(self.table_z), 'clearance_m': .004, 'held_below_fingertip_m': PINCH_Z})
                    self.wait(5); g2, _, tilt = self.gauges.pose('m100'); expected = B['xy'] + offset
                    row.update(released=p.get('gripper_opened', p.get('released')), stop_reason=p.get('stop_reason'), abort_reason=p.get('reason'),
                               xy_error_mm=round(float(np.linalg.norm(g2[:2] - expected))*1000, 2),
                               xy_error_vs_target_mm=round(float(np.linalg.norm(g2[:2] - B['xy']))*1000, 2),
                               in_hand_offset_mm=round(float(np.linalg.norm(offset))*1000, 2), final_tilt_deg=round(tilt, 1), upright=bool(tilt < 15),
                               yaw_change_deg=round(abs((self.yaw('m100') - yaw0 + 180) % 360 - 180), 1),
                               cycle_sim_s=round((self.s._clock() - c0)*.004, 1), cycle_wall_s=round(time.monotonic() - t0, 1))
                    self.keep_current()
                    if p.get('gripper_opened', p.get('released')) is False: self.drop(arm, 'm100')
                    else: self.gauges.park('m100')
                    return row
                self.trial(rows, one, arm, 'm100')
            good = [r for r in rows if r.get('gripper_opened', r.get('released')) and r.get('upright')]
            out[arm] = {'rows': rows, 'success': len(good), 'trials': len(rows), 'xy_error_mm': stats([r['xy_error_mm'] for r in good]),
                        'cycle_sim_s': stats([r.get('cycle_sim_s') for r in good]), 'cycle_wall_s': stats([r.get('cycle_wall_s') for r in good])}
            self.home()
        return out

    def yaw(self, gid):
        _, q, _ = self.gauges.pose(gid)
        return math.degrees(Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler('zyx')[0])

    def plan_camera_check(self, arms):
        """Known orange fin -> pixels -> depth -> world with the published calibration, against the gauge's true pose."""
        from PIL import Image
        from formal_io import read_depth_bytes
        spots = []
        for arm in ('left', 'right'):
            try:
                A, B = self.site(arm); spots += [c['xy'] for c in (A, B) if c is not None]
            except Exception: pass
        self.home(); rows = []; gid = 'w40'
        for k, xy in enumerate(spots):
            for yaw in (0., math.pi/2):
                def one():
                    self.gauges.place(gid, xy, yaw); self.wait(3)
                    self.call('observe', {}); oid = self.pub.current['observation_id']; g, _, _ = self.gauges.pose(gid)
                    row = {'spot': k, 'yaw_deg': round(math.degrees(yaw)), 'gauge_xy': g[:2].round(4).tolist(), 'cameras': {}}
                    for cam_dir in sorted((self.pub.public/'observations'/oid).iterdir()):
                        if not (cam_dir/'calibration.json').exists(): continue
                        cal = json.loads((cam_dir/'calibration.json').read_text())
                        depth = read_depth_bytes((cam_dir/'depth.npz').read_bytes())
                        rgb = np.asarray(Image.open(cam_dir/'rgb.jpg').convert('RGB'), float)[:depth.shape[0], :depth.shape[1]]
                        r, gch, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
                        mask = (r > 110) & (r > 1.25*gch) & (gch > 1.3*b) & np.isfinite(depth) & (depth > 0)
                        v, u = np.nonzero(mask)
                        if len(u) < 30: row['cameras'][cam_dir.name] = {'pixels': int(len(u))}; continue
                        z = depth[v, u]; rays = np.linalg.solve(np.asarray(cal['intrinsic_cv'], float), np.vstack([u, v, np.ones_like(u)]).astype(float))*z
                        pts = (np.asarray(cal['cam2world_cv'], float) @ np.vstack([rays, np.ones(len(u))]))[:3].T
                        near = pts[np.linalg.norm(pts[:, :2] - g[:2], axis=1) < .08]
                        if len(near) < 30: row['cameras'][cam_dir.name] = {'pixels': int(len(u)), 'near_gauge': int(len(near))}; continue
                        top = float(np.percentile(near[:, 2], 95)); true_top = float(g[2] + cg.BASE_H + cg.FIN_H)
                        row['cameras'][cam_dir.name] = {'pixels': int(len(near)), 'centroid_xy_error_mm': round(float(np.linalg.norm(near[:, :2].mean(0) - g[:2]))*1000, 2),
                                                        'top_height_error_mm': round((top - true_top)*1000, 2),
                                                        'max_distance_from_fin_mm': round(float(np.percentile(np.linalg.norm(near[:, :2] - g[:2], axis=1), 99))*1000, 1)}
                    self.keep_current(); return row
                self.trial(rows, one, None, gid)
        self.gauges.park(gid)
        cams = sorted({c for r in rows for c in r.get('cameras', {})})
        return {'rows': rows, 'per_camera': {c: {'seen': sum(1 for r in rows if 'centroid_xy_error_mm' in r.get('cameras', {}).get(c, {})),
                                                 'centroid_xy_error_mm': stats([r['cameras'][c].get('centroid_xy_error_mm') for r in rows if c in r.get('cameras', {})]),
                                                 'top_height_error_mm': stats([r['cameras'][c].get('top_height_error_mm') for r in rows if c in r.get('cameras', {})])} for c in cams}}


def plan_names():
    """The calibration plans that exist (methods Bench.plan_<name>)."""
    return sorted(name[5:] for name in vars(Bench) if name.startswith('plan_') and callable(getattr(Bench, name)))


def unknown_plans(plans):
    known = set(plan_names())
    return [p for p in plans if p not in known]


def outcome(plans, result):
    """What the calibration report says about the check itself (v0.4.32, Codex review F07). `passed` means every
    requested plan exists, was run and returned without raising; it says nothing about the measured values, and a refusal
    or a miss measured inside a plan is a result, not an error."""
    errors = {k: v['result'].get('error') for k, v in result.items()
              if k != '_meta' and isinstance(v, dict) and isinstance(v.get('result'), dict) and v['result'].get('error')}
    not_run = [p for p in plans if p not in result]
    return {'plan_errors': errors, 'plans_not_run': not_run, 'passed': not errors and not not_run,
            'passed_means': 'every requested calibration plan was run and returned without raising; not a judgement of the measured values'}


def run_calibration(run, session, publisher, tools, channel, recorder, cfg):
    bench = Bench(run, session, publisher, tools, channel, cfg); out = {}; started = time.monotonic()
    arms = list(cfg.get('calibration_arms') or ['left', 'right'])
    for plan in cfg['calibration_plans']:
        t0 = time.monotonic(); c0 = session._clock()
        try:
            if not hasattr(bench, 'plan_' + plan): raise ValueError(f'unknown calibration plan {plan!r}; known: ' + ', '.join(plan_names()))
            out[plan] = getattr(bench, 'plan_' + plan)(arms)
        except Exception: out[plan] = {'error': traceback.format_exc()}
        out[plan] = {'result': out[plan], 'wall_s': round(time.monotonic() - t0, 1), 'sim_s': round((session._clock() - c0)*.004, 1)}
        save(run/'calibration-results.json', out); print('PLAN', plan, out[plan]['wall_s'], 's', flush=True)
        print('PHASES', json.dumps({k: [v[0], round(v[1], 1)] for k, v in bench.phase.items()}), 'calls', bench.n_calls, flush=True)
        try: bench.home()
        except Exception: pass
    bench.prune()
    out['_meta'] = {'robot': bench.p['id'], 'arms': arms, 'tool_calls': bench.n_calls, 'wall_s': round(time.monotonic() - started, 1),
                    'tool_wall_s': {k: {'calls': v[0], 'mean_s': round(v[1]/max(1, v[0]), 2)} for k, v in bench.tool_wall.items()},
                    'phase_wall_s': {k: {'calls': v[0], 'total_s': round(v[1], 1), 'mean_s': round(v[1]/max(1, v[0]), 3)} for k, v in bench.phase.items()},
                    'physics_device': session.config.get('physics_device'), 'table_z_m': bench.table_z,
                    'sites': {a: {'A': s[0]['xy'].round(4).tolist(), 'B': None if s[1] is None else s[1]['xy'].round(4).tolist(),
                                  'approach_z': s[0]['approach_z']} for a, s in bench.sites.items()}}
    save(run/'calibration-results.json', out)
    return out
