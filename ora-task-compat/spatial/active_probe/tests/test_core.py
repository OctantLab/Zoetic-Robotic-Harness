"""Offline checks with known answers (synthetic scene; no simulator, no recorded data). Run: python -B tests/test_core.py"""
import sys, pathlib, copy, tempfile
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE)]
import numpy as np
import synthetic as syn, imu, imu_models
from se3 import inv_T, exp_so3, log_so3, make_T, rot_angle
from relative_pose import estimate_relative_pose
from blobs import table_from_world_points, extract_blobs
from probe_plan import SafetyZone, plan_push, plan_lift_rotate
from probe_analyze import analyze_probe, effort_metrics


def _move(Ta, Tb, T=1.5, n=16):
    ts = np.linspace(0, T, n); s = (1 - np.cos(np.pi * ts / T)) / 2; w = log_so3(Ta[:3, :3].T @ Tb[:3, :3])
    return ts, np.array([make_T(Ta[:3, :3] @ exp_so3(w * k), Ta[:3, 3] + k * (Tb[:3, 3] - Ta[:3, 3])) for k in s])


def test_core_imports_numpy_only():
    import ast
    allowed = {'numpy', 'dataclasses', 'xml', 'se3', 'frames', 'imu', 'registration', 'relative_pose', 'blobs', 'probe_plan', 'probe_analyze', 'kinematics', 'synthetic', 'imu_models', 'copy'}
    for name in ('se3', 'frames', 'imu', 'registration', 'relative_pose', 'blobs', 'probe_plan', 'probe_analyze', 'kinematics', 'synthetic', 'imu_models'):
        tree = ast.parse((HERE / f'{name}.py').read_text())
        for node in ast.walk(tree):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
            for m in mods: assert m.split('.')[0] in allowed, f'{name}.py imports {m}'


def test_relative_pose_with_and_without_imu():
    scene = syn.demo_scene(); Ta = syn.look_at([0.0, -0.35, 0.45], [0.02, 0.0, 0.0])
    for eye, tgt in (([0.03, -0.35, 0.45], [0.02, 0, 0]), ([0.10, -0.30, 0.42], [0.05, 0.02, 0]), ([0.25, -0.20, 0.40], [0.05, 0, 0])):
        Tb = syn.look_at(eye, tgt); fa = syn.render(scene, Ta); fb = syn.render(scene, Tb); ref = inv_T(Ta) @ Tb
        r = estimate_relative_pose(fa, fb, reference_T_ab=ref, rng=np.random.default_rng(0))
        assert r['status'] == 'ok' and r['vs_reference']['translation_m'] < 0.001 and r['vs_reference']['rotation_deg'] < 0.1, r['vs_reference']
        ts, traj = _move(Ta, Tb); noise = imu_models.MODELS['bmi055_datasheet']
        series = imu.add_noise(imu.trajectory_to_imu(ts, traj), noise, np.random.default_rng(1))
        r = estimate_relative_pose(fa, fb, series, ts[0], ts[-1], noise, ref, rng=np.random.default_rng(0))
        v = r['vs_reference']
        assert r['status'] == 'ok' and v['translation_m'] < 0.001 and v['imu_only_rotation_deg'] < 0.5, v
        assert v['imu_dead_reckoning_translation_m'] > 5 * v['translation_m']      # accelerometer-only translation is far worse


def test_relative_pose_reports_bare_table_as_undetermined():
    scene = syn.Scene([]); Ta = syn.look_at([0.0, -0.2, 0.45], [0.0, 0.0, 0.0]); Tb = syn.look_at([0.04, -0.2, 0.45], [0.04, 0.0, 0.0])
    fa = syn.render(scene, Ta); fb = syn.render(scene, Tb)
    fa.rgb = fb.rgb = None                                   # no texture either
    r = estimate_relative_pose(fa, fb, reference_T_ab=inv_T(Ta) @ Tb, rng=np.random.default_rng(0))
    assert r['status'] != 'ok' and r['uncertainty']['weak_translation_directions'], r['status']


def test_probe_plan_switch_and_safety():
    rng = np.random.default_rng(0); scene = syn.demo_scene(); head = syn.look_at([0, -0.05, 0.75], [0, 0, 0], up=(0, 1, 0))
    f = syn.render(scene, head); P, _ = f.points_world(2); table = table_from_world_points(P, rng); blobs = extract_blobs(P, table)
    tgt = min(blobs, key=lambda b: np.linalg.norm(b.centroid[:2] - scene.boxes[0].center[:2])); others = [b for b in blobs if b is not tgt]
    area = ((-0.5, 0.5), (-0.35, 0.35))
    off = plan_push(tgt, others, table, SafetyZone(keep_in_xy=area))
    assert not off.permitted and not off.steps and off.refused()[0]['check'] == 'master_switch'
    on = plan_push(tgt, others, table, SafetyZone(enabled=True, keep_in_xy=area))
    assert on.permitted and on.params['push_distance_m'] <= 0.015 and any(s.get('tag') == 'push' for s in on.steps)
    edge = plan_push(tgt, others, table, SafetyZone(enabled=True, keep_in_xy=((0.0, 0.1), (-0.02, 0.05))))
    assert not edge.permitted                               # allowed area too small for the object plus margins
    far = plan_push(tgt, others, table, SafetyZone(enabled=True, keep_in_xy=area), distance_m=0.2)
    assert far.params['push_distance_m'] <= 0.015           # request is clipped to the zone limit
    assert plan_lift_rotate(tgt, others, table, SafetyZone(enabled=True, keep_in_xy=area), angle_deg=40).params['angle_deg'] <= 10


def test_probe_analysis_cases():
    rng = np.random.default_rng(0); scene = syn.demo_scene(); noise = imu_models.DEPTH_NOISE['d435_like']
    head = syn.look_at([0, -0.05, 0.75], [0, 0, 0], up=(0, 1, 0)); side = syn.look_at([0, -0.45, 0.30], [0.03, 0, 0.02])
    shots = lambda sc: [syn.render(sc, head, depth_noise=noise, rng=rng), syn.render(sc, side, depth_noise=noise, rng=rng)]
    before = shots(scene); P = np.concatenate([f.points_world(2)[0] for f in before]); table = table_from_world_points(P, rng); blobs = extract_blobs(P, table)
    tgt = min(blobs, key=lambda b: np.linalg.norm(b.centroid[:2] - scene.boxes[0].center[:2])); others = [b for b in blobs if b is not tgt]
    zone = SafetyZone(enabled=True, keep_in_xy=((-0.5, 0.5), (-0.35, 0.35))); plan = plan_push(tgt, others, table, zone); d = np.array(plan.params['direction'])
    def run(shift, yaw=0., fall=False):
        sc = copy.deepcopy(scene); b = sc.boxes[0]; b.center = b.center + d * shift; b.yaw += np.radians(yaw)
        if fall: b.R = exp_so3([np.pi / 2, 0, 0]) @ b.rot(); b.center = np.array([b.center[0], b.center[1], b.size[1] / 2])
        return analyze_probe(before, shots(sc), tgt, table, plan, zone, others, rng=np.random.default_rng(1))
    r = run(0.010); assert r['verdict'] == 'moved_as_one_body' and abs(r['motion']['shift_along_push_m'] - 0.010) < 0.002 and r['within_safety_zone'], r['motion']
    r = run(0.008, 6.); assert abs(r['motion']['shift_norm_m'] - 0.008) < 0.002 and abs(r['motion']['turn_about_vertical_deg'] - 6) < 2, r['motion']
    r = run(0.); assert r['verdict'] == 'did_not_move' and r['motion']['shift_norm_m'] < 0.001
    r = run(0.030); assert not r['within_safety_zone'] and abs(r['motion']['shift_norm_m'] - 0.030) < 0.003
    r = run(0.010, fall=True); assert r['verdict'] == 'tilted_or_fell' and not r['within_safety_zone']
    # two touching bodies seen as one blob; only one is pushed
    sc2 = copy.deepcopy(scene); sc2.boxes.append(syn.Box(scene.boxes[0].center + np.array([0.055, 0, -0.005]), np.array([0.05, 0.05, 0.05]), 0.3, (30, 200, 200)))
    b2 = shots(sc2); bl2 = extract_blobs(np.concatenate([f.points_world(2)[0] for f in b2]), table)
    tg = min(bl2, key=lambda b: np.linalg.norm(b.centroid[:2] - scene.boxes[0].center[:2]))
    sc3 = copy.deepcopy(sc2); sc3.boxes[0].center = sc3.boxes[0].center + np.array([-0.012, 0, 0])
    pl = plan_push(tg, [b for b in bl2 if b is not tg], table, zone, direction=[-1, 0, 0], distance_m=0.012)
    r = analyze_probe(b2, shots(sc3), tg, table, pl, zone, rng=np.random.default_rng(1))
    assert r['verdict'] == 'blob_is_more_than_one_body' and abs(r['motion']['shift_norm_m'] - 0.012) < 0.003, (r['verdict'], r['motion']['shift_norm_m'])


def test_effort_metrics_detects_contact():
    t = np.arange(40) * 0.04; ph = np.array(['free'] * 20 + ['push'] * 20); rng = np.random.default_rng(0)
    tau = rng.normal(0, 0.02, (40, 6)) + [0, 3., -3., 1., 0, 0]; tau[20:, 1] += 0.8
    r = effort_metrics({'t': t, 'tau': tau, 'phase': ph}); assert r['available'] and r['contact_detected']
    r = effort_metrics({'t': t, 'tau': tau - np.r_[np.zeros((20, 6)), np.tile([0, .8, 0, 0, 0, 0], (20, 1))], 'phase': ph}); assert not r['contact_detected']


def test_realsense_folder_round_trip():
    from adapters.realsense_folder import RealSenseFolder, write_recording
    scene = syn.demo_scene(); Ta = syn.look_at([0.0, -0.35, 0.45], [0.02, 0, 0]); Tb = syn.look_at([0.05, -0.33, 0.44], [0.04, 0.01, 0])
    ts, traj = _move(Ta, Tb); noise = imu_models.MODELS['bmi085_datasheet']
    series = imu.add_noise(imu.trajectory_to_imu(ts, traj), noise, np.random.default_rng(2))
    fa = syn.render(scene, Ta, t=float(ts[0]), camera='top'); fb = syn.render(scene, Tb, t=float(ts[-1]), camera='top')
    cams = {'top': {'K': fa.K.tolist(), 'depth_scale_m': 0.0001, 'has_imu': True, 'T_cam_imu': np.eye(4).tolist(), 'mount': 'moving'}}
    with tempfile.TemporaryDirectory() as tmp:
        write_recording(tmp, cams, {'shot-a': {'top': fa}, 'shot-b': {'top': fb}}, {'top': series})
        src = RealSenseFolder(tmp); ids = src.frame_ids(); assert ids == ['shot-a', 'shot-b']
        A = src.frames(ids[0])['top']; B = src.frames(ids[1])['top']; s = src.imu('top')
        assert A.T_world_cam is None and abs(np.nanmax(np.abs(A.depth - fa.depth))) < 1e-4
        r = estimate_relative_pose(A, B, s, A.t, B.t, noise, inv_T(Ta) @ Tb, rng=np.random.default_rng(0))
        assert r['status'] == 'ok' and r['vs_reference']['translation_m'] < 0.001, r['vs_reference']


if __name__ == '__main__':
    import time
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith('test_')):
        t0 = time.time()
        try: fn(); print(f'PASS {name} ({time.time() - t0:.1f}s)')
        except Exception as exc:
            fails += 1; import traceback; print(f'FAIL {name}: {type(exc).__name__}: {str(exc)[:300]}'); traceback.print_exc(limit=2)
    print('failed' if fails else 'all passed', fails); sys.exit(1 if fails else 0)
