"""Offline test a): relative pose between consecutive wrist-camera shots of recorded task runs.

Reference = the camera pose published with each shot (in simulation: end-effector pose x fixed mount, no error).
IMU = synthesised from the recorded arm motion with a stated noise model.  Depth = as recorded (noise-free) or
degraded with a stated stereo noise model.  Results go to the Test container only.
"""
import sys, json, time, pathlib, argparse, copy
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE)]
import numpy as np
from adapters.harness_recorded import RecordedRun, camera_static_mask
from adapters import sim_imu
import imu_models
from se3 import inv_T, rot_angle, pose_to_T
from relative_pose import estimate_relative_pose

ap = argparse.ArgumentParser()
ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--max-pairs', type=int, default=40); ap.add_argument('--min-cm', type=float, default=0.3); ap.add_argument('--max-cm', type=float, default=35.)
ap.add_argument('--max-rot-deg', type=float, default=45.)
args = ap.parse_args()
out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
CONFIGS = [('depth_only|clean', None, 'none'), ('imu_bmi055_datasheet|clean', 'bmi055_datasheet', 'none'),
           ('depth_only|d405_like', None, 'd405_like'), ('imu_bmi055_datasheet|d405_like', 'bmi055_datasheet', 'd405_like'),
           ('imu_d435i_allan_calibrated|d405_like', 'd435i_allan_calibrated', 'd405_like')]
rows = []; t_start = time.time()
for run_dir in args.runs:
    run = RecordedRun(run_dir); ids = run.frame_ids(); name = '/'.join(pathlib.Path(run_dir).parts[-2:]); traces = sim_imu.action_traces(run_dir)
    for arm, cam in (('left', 'left_wrist'), ('right', 'right_wrist')):
        n = 0; prev = None; prev_i = None
        for i, oid in enumerate(ids):
            f = run.frame(oid, cam)
            if f is None: continue
            if prev is None: prev = f; prev_i = i; continue
            fa, fb, ia = prev, f, prev_i; prev = f; prev_i = i
            ref = inv_T(fa.T_world_cam) @ fb.T_world_cam
            cm = float(np.linalg.norm(ref[:3, 3])) * 100; deg = float(np.degrees(rot_angle(ref[:3, :3])))
            if not (args.min_cm <= cm <= args.max_cm) or deg > args.max_rot_deg : continue
            if n >= args.max_pairs: break
            n += 1
            mask = camera_static_mask(fa, fb); fa.self_mask = mask; fb.self_mask = mask
            mount = inv_T(pose_to_T(run.robot_state(fa.frame_id)['end_effectors'][arm]['pose_xyz_xyzw'])) @ fa.T_world_cam
            ts, Ts, tinfo = sim_imu.camera_trajectory(traces, run.packets, ia, i, arm, fa, fb, mount)
            base = {'run': name, 'camera': cam, 'a': fa.frame_id, 'b': fb.frame_id, 'true_translation_cm': round(cm, 2), 'true_rotation_deg': round(deg, 2),
                    'interval_s': round(fb.t - fa.t, 2), 'trajectory_samples': int(len(ts)), 'trajectory_source': tinfo['source'], 'motion_s': round(float(ts[-1]), 2), 'self_mask_fraction': round(float(mask.mean()), 3),
                    'median_depth_m': round(float(np.nanmedian(np.where(fa.valid(), fa.depth, np.nan))), 3)}
            for label, imu_name, depth_name in CONFIGS:
                rng = np.random.default_rng(abs(hash((fa.frame_id, fb.frame_id, label))) % 2 ** 32)
                A = imu_models.degrade_depth(fa, imu_models.DEPTH_NOISE[depth_name], rng); B = imu_models.degrade_depth(fb, imu_models.DEPTH_NOISE[depth_name], rng)
                series = noise = None
                if imu_name and len(ts) >= 3:
                    noise = imu_models.MODELS[imu_name]; series = sim_imu.synthesize(ts, Ts, noise, rng)
                t0 = time.time()
                try:
                    r = estimate_relative_pose(A, B, series, ts[0] if series else None, ts[-1] if series else None, noise, ref, rng=np.random.default_rng(0))
                    row = dict(base, config=label, status=r['status'], source=r['T_ab_source'], rot_err_deg=r['vs_reference']['rotation_deg'],
                               trans_err_mm=r['vs_reference']['translation_m'] * 1e3, overlap=r.get('icp', {}).get('overlap'), agree=r.get('icp', {}).get('agree_fraction'),
                               contradict=r.get('icp', {}).get('contradict_fraction'), weak_dirs=len(r.get('uncertainty', {}).get('weak_translation_directions', [])),
                               formal_trans_sigma_mm=(float(np.max(r['uncertainty']['translation_sigma_m'])) * 1e3 if 'uncertainty' in r else None),
                               imu_rot_err_deg=r['vs_reference'].get('imu_only_rotation_deg'), gyro_rot_err_deg=r['vs_reference'].get('gyro_only_rotation_deg'),
                               imu_dead_reckoning_err_mm=(r['vs_reference'].get('imu_dead_reckoning_translation_m') or np.nan) * 1e3,
                               imu_dead_reckoning_zupt_err_mm=(r['vs_reference'].get('imu_dead_reckoning_zupt_translation_m') or np.nan) * 1e3,
                               imu_sigma_deg=(float(np.max(r['imu']['sigma_deg'])) if 'imu' in r else None), wall_s=round(time.time() - t0, 2))
                except Exception as exc:
                    row = dict(base, config=label, status='exception', error=f'{type(exc).__name__}: {exc}'[:200])
                rows.append(row)
        print(name, cam, 'pairs', n, f'{time.time() - t_start:.0f}s', flush=True)

def summ(sel):
    ok = [r for r in sel if r.get('status') in ('ok', 'degenerate', 'low_overlap', 'inconsistent')]
    good = [r for r in ok if r['trans_err_mm'] < 10 and r['rot_err_deg'] < 2]
    q = lambda k, p, src: (round(float(np.nanpercentile([r[k] for r in src if r.get(k) is not None], p)), 3) if any(r.get(k) is not None for r in src) else None)
    return {'pairs': len(sel), 'within_10mm_2deg': len(good), 'status_ok': sum(r.get('status') == 'ok' for r in sel),
            'status_ok_but_wrong': sum(r.get('status') == 'ok' and not (r['trans_err_mm'] < 10 and r['rot_err_deg'] < 2) for r in sel),
            'trans_err_mm_median': q('trans_err_mm', 50, ok), 'trans_err_mm_p90': q('trans_err_mm', 90, ok), 'rot_err_deg_median': q('rot_err_deg', 50, ok), 'rot_err_deg_p90': q('rot_err_deg', 90, ok),
            'good_only_trans_err_mm_median': q('trans_err_mm', 50, good), 'good_only_trans_err_mm_p90': q('trans_err_mm', 90, good),
            'good_only_rot_err_deg_median': q('rot_err_deg', 50, good),
            'imu_only_rot_err_deg_median': q('imu_rot_err_deg', 50, sel), 'imu_only_rot_err_deg_p90': q('imu_rot_err_deg', 90, sel),
            'imu_dead_reckoning_err_mm_median': q('imu_dead_reckoning_err_mm', 50, sel), 'imu_dead_reckoning_err_mm_p90': q('imu_dead_reckoning_err_mm', 90, sel),
            'imu_dead_reckoning_zupt_err_mm_median': q('imu_dead_reckoning_zupt_err_mm', 50, sel), 'imu_dead_reckoning_zupt_err_mm_p90': q('imu_dead_reckoning_zupt_err_mm', 90, sel)}
summary = {}
for label, _, _ in CONFIGS:
    sel = [r for r in rows if r['config'] == label]
    summary[label] = {'all': summ(sel), 'move_under_3cm': summ([r for r in sel if r['true_translation_cm'] < 3]),
                      'move_3_to_12cm': summ([r for r in sel if 3 <= r['true_translation_cm'] < 12]), 'move_over_12cm': summ([r for r in sel if r['true_translation_cm'] >= 12])}
meta = {'runs': args.runs, 'reference': 'camera pose published with each shot (simulated renderer = end-effector pose x fixed mount, no error)',
        'imu': 'synthetic, from recorded per-tick end-effector poses; noise models in imu_models.py', 'depth': 'recorded simulated depth (noise-free) or degraded by the stated model',
        'self_mask': 'pixels with equal depth in both shots and nearer than 0.22 m are treated as the gripper / held object',
        'configs': [c[0] for c in CONFIGS], 'imu_model_sources': {k: v.sources for k, v in imu_models.MODELS.items()}, 'depth_noise': imu_models.DEPTH_NOISE,
        'pair_filter': {'min_cm': args.min_cm, 'max_cm': args.max_cm, 'max_rot_deg': args.max_rot_deg}, 'wall_s': round(time.time() - t_start, 1)}
(out / 'pairs.json').write_text(json.dumps(rows, indent=1, default=float))
(out / 'summary.json').write_text(json.dumps({'meta': meta, 'summary': summary}, indent=1, default=float))
for k, v in summary.items():
    print(k)
    for b, s in v.items(): print('   ', b, {x: s[x] for x in ('pairs', 'within_10mm_2deg', 'status_ok', 'status_ok_but_wrong', 'trans_err_mm_median', 'trans_err_mm_p90', 'rot_err_deg_median', 'good_only_trans_err_mm_median', 'good_only_trans_err_mm_p90', 'imu_only_rot_err_deg_median', 'imu_dead_reckoning_err_mm_median', 'imu_dead_reckoning_zupt_err_mm_median')})
