"""Offline statistics over recorded task runs: what do extra views add?

Uses only each run's `public/` observations (what the model itself received).
No model request, no simulator. Numbers describe the recorded captures; they
are not tied to any one scene and none of them is handed to a model.

  python -m multiview.offline_validation --root <.../generic> --out <dir> [--runs-per-task 6] [--obs-per-run 8]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np  # noqa: E402

from . import fusion, geometry as g, synthetic  # noqa: E402
from .adapters import sim_harness  # noqa: E402

EDGE_MARGIN_M = 0.08      # blobs this close to the edge of the support patch are treated as fixtures, not task objects


def _interior(result, blob):
    plane = result.plane
    u, v = g.plane_basis(plane.normal)
    inl = np.abs(plane.height(result.points)) < result.params['plane_tolerance_m']
    hull = g.convex_hull_2d(np.stack([result.points[inl] @ u, result.points[inl] @ v], axis=1))
    return bool(g.inside_convex(np.array([[blob.centroid @ u, blob.centroid @ v]]), hull, -EDGE_MARGIN_M)[0])


def analyse_observation(obs_dir, rig, noise_seed=None):
    frames = sim_harness.read_observation(obs_dir, rig=rig, pose_source='published')
    kin = sim_harness.read_observation(obs_dir, rig=rig, pose_source='kinematic')
    row = {'observation': Path(obs_dir).name, 'cameras': [f.camera for f in frames], 'pose_check': {}, 'blobs': []}
    for a, b in zip(frames, kin):
        if a.camera != 'head':
            row['pose_check'][a.camera] = {
                'position_mm': round(1000 * float(np.linalg.norm(a.T_base_cam[:3, 3] - b.T_base_cam[:3, 3])), 4),
                'rotation_deg': round(float(np.degrees(g.rotation_angle(a.T_base_cam[:3, :3].T @ b.T_base_cam[:3, :3]))), 4)}
    head = [f for f in frames if f.camera == 'head']
    if not head or len(frames) < 2:
        return row
    t0 = time.perf_counter()
    lo, hi, _ = rig.work_volume()
    region = {'region_lo_m': lo.tolist(), 'region_hi_m': hi.tolist()}
    all_views = fusion.fuse(kin, **region)                # the real-robot pose path
    row['fuse_seconds'] = round(time.perf_counter() - t0, 3)
    only_head = fusion.fuse([f for f in kin if f.camera == 'head'], **region)
    if all_views.plane is None or only_head.plane is None:
        row['no_plane'] = True
        return row
    row['plane_alignment'] = {s['camera']: s['plane_alignment'] for s in all_views.frames}
    row['head_points_dropped_as_robot_fraction'] = round(
        only_head.frames[0]['points_dropped_as_robot'] / max(1, only_head.frames[0]['points_used'] + only_head.frames[0]['points_dropped_as_robot']), 4)
    row['frames'] = {s['camera']: {k: s[k] for k in ('voxels', 'voxels_only_this_view', 'points_dropped_as_robot')} for s in all_views.frames}
    head_blobs = [(b.box_lo + b.box_hi) / 2 for b in only_head.blobs]
    for b in all_views.blobs:
        status = {v['camera']: v['status'] for v in b.views.values()}
        wrist_seen = [v for v in b.views.values() if v['camera'] != 'head' and v['status'] == 'seen']
        centre = (b.box_lo + b.box_hi) / 2
        head_alone = min((float(np.linalg.norm(centre - c)) for c in head_blobs), default=None)
        match = None
        if head_blobs:
            j = int(np.argmin([np.linalg.norm(centre - c) for c in head_blobs]))
            hb = only_head.blobs[j]
            if np.linalg.norm(centre - head_blobs[j]) < 0.05:
                match = {'voxels': hb.voxels, 'size_m': [round(float(v), 4) for v in hb.box_hi - hb.box_lo],
                         'centre_shift_m': round(float(np.linalg.norm(centre - head_blobs[j])), 4)}
        row['blobs'].append({
            'interior': _interior(all_views, b), 'status': status, 'voxels': b.voxels,
            'size_m': [round(float(v), 4) for v in b.box_hi - b.box_lo], 'height_m': round(b.height_m, 4),
            'viewpoints': b.viewpoints, 'cross_view_residual_m': b.cross_view_residual_m,
            'head': next(({k: v.get(k) for k in ('voxels', 'range_m', 'mm_per_pixel')} for v in b.views.values() if v['camera'] == 'head'), None),
            'best_wrist': max(({k: v.get(k) for k in ('camera', 'voxels', 'range_m', 'mm_per_pixel')} for v in wrist_seen),
                              key=lambda v: v['voxels'], default=None),
            'head_only_fusion': match, 'nearest_head_only_blob_m': head_alone})
    if noise_seed is not None and any(b['best_wrist'] and b['head'] and b['head']['voxels'] >= 4 and b['interior'] for b in row['blobs']):
        row['noise'] = noise_trial(kin, all_views, noise_seed, region)
    return row


def noise_trial(frames, reference, seed, region):
    """Add the assumed stereo noise to every view and compare head-only with all views,
    against the noise-free fusion of the same capture (a reference estimate, not scene data)."""
    import dataclasses
    rng = np.random.default_rng(seed)
    noisy = [dataclasses.replace(f, depth_m=synthetic.stereo_like_noise(f.depth_m, f.K, rng)) for f in frames]
    out = {'model': 'assumed: sigma = z^2 * 0.08 px / (fx * 0.05 m), edge and random holes, 1 mm steps', 'blobs': []}
    results = {'head_only': fusion.fuse([f for f in noisy if f.camera == 'head'], **region),
               'all_views': fusion.fuse(noisy, **region)}
    for b in reference.blobs:
        seen_w = any(v['camera'] != 'head' and v['status'] == 'seen' for v in b.views.values())
        seen_h = any(v['camera'] == 'head' and v['status'] == 'seen' for v in b.views.values())
        if not (seen_w and seen_h):
            continue
        centre, size = (b.box_lo + b.box_hi) / 2, b.box_hi - b.box_lo
        entry = {'size_m': [round(float(v), 4) for v in size]}
        for name, r in results.items():
            best = None
            for nb in r.blobs:
                d = float(np.linalg.norm((nb.box_lo + nb.box_hi) / 2 - centre))
                if best is None or d < best[0]:
                    best = (d, nb)
            if best is None or best[0] > max(0.05, float(np.max(size))):
                entry[name] = None
            else:
                entry[name] = {'centre_error_m': round(best[0], 4),
                               'size_error_m': round(float(np.max(np.abs((best[1].box_hi - best[1].box_lo) - size))), 4),
                               'height_error_m': round(abs(best[1].height_m - b.height_m), 4)}
        out['blobs'].append(entry)
    out['noise_sigma_at_1m_m'] = {s['camera']: s.get('depth_noise_sigma_at_1m_m') for s in results['all_views'].frames}
    return out


def analyse_run(args):
    run, obs_per_run, noise = args
    run = Path(run)
    out = {'run': run.name, 'task': run.parent.name, 'observations': []}
    try:
        out['robot'] = robot_label(run)
        obs = sim_harness.list_observations(run)
        if len(obs) < 2:
            return out
        rig = sim_harness.estimate_rig(obs[0], run)
        pick = sorted(set(np.linspace(0, len(obs) - 1, min(obs_per_run, len(obs))).round().astype(int)))
        for k, i in enumerate(pick):
            try:
                out['observations'].append(analyse_observation(obs[i], rig, noise_seed=(k if noise else None)))
            except Exception as error:            # one unreadable observation must not hide the rest
                out['observations'].append({'observation': obs[i].name, 'error': repr(error)})
    except Exception as error:
        out['error'] = repr(error)
    return out


def robot_label(run):
    """Which robot a run used, from the robot design published to the model."""
    try:
        source = json.loads((Path(run) / 'public/robot/geometry-index.json').read_text()).get('source', '')
    except (OSError, ValueError):
        return None
    return 'arx_x5' if 'X5' in source else 'b601' if 'B601' in source else 'other'


def select_runs(root, runs_per_task, robots):
    chosen = []
    for task in sorted(p for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith(('_', 'delivery', 'resource', 'seed', 'handoff', 'RoboDojo'))):
        by_robot = {}
        for run in sorted(task.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            robot = robot_label(run) if run.is_dir() else None
            if robot in robots and (run / 'public/observations').is_dir() and (run / 'public/robot/design/robot.urdf').exists():
                by_robot.setdefault(robot, []).append(run)
        for robot, runs in by_robot.items():
            chosen += runs[:runs_per_task]
    return chosen


def pct(values, qs=(50, 90, 100)):
    values = [v for v in values if v is not None]
    return None if not values else [round(float(v), 4) for v in np.percentile(values, qs)] + [len(values)]


def summarise(rows):
    obs = [o for r in rows for o in r['observations'] if 'blobs' in o and 'error' not in o]
    S = {'runs': len(rows), 'runs_with_error': sum('error' in r for r in rows), 'observations_analysed': len(obs),
         'observation_errors': sum('error' in o for r in rows for o in r['observations']),
         'by_robot': {}}
    for robot in sorted({r.get('robot') for r in rows if r.get('robot')}):
        ro = [o for r in rows if r.get('robot') == robot for o in r['observations'] if 'blobs' in o and 'error' not in o]
        blobs = [b for o in ro for b in o['blobs'] if b['interior']]
        wrist = lambda b: b['best_wrist'] is not None
        head = lambda b: b['status'].get('head') == 'seen'
        both = [b for b in blobs if wrist(b) and head(b)]
        wrist_only = [b for b in blobs if wrist(b) and not head(b)]
        pose = [(v['position_mm'], v['rotation_deg']) for o in ro for v in o['pose_check'].values()]
        align = [a for o in ro for cam, a in (o.get('plane_alignment') or {}).items() if cam != 'head' and a and 'tilt_deg' in a]
        noise = [b for o in ro if 'noise' in o for b in o['noise']['blobs']]
        S['by_robot'][robot] = {
            'tasks': sorted({r['task'] for r in rows if r.get('robot') == robot}),
            'runs': sum(r.get('robot') == robot for r in rows), 'observations': len(ro),
            'kinematic_vs_published_wrist_pose': {'position_mm_p50_p90_max_n': pct([p[0] for p in pose]),
                                                  'rotation_deg_p50_p90_max_n': pct([p[1] for p in pose])},
            'observations_where_a_wrist_sees_an_interior_blob': sum(any(wrist(b) for b in o['blobs'] if b['interior']) for o in ro),
            'observations_where_a_wrist_sees_enough_table_to_align': sum(
                any(cam != 'head' and a and 'tilt_deg' in a for cam, a in (o.get('plane_alignment') or {}).items()) for o in ro),
            'head_view_fraction_covered_by_robot_p50_p90_max_n': pct([o.get('head_points_dropped_as_robot_fraction') for o in ro]),
            'interior_blobs': len(blobs),
            'interior_blobs_head_only': sum(head(b) and not wrist(b) for b in blobs),
            'interior_blobs_head_and_wrist': len(both),
            'interior_blobs_wrist_only': len(wrist_only),
            'wrist_only_head_status': {k: sum(b['status'].get('head') == k for b in wrist_only)
                                       for k in sorted({b['status'].get('head') for b in wrist_only})},
            'head_and_wrist': {
                'cross_view_residual_mm_p50_p90_max_n': pct([1000 * b['cross_view_residual_m'] for b in both if b['cross_view_residual_m'] is not None]),
                'fused_voxels_over_head_voxels_p50_p90_max_n': pct([b['voxels'] / b['head']['voxels'] for b in both if b['head'] and b['head']['voxels']]),
                'head_mm_per_pixel_p50_p90_max_n': pct([b['head']['mm_per_pixel'] for b in both if b['head'] and b['head'].get('mm_per_pixel')]),
                'wrist_mm_per_pixel_p50_p90_max_n': pct([b['best_wrist']['mm_per_pixel'] for b in both]),
                'centre_shift_vs_head_only_mm_p50_p90_max_n': pct([1000 * b['head_only_fusion']['centre_shift_m'] for b in both if b['head_only_fusion']]),
                'box_size_change_vs_head_only_mm_p50_p90_max_n': pct([1000 * float(np.max(np.abs(np.array(b['size_m']) - np.array(b['head_only_fusion']['size_m']))))
                                                                     for b in both if b['head_only_fusion']])},
            'plane_alignment_wrist_vs_reference': {'tilt_deg_p50_p90_max_n': pct([a['tilt_deg'] for a in align]),
                                                   'abs_shift_mm_p50_p90_max_n': pct([1000 * abs(a['shift_m']) for a in align])},
            'fuse_seconds_p50_p90_max_n': pct([o.get('fuse_seconds') for o in ro]),
            'assumed_noise_trial': None if not noise else {
                'blobs': len(noise),
                'lost_head_only': sum(b['head_only'] is None for b in noise),
                'lost_all_views': sum(b['all_views'] is None for b in noise),
                **{'%s_%s_mm_p50_p90_max_n' % (name, key): pct([1000 * b[name][key] for b in noise if b[name]])
                   for name in ('head_only', 'all_views') for key in ('centre_error_m', 'size_error_m', 'height_error_m')}}}
    return S


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True, help='directory holding <task>/<run>/public/observations')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--runs-per-task', type=int, default=6)
    p.add_argument('--obs-per-run', type=int, default=8)
    p.add_argument('--robots', nargs='*', default=['b601', 'arx_x5'])
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--noise', action='store_true', help='also run the assumed-noise comparison')
    a = p.parse_args(argv)
    runs = select_runs(a.root, a.runs_per_task, a.robots)
    a.out.mkdir(parents=True, exist_ok=True)
    print('runs selected:', len(runs), flush=True)
    from multiprocessing import Pool
    rows = []
    with Pool(a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(analyse_run, [(str(r), a.obs_per_run, a.noise) for r in runs])):
            rows.append(row)
            if (i + 1) % 10 == 0:
                print('done', i + 1, flush=True)
    rows.sort(key=lambda r: (r['task'], r['run']))
    (a.out / 'per-run.json').write_text(json.dumps(rows, indent=1) + '\n')
    summary = summarise(rows)
    summary['inputs'] = {'root': str(a.root), 'runs_per_task': a.runs_per_task, 'obs_per_run': a.obs_per_run,
                         'robots': a.robots, 'edge_margin_m': EDGE_MARGIN_M, 'data': 'public observations only'}
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    sys.exit(main())
