"""Command line for the multi-view capture-and-fusion prototype.

  python -m multiview fuse   --run <task run dir> [--obs ID ...] [--last N] --out <dir>
  python -m multiview plan   --run <task run dir> --arm left --target X Y Z --radius R
  python -m multiview export --run <task run dir> [--obs ID ...] --out <folder>
  python -m multiview fuse-folder --folder <recorded folder> --out <dir>

Run from work/ora-task-compat/spatial/ (or put that directory on PYTHONPATH).
Reads only `<run>/public/`. Write experiment output inside the Test container.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import fusion, render, view_planner
from .adapters import real_robot, sim_harness


def _save_image(path, array, quality=85):
    from PIL import Image
    Image.fromarray(array).save(path, quality=quality)


def _select(run, obs_ids, last):
    all_obs = sim_harness.list_observations(run)
    if not all_obs:
        raise SystemExit('no observations under %s' % run)
    if obs_ids:
        by_name = {d.name: d for d in all_obs}
        missing = [o for o in obs_ids if o not in by_name]
        if missing:
            raise SystemExit('unknown observation ids: %s' % missing)
        return [by_name[o] for o in obs_ids]
    return all_obs[-last:] if last else all_obs[:1]


def write_result(out, frames, result, extra=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    image, layout = render.collage(frames, result)
    _save_image(out / 'collage.jpg', image)
    summary = result.summary()
    summary['collage'] = layout
    summary.update(extra or {})
    (out / 'fusion.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n')
    np.savez_compressed(out / 'cloud.npz', points=result.points.astype(np.float32),
                        colors=result.colors if result.colors is not None else np.zeros((0, 3), np.uint8),
                        view_mask=result.view_mask, blob=result.blob_of_point.astype(np.int16))
    return summary


def _region(rig, whole_scene):
    """Limit fusion to what the arms can reach, so a floor or far wall cannot pass for the work surface."""
    if whole_scene or not rig.arms:
        return {}
    lo, hi, _ = rig.work_volume()
    return {'region_lo_m': [float(v) for v in lo], 'region_hi_m': [float(v) for v in hi]}


def cmd_fuse(a):
    obs = _select(a.run, a.obs, a.last)
    rig = sim_harness.estimate_rig(obs[0], Path(a.run))
    frames = []
    for d in obs:
        frames += sim_harness.read_observation(d, a.cameras, rig, a.pose_source, not a.no_robot_filter)
    params = _region(rig, a.whole_scene)
    if a.voxel:
        params['voxel_m'] = a.voxel
    result = fusion.fuse(frames, **params)
    summary = write_result(a.out, frames, result, {'input': {
        'run': str(a.run), 'observations': [d.name for d in obs], 'pose_source': a.pose_source,
        'mode': 'sensor-only inputs: public RGB-D, calibration and robot readings of this task run'}})
    _print(summary, a.out)


def cmd_plan(a):
    obs = _select(a.run, [a.obs] if a.obs else None, 1)[0]
    rig = sim_harness.estimate_rig(obs, Path(a.run))
    arm = rig.arms[a.arm]
    q, _, _ = sim_harness.arm_state(obs, a.arm)
    other = [n for n in rig.arms if n != a.arm]
    other_points = []
    for n in other:
        qo, _, _ = sim_harness.arm_state(obs, n)
        other_points += list(rig.arms[n].arm.link_points(qo, rig.arms[n].T_ref_base).values())
    import json as _json
    cal = _json.loads((obs / arm.camera / 'calibration.json').read_text())
    target = np.array(a.target)
    existing = [T[:3, 3] - target for T in rig.fixed_cameras.values()]
    # What this observation's own cameras measured: used to keep the camera clear and the line of sight open.
    frames = sim_harness.read_observation(obs, rig=rig, pose_source='kinematic')
    result = fusion.fuse(frames, **_region(rig, False))
    occupied, min_height = None, a.min_height
    if result.plane is not None and not a.ignore_measured_surfaces:
        occupied = result.points[result.plane.height(result.points) > 0.015]
        if min_height is None:
            min_height = float(result.plane.offset) if abs(result.plane.normal[2]) > 0.99 else None
    plan = view_planner.plan_views(arm, np.array(cal['intrinsic_cv']), tuple(cal['image_size']), target, a.radius, q,
                                   existing_view_dirs=existing, up=rig.up, other_arm_points=other_points,
                                   min_height_m=min_height, views=a.views, occupied_points=occupied)
    plan['inputs'] = {'observation': obs.name, 'lowest_height_m': min_height,
                      'lowest_height_source': 'given' if a.min_height is not None else 'support plane estimated from this observation',
                      'measured_surface_points': 0 if occupied is None else int(len(occupied))}
    plan['move_pose_arguments'] = [sim_harness.move_pose_arguments(v) for v in plan['views']]
    text = json.dumps(plan, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + '\n')
        if plan['views']:
            # Preview each planned view from what this observation's own cameras already measured.
            K = np.array(cal['intrinsic_cv'])
            tiles = [render.preview(result, K, np.array(v['T_ref_cam']), tuple(cal['image_size']),
                                    'PLANNED VIEW %d %s' % (v['index'], arm.camera)) for v in plan['views']]
            _save_image(Path(a.out).with_suffix('.preview.jpg'), np.concatenate(tiles, axis=1))
    for v in plan['views']:
        print('view %d: elevation %.0f deg, azimuth %.0f deg, distance %.2f m, joint travel %.2f rad, %.0f deg from other views'
              % (v['index'], v['elevation_deg'], v['azimuth_deg'], v['distance_to_target_m'], v['max_joint_travel_rad'],
                 v['separation_from_other_views_deg']))
    print('reachable candidates: %d; rejected: %s' % (plan['candidates_reachable'], plan['rejected']))


def cmd_export(a):
    obs = _select(a.run, a.obs, a.last)
    rig = sim_harness.estimate_rig(obs[0], Path(a.run))
    frames, rows = [], []
    for d in obs:
        fs = sim_harness.read_observation(d, a.cameras, rig, 'published', False)
        frames += fs
        for arm in rig.arms:
            q, fingers, _ = sim_harness.arm_state(d, arm)
            rows.append({'t_s': fs[0].time_s, 'arm': arm, 'q': [float(v) for v in q], 'fingers': fingers})
    real_robot.export_recorded_folder(a.out, frames, rig, rows)
    print('wrote %d frames to %s' % (len(frames), a.out))


def cmd_fuse_folder(a):
    source = real_robot.RecordedFolderSource(a.folder)
    frames = source.capture()
    result = fusion.fuse(frames, **_region(source.rig, a.whole_scene))
    summary = write_result(a.out, frames, result, {'input': {'folder': str(a.folder), 'reader_warnings': source.warnings}})
    _print(summary, a.out)


def _print(summary, out):
    plane = summary['plane']
    print('frames: %d, fused points: %d' % (len(summary['frames']), summary['fused_points']))
    if plane:
        print('plane: offset %.4f m along normal %s, spread %.1f mm' % (plane['offset_m'], plane['normal'], plane['spread_m'] * 1000))
    for b in summary['blobs']:
        print('blob %d: centre %s size %s from %d viewpoint(s), confidence %.2f'
              % (b['id'], b['centroid_m'], b['size_m'], b['distinct_viewpoints'], b['confidence']))
    for w in summary['warnings']:
        print('warning:', w)
    print('written:', out)


def main(argv=None):
    p = argparse.ArgumentParser(prog='multiview', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fuse', help='fuse observations of one task run')
    f.add_argument('--run', type=Path, required=True)
    f.add_argument('--obs', nargs='*', help='observation ids; default: the first observation')
    f.add_argument('--last', type=int, default=0, help='use the last N observations instead')
    f.add_argument('--cameras', nargs='*')
    f.add_argument('--pose-source', choices=('published', 'kinematic'), default='kinematic')
    f.add_argument('--no-robot-filter', action='store_true')
    f.add_argument('--voxel', type=float)
    f.add_argument('--whole-scene', action='store_true', help='do not limit fusion to the arms\' reach')
    f.add_argument('--out', type=Path, required=True)
    f.set_defaults(func=cmd_fuse)
    v = sub.add_parser('plan', help='plan wrist-camera viewing poses for a region')
    v.add_argument('--run', type=Path, required=True)
    v.add_argument('--obs')
    v.add_argument('--arm', required=True)
    v.add_argument('--target', type=float, nargs=3, required=True)
    v.add_argument('--radius', type=float, default=0.08)
    v.add_argument('--views', type=int, default=3)
    v.add_argument('--min-height', type=float, help='lowest allowed height for camera and links (declared or from this run\'s own plane estimate)')
    v.add_argument('--ignore-measured-surfaces', action='store_true',
                   help='plan from robot kinematics and declared limits only (no use of this run\'s depth)')
    v.add_argument('--out', type=Path)
    v.set_defaults(func=cmd_plan)
    e = sub.add_parser('export', help='write observations as a RealSense-style recorded folder')
    e.add_argument('--run', type=Path, required=True)
    e.add_argument('--obs', nargs='*')
    e.add_argument('--last', type=int, default=0)
    e.add_argument('--cameras', nargs='*')
    e.add_argument('--out', type=Path, required=True)
    e.set_defaults(func=cmd_export)
    r = sub.add_parser('fuse-folder', help='fuse a recorded folder (real-robot layout)')
    r.add_argument('--folder', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--whole-scene', action='store_true')
    r.set_defaults(func=cmd_fuse_folder)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == '__main__':
    sys.exit(main())
