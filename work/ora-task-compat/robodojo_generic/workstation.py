"""Table plane used by the executor (dip rule) and by the planner world, with its source stated (v0.4.9).

Until v0.4.8 both read the running scene in every mode: `line_motion.install` took the table top from `scene_truth`
(since v0.4.5) and the planner slab took the table thickness from the composed scene config. A run without
`privileged_scene_info` must not depend on hidden scene state, so it now uses the declared cell constant below. Truth runs
keep reading the scene. The value is recorded in `config.json` (`table_plane`) and in `motion-options.json`.

The declared constant is a description of the evaluation cell, not a measurement and not ground truth of a particular
episode. A real cell needs its own measured value (`table_plane_override` in the run config, with its own source text).
"""

#: Table centre height the upstream planner is built with (RoboDojo env/robot_manager/robot_manager.py: `0.74 - root_z`).
UPSTREAM_PLANNER_TABLE_Z_M = .74

DECLARED = {
    'kind': 'declared_cell_constant',
    'table_top_z_m': .765,
    'table_thickness_m': .05,
    'frame': 'episode-local, metres',
    'source': 'RoboDojo evaluation cell description: table slab centre 0.74 m (the constant the upstream planner is built with) '
              'and thickness 0.05 m. Identical in every readable layout under Eval_Layout/RoboDojo/arx_x5/0 (2,525 files; the 110 '
              'without a Table entry use the scene default with the same numbers), checked 2026-11-11 by test_v049.py. '
              'Not read from the running scene, not a measurement.',
}


def declared(config=None):
    """Table plane for runs without scene truth. `table_plane_override` replaces the numbers and must name its own source."""
    plane = dict(DECLARED)
    override = (config or {}).get('table_plane_override')
    if override:
        if not override.get('source') or override.get('table_top_z_m') is None:
            raise ValueError('table_plane_override needs table_top_z_m and source')
        plane.update(kind='run_config_override', table_top_z_m=float(override['table_top_z_m']), source=str(override['source']))
        if override.get('table_thickness_m') is not None: plane['table_thickness_m'] = float(override['table_thickness_m'])
    return plane


def for_config(config):
    """What a run with this config uses, known before the simulator starts (written into config.json)."""
    if config.get('privileged_scene_info') and config.get('task') == 'match_and_pick_from_conveyor':
        return {'kind': 'no_scene_table', 'table_top_z_m': None, 'frame': 'episode-local, metres',
                'source': 'RoboDojo conveyor cell uses a moving belt; no global table plane'}
    if config.get('privileged_scene_info'):
        return {'kind': 'scene_truth', 'table_top_z_m': None, 'frame': 'episode-local, metres',
                'source': 'running scene (layout table record and Table scale); truth run, value in motion-options.json'}
    return declared(config)


def planner_top_offset_m(config):
    """Height to add to the upstream planner table argument so the slab top sits on the table top. None = take the
    thickness from the composed scene (truth runs, unchanged behaviour)."""
    if config.get('privileged_scene_info'): return None
    return float(declared(config)['table_top_z_m']) - UPSTREAM_PLANNER_TABLE_Z_M


def resolve(session):
    """Table plane for the executor of a live session. Reads the scene only in a truth run."""
    config = session.config
    if not config.get('privileged_scene_info'): return declared(config)
    import truth_tools
    table = truth_tools.scene_truth(session, {}).get('table')
    height = table.get('height') if isinstance(table, dict) else None
    if height is None and config.get('task') == 'match_and_pick_from_conveyor':
        return for_config(config)
    return {'kind': 'scene_truth', 'table_top_z_m': None if height is None else float(height), 'frame': 'episode-local, metres',
            'source': 'running scene layout table record (truth run)'}


# --- E1: table plane estimated from this run's own head-camera depth (v0.4.9) -------------------------------------------
# Uses only what the policy also receives: the head depth image and its per-observation calibration. The result is an
# estimate; it is never called truth. Its error against the scene is evaluated offline by the host (table_plane_eval.py).

def _world_points(depth, intrinsic, cam2world, stride):
    import numpy as np
    depth = np.asarray(depth, np.float64)[::stride, ::stride]
    K = np.asarray(intrinsic, float); T = np.asarray(cam2world, float)
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]] * stride
    ok = np.isfinite(depth) & (depth > .05) & (depth < 5.)
    z = depth[ok]; x = (u[ok] - K[0, 2]) / K[0, 0] * z; y = (v[ok] - K[1, 2]) / K[1, 1] * z   # depth = distance to image plane
    return np.stack([x, y, z], 1) @ T[:3, :3].T + T[:3, 3]


def estimate_from_depth(depth, intrinsic, cam2world, *, stride=2, bin_m=.002, inlier_m=.006, min_fraction=.08, max_tilt_deg=5.,
                        expected_z=None, search_m=.10):
    """Largest near-horizontal plane in the head camera's depth image.

    Step 1: histogram of world heights (2 mm bins), densest height; with `expected_z` (the declared table height) only
    heights within `search_m` of it are candidates, so the floor or a shelf cannot be taken for the table. Step 2:
    least-squares plane refit over the points within `inlier_m` of the current plane (tilt allowed), up to 12 rounds. Returns None-valued fields with a `refused` reason
    when the plane holds too small a part of the image or is tilted more than `max_tilt_deg` from the calibration's vertical.
    `spread_m` is 1.4826 x the median absolute residual of the inliers (a robust standard deviation), not an error bound
    against the real table: an error in the camera calibration shifts the estimate by the same amount and is not visible here."""
    import numpy as np
    points = _world_points(depth, intrinsic, cam2world, stride)
    out = {'kind': 'depth_estimate', 'frame': 'episode-local, metres', 'table_top_z_m': None, 'points': int(len(points)),
           'method': f'height histogram ({bin_m * 1000:.0f} mm bins) then least-squares plane refit, inliers within {inlier_m * 1000:.0f} mm'}
    if len(points) < 2000: return {**out, 'refused': 'too_few_valid_depth_points'}
    heights = points[:, 2]; low = np.floor(heights.min() / bin_m) * bin_m
    counts = np.bincount(((heights - low) / bin_m).astype(int))
    smooth = np.convolve(counts, np.ones(3), 'same')
    if expected_z is not None:
        centres = low + (np.arange(len(smooth)) + .5) * bin_m; smooth = np.where(np.abs(centres - float(expected_z)) <= search_m, smooth, 0)
        out['search_window_m'] = [round(float(expected_z) - search_m, 4), round(float(expected_z) + search_m, 4)]
        if smooth.max() <= 0: return {**out, 'refused': 'no_surface_near_declared_table_height'}
    peak = low + (int(smooth.argmax()) + .5) * bin_m
    normal = np.array([0., 0., 1.]); offset = float(peak)          # plane: normal . p = offset
    for _ in range(12):
        previous = (normal.copy(), offset)
        near = np.abs(points @ normal - offset) < inlier_m
        if near.sum() < 500: return {**out, 'refused': 'plane_lost_during_refit'}
        centre = points[near].mean(0); _, _, vt = np.linalg.svd(points[near] - centre, full_matrices=False)
        normal = vt[2] * (1. if vt[2][2] > 0 else -1.); offset = float(normal @ centre)
        if abs(offset - previous[1]) < 2e-5 and float(np.abs(normal - previous[0]).max()) < 2e-5: break
    near = np.abs(points @ normal - offset) < inlier_m; residual = points[near] @ normal - offset
    tilt = float(np.degrees(np.arccos(np.clip(normal[2], -1., 1.)))); fraction = float(near.mean())
    centre = points[near].mean(0)
    out.update(inliers=int(near.sum()), inlier_fraction=round(fraction, 4), tilt_from_vertical_deg=round(tilt, 3),
               spread_m=round(float(1.4826 * np.median(np.abs(residual - np.median(residual)))), 5),
               plane_normal=[round(float(v), 6) for v in normal], plane_centre_m=[round(float(v), 4) for v in centre],
               extent_xy_m=[[round(float(points[near][:, i].min()), 3), round(float(points[near][:, i].max()), 3)] for i in (0, 1)])
    if fraction < min_fraction: return {**out, 'refused': 'largest_horizontal_plane_too_small'}
    if tilt > max_tilt_deg: return {**out, 'refused': 'plane_tilted_against_calibration_vertical'}
    out['table_top_z_m'] = round(float(centre[2]), 5)               # height of the plane at the middle of what was seen
    return out


def estimate_from_observation(folder, expected_z=None):
    """`folder` = public/observations/<id>/head (depth.npz + calibration.json), the files the policy itself receives."""
    import json, time
    from pathlib import Path
    import numpy as np
    folder = Path(folder); calibration = json.loads((folder / 'calibration.json').read_text())
    started = time.monotonic()
    plane = estimate_from_depth(np.load(folder / 'depth.npz')['depth'], calibration['intrinsic_cv'], calibration['cam2world_cv'], expected_z=expected_z)
    plane.update(compute_seconds=round(time.monotonic() - started, 3), observation=folder.parent.name, camera='head',
                 calibration_source=calibration.get('source'), physical_independent_calibration=calibration.get('physical_independent_calibration'),
                 source='largest near-horizontal plane in this run\'s head-camera depth image, using the published per-observation '
                        'camera calibration. An estimate, not ground truth.')
    return plane


def apply_estimate(session, head_folder):
    """Estimate the table plane from one published head observation and, if the run asked for it, use it for the dip rule.
    Returns the record written to table-plane-estimate.json (host file). Never raises: a failed estimate is recorded."""
    config = session.config; requested = config.get('table_plane_source') or 'declared'
    try: estimate = estimate_from_observation(head_folder, expected_z=declared(config)['table_top_z_m'])
    except Exception as exc:
        estimate = {'kind': 'depth_estimate', 'table_top_z_m': None, 'refused': f'{type(exc).__name__}: {str(exc)[:160]}'}
    report = {'requested_source': requested, 'estimate': estimate, 'used_for_dip_rule': False,
              'planner_table_slab': 'declared cell constant or, in a truth run, the scene (built before the first observation)'}
    usable = estimate.get('table_top_z_m') is not None
    options = getattr(getattr(session, 'backend', None), 'motion', None)   # T2 step 9: the executor's declared options
    if requested == 'depth_estimate' and not config.get('privileged_scene_info') and options is not None and options.installed:
        if usable:
            estimate['table_top_z_m'] = float(estimate['table_top_z_m']); options.set_table_plane(estimate); report['used_for_dip_rule'] = True
        else:
            report['fallback'] = 'estimate refused; dip rule keeps the declared cell constant'
    report['executor_table_top_z_m'] = options.table_top_z_m if options is not None else None
    report['executor_table_plane_kind'] = ((options.table_plane if options is not None else None) or {}).get('kind')
    return report
