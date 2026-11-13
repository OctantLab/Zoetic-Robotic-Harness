"""Where to hold a wrist camera to look at a region. Pure Python + NumPy.

Uses only the robot's own kinematics (URDF), its camera mount, the camera
intrinsics and limits the caller declares (workspace box, lowest allowed
height, the other arm's current link positions). It reads nothing about the
scene, so a returned pose is reachable and inside the declared limits but is
NOT checked against objects: the motion layer that executes it must do its own
collision screening.
"""
import numpy as np

from . import geometry as g

DEFAULTS = {
    'views': 3,
    'elevations_deg': (35.0, 50.0, 65.0, 80.0),   # camera height angle above the horizontal, seen from the target
    'azimuth_step_deg': 30.0,
    'rolls_deg': (0.0, 90.0, 180.0, 270.0),
    'standoff_scale': (1.0, 1.35),                # multiples of the smallest distance that frames the region
    'frame_fill': 0.6,                            # the region should span at most this fraction of the image
    'sensor_range_m': (0.12, 1.2),                # usable depth range of the camera
    'limit_margin_rad': 0.05,
    'min_height_m': None,                         # lowest allowed height (along up) for camera and links
    'height_clearance_m': 0.05,
    'other_arm_clearance_m': 0.12,
    'travel_weight': 0.15,                        # rad of separation traded per rad of joint travel
    'max_candidates': 400,
    'ik_iterations': 80,
    'obstacle_clearance_m': 0.06,                 # camera, tip and links keep this far from measured surfaces
    'sight_clearance_m': 0.015,                   # the line from camera to target keeps this far from them
    'good_enough_travel_rad': 1.2,
}


def _direction(elevation, azimuth, up):
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    a = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(up, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    return np.cos(elevation) * (np.cos(azimuth) * a + np.sin(azimuth) * b) + np.sin(elevation) * up


def plan_views(arm_rig, K, image_size, target, radius, q_current, existing_view_dirs=(), up=(0.0, 0.0, 1.0),
               workspace_lo=None, workspace_hi=None, other_arm_points=(), extra_seeds=(), occupied_points=None,
               **overrides):
    """Pick a few reachable wrist-camera poses that look at `target` from different sides.

    arm_rig: rig.ArmRig with a camera mount. target, radius: centre and radius
    (m) of the region to see, in the reference frame. existing_view_dirs: unit
    vectors from the target toward cameras that already see it (e.g. the fixed
    head camera), so new views are chosen away from them.
    occupied_points: optional (N, 3) surface points the robot's own cameras
    measured in this run (not the support plane). When given, the camera, tip and
    links must keep clear of them and the line of sight to the target must not
    pass through them. Space no camera has seen is NOT known to be free.

    Returns {'views': [...], 'rejected': {reason: count}, 'limits': ...}.
    """
    p = dict(DEFAULTS)
    unknown = set(overrides) - set(p)
    if unknown:
        raise TypeError('unknown planner parameters: %s' % sorted(unknown))
    p.update(overrides)
    arm = arm_rig.arm
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    w, h = image_size
    half_fov = min(np.arctan(w / 2 / K[0, 0]), np.arctan(h / 2 / K[1, 1]))
    frame_distance = radius / np.tan(half_fov * p['frame_fill'])
    T_base_ref = g.invert(arm_rig.T_ref_base)
    T_cam_tip = g.invert(arm_rig.T_tip_cam)
    seeds = [np.asarray(q_current, dtype=np.float64)] + [np.asarray(s, dtype=np.float64) for s in extra_seeds]
    reach = _reach(arm)
    rejected, candidates = {}, []
    occupied = None
    if occupied_points is not None and len(occupied_points):
        occupied = np.asarray(occupied_points, dtype=np.float64)
        occupied = occupied[np.linalg.norm(occupied - arm_rig.T_ref_base[:3, 3], axis=1) < reach + 0.3]
        if len(occupied) > 20000:
            occupied = occupied[:: len(occupied) // 20000 + 1]
        beyond = np.linalg.norm(occupied - target, axis=1) > radius      # the thing being looked at is not an obstacle to seeing it

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    azimuths = np.radians(np.arange(0.0, 360.0, p['azimuth_step_deg']))
    for scale in p['standoff_scale']:
        distance = float(np.clip(frame_distance * scale, p['sensor_range_m'][0] + radius, p['sensor_range_m'][1] - radius))
        for elevation in np.radians(p['elevations_deg']):
            for azimuth in azimuths:
                direction = _direction(elevation, azimuth, up)
                eye = target + distance * direction
                if np.linalg.norm(eye - arm_rig.T_ref_base[:3, 3]) > reach + np.linalg.norm(arm_rig.T_tip_cam[:3, 3]):
                    reject('camera position beyond arm reach')
                    continue
                if not _inside(eye, workspace_lo, workspace_hi):
                    reject('camera position outside declared workspace')
                    continue
                if p['min_height_m'] is not None and eye @ up < p['min_height_m'] + p['height_clearance_m']:
                    reject('camera below the lowest allowed height')
                    continue
                if occupied is not None and len(occupied):
                    if np.linalg.norm(occupied - eye, axis=1).min() < p['obstacle_clearance_m']:
                        reject('camera too close to a measured surface')
                        continue
                    ray = target - eye
                    along = np.clip((occupied[beyond] - eye) @ ray / (ray @ ray), 0.0, 1.0)
                    off = np.linalg.norm(occupied[beyond] - (eye + along[:, None] * ray), axis=1)
                    if len(off) and off.min() < p['sight_clearance_m']:
                        reject('line of sight blocked by a measured surface')
                        continue
                best = None
                for roll in np.radians(p['rolls_deg']):
                    T_ref_cam = g.look_at(eye, target, up, roll)
                    T_base_tip = T_base_ref @ T_ref_cam @ T_cam_tip
                    for seed in seeds:
                        q, ok, perr, rerr = arm.ik(T_base_tip, seed, limit_margin=p['limit_margin_rad'],
                                                   iterations=p['ik_iterations'])
                        if not ok:
                            continue
                        travel = float(np.abs(q - seeds[0]).max())
                        if best is None or travel < best[0]:
                            best = (travel, q, T_ref_cam, roll, perr, rerr)
                    if best is not None and best[0] < p['good_enough_travel_rad']:
                        break                              # a short move was found; other image rolls add nothing
                if best is None:
                    reject('no inverse-kinematics solution within joint limits')
                    continue
                travel, q, T_ref_cam, roll, perr, rerr = best
                links = arm.link_points(q, arm_rig.T_ref_base)
                moving = np.array([v for k, v in links.items() if k != arm.base_link])
                if not all(_inside(pt, workspace_lo, workspace_hi) for pt in moving):
                    reject('a link leaves the declared workspace')
                    continue
                if p['min_height_m'] is not None and (moving[2:] @ up).min() < p['min_height_m'] + p['height_clearance_m']:
                    reject('a link goes below the lowest allowed height')
                    continue
                if occupied is not None and len(occupied):
                    body = np.concatenate([moving[2:], T_ref_cam[None, :3, 3]])
                    if np.linalg.norm(body[:, None] - occupied[None], axis=2).min() < p['obstacle_clearance_m']:
                        reject('a link or the tip too close to a measured surface')
                        continue
                if len(other_arm_points):
                    other = np.asarray(other_arm_points, dtype=np.float64)
                    near = np.concatenate([moving, T_ref_cam[None, :3, 3]])
                    if np.linalg.norm(near[:, None] - other[None], axis=2).min() < p['other_arm_clearance_m']:
                        reject('too close to the other arm')
                        continue
                candidates.append({'direction': direction, 'distance': distance, 'elevation': float(elevation),
                                   'azimuth': float(azimuth), 'roll': float(roll), 'q': q, 'travel': travel,
                                   'T_ref_cam': T_ref_cam, 'ik_position_error_m': perr, 'ik_rotation_error_rad': rerr})
                if len(candidates) >= p['max_candidates']:
                    break

    chosen, dirs = [], [np.asarray(d, dtype=np.float64) / np.linalg.norm(d) for d in existing_view_dirs]
    pool = list(candidates)
    while pool and len(chosen) < p['views']:
        def score(c):
            sep = min([np.arccos(np.clip(c['direction'] @ d, -1, 1)) for d in dirs], default=np.pi / 2)
            return sep - p['travel_weight'] * c['travel'], sep
        ranked = sorted(pool, key=lambda c: score(c)[0], reverse=True)
        pick = ranked[0]
        pick['separation'] = float(score(pick)[1])
        chosen.append(pick)
        dirs.append(pick['direction'])
        pool = [c for c in pool if c is not pick]

    views = []
    for i, c in enumerate(chosen):
        T_ref_tip = arm_rig.tip_pose(c['q'])            # what the solved joints actually give
        c['T_ref_cam'] = T_ref_tip @ arm_rig.T_tip_cam
        views.append({
            'index': i, 'arm': arm_rig.name, 'camera': arm_rig.camera,
            'tip_pose_xyz_xyzw': [round(float(v), 6) for v in g.matrix_to_pose(T_ref_tip)],
            'camera_pose_xyz_xyzw': [round(float(v), 6) for v in g.matrix_to_pose(c['T_ref_cam'])],
            'T_ref_cam': c['T_ref_cam'].tolist(),
            'joint_positions': [round(float(v), 6) for v in c['q']],
            'max_joint_travel_rad': round(c['travel'], 4),
            'distance_to_target_m': round(c['distance'], 4),
            'elevation_deg': round(float(np.degrees(c['elevation'])), 1),
            'azimuth_deg': round(float(np.degrees(c['azimuth'])), 1),
            'roll_deg': round(float(np.degrees(c['roll'])), 1),
            'separation_from_other_views_deg': round(float(np.degrees(c['separation'])), 1),
            'ik_position_error_m': round(c['ik_position_error_m'], 6),
            'checks': {'joint_limits': True, 'declared_workspace': workspace_lo is not None or workspace_hi is not None,
                       'lowest_height': p['min_height_m'] is not None, 'other_arm': bool(len(other_arm_points)),
                       'measured_surfaces': occupied is not None, 'unseen_space': False,
                       'scene_collision': False, 'self_collision': False}})
    return {'schema': 'zoetic.multiview-view-plan.v0', 'target_m': [round(float(v), 4) for v in target],
            'radius_m': float(radius), 'views': views, 'candidates_reachable': len(candidates), 'rejected': rejected,
            'claim_boundary': 'reachable by the robot design and inside the declared limits; kept clear of surfaces '
                              'this run\'s cameras measured only when occupied_points was given, and only at the '
                              'final pose (link origins, tip, camera), not along the way; unseen space and '
                              'self-collision are not checked: execute through a motion layer that screens collisions',
            'params': {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}}


def _reach(arm):
    """Upper bound on base-to-tip distance: sum of the joint offsets along the chain."""
    return float(sum(np.linalg.norm(j.origin[:3, 3]) for j in arm.chain))


def _inside(point, lo, hi):
    if lo is not None and np.any(point < np.asarray(lo)):
        return False
    if hi is not None and np.any(point > np.asarray(hi)):
        return False
    return True
