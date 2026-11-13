"""Conversion to and from the shared spatial conventions (collab/notes/20261113-spatial-公共约定.md).

Field names there: camera, depth_m, K, T_world_cam, stamp_s, rgb, pose_source (fixed_calibration | kinematics |
estimated), pose_sigma_m, depth_sigma_m.  This package's CameraFrame uses depth / t and finer pose_source labels.
"""
import numpy as np
from frames import CameraFrame, Blob

_POSE = {'simulated_renderer': None, 'fixed_mount_calibration': 'fixed_calibration', 'fk_plus_handeye': 'kinematics', 'estimated': 'estimated'}


def to_common_frame(frame, pose_sigma_m=0., depth_sigma_m=0.):
    src = _POSE.get(frame.pose_source)
    if src is None: src = 'kinematics' if 'wrist' in frame.camera else 'fixed_calibration'
    return {'camera': frame.camera, 'depth_m': frame.depth, 'K': frame.K, 'T_world_cam': frame.T_world_cam, 'stamp_s': frame.t, 'rgb': frame.rgb,
            'pose_source': src, 'pose_detail': frame.pose_source, 'pose_sigma_m': float(pose_sigma_m), 'depth_sigma_m': float(depth_sigma_m)}


def from_common_frame(d):
    return CameraFrame(camera=d['camera'], depth=np.asarray(d['depth_m'], np.float32), K=np.asarray(d['K'], float), rgb=d.get('rgb'),
                       T_world_cam=None if d.get('T_world_cam') is None else np.asarray(d['T_world_cam'], float),
                       pose_source={'fixed_calibration': 'fixed_mount_calibration', 'kinematics': 'fk_plus_handeye'}.get(d.get('pose_source'), d.get('pose_source', 'unknown')),
                       t=d.get('stamp_s'), clock='run')


def estimated_frame(frame_b, frame_a, result, floor_sigma_m=0.001):
    """Frame b with its world pose replaced by  T_world_a x T_ab(estimated), in the shared format.

    pose_sigma_m = the largest formal translation sigma, never below floor_sigma_m, and at least 8 mm (one voxel
    of the task-space prototype, i.e. "do not fuse") when the estimate did not come out as status 'ok'."""
    T = np.asarray(frame_a.T_world_cam, float) @ np.asarray(result['T_ab'], float)
    sig = max(float(np.max(result.get('uncertainty', {}).get('translation_sigma_m', [floor_sigma_m]))), floor_sigma_m)
    if result.get('status') != 'ok': sig = max(sig, 0.008)
    out = to_common_frame(frame_b, sig, result.get('depth_noise', {}).get('sigma_at_1m_mm', 0.) / 1e3)
    out.update(T_world_cam=T, pose_source='estimated', pose_detail='relative_pose: ' + str(result.get('T_ab_source')), estimate_status=result.get('status'))
    return out


def blob_from_points(blob_id, points_world, source='external'):
    return Blob(blob_id, np.asarray(points_world, float), source=source)


def probe_update(analysis, blob_id):
    """What a probe says about one blob, for a task-space tracker: move it, split it, or leave it."""
    m = analysis.get('motion') or {}; s = analysis.get('segmentation') or {}
    return {'blob_id': blob_id, 'verdict': analysis.get('verdict'), 'T_after_before': m.get('T_after_before'), 'shift_m': m.get('shift_m'),
            'turn_about_vertical_deg': m.get('turn_about_vertical_deg'), 'turn_determined': m.get('turn_determined'),
            'split': analysis.get('verdict') == 'blob_is_more_than_one_body', 'moved_bounds_before': s.get('moved_bounds_before'),
            'moved_fraction': s.get('blob_moved_fraction'), 'static_fraction': s.get('blob_static_fraction'),
            'within_safety_zone': analysis.get('within_safety_zone'), 'estimate': True}
