"""Hand multi-view results to the other spatial prototypes in the shared naming
(collab/notes/20261113-spatial-公共约定.md). Pure Python + NumPy.

The shared note calls the reference frame "world" (the frame the robot reports
its gripper pose in); this package calls the same frame "base". No numbers change.
"""
import numpy as np


def pose_source_tag(text):
    """Map this package's descriptive pose source onto the shared three-way tag."""
    t = text.lower()
    if 'kinematic' in t or 'joint' in t:
        return 'kinematics'
    if 'estimat' in t or 'imu' in t:
        return 'estimated'
    return 'fixed_calibration'


def camera_frames(result, pose_sigma_m=None):
    """Frames as the fusion used them (after any view alignment), in the shared CameraFrame fields.

    depth_sigma_m is the noise this fusion measured on the support plane (at 1 m), or 0
    when it could not be measured. pose_sigma_m is passed through per camera when given;
    this package does not estimate it.
    """
    out = []
    for frame, summary in zip(result.used_frames, result.frames):
        align = summary.get('plane_alignment') or {}
        out.append({'camera': frame.camera, 'depth_m': frame.depth_m.astype(np.float32, copy=False), 'K': frame.K,
                    'T_world_cam': frame.T_base_cam, 'stamp_s': float(frame.time_s), 'rgb': frame.rgb,
                    'pose_source': pose_source_tag(frame.pose_source),
                    'pose_sigma_m': None if pose_sigma_m is None else pose_sigma_m.get(frame.camera),
                    'depth_sigma_m': summary.get('depth_noise_sigma_at_1m_m') or 0.0,
                    'bottom_rows_invalid': int(frame.meta.get('bottom_rows_invalid', 0)),
                    'pose_detail': frame.pose_source, 'view_alignment_applied': bool(align.get('applied'))})
    return out


def blobs(result):
    """Blobs in the shared field names. Ids are per fusion call (not stable across calls)."""
    out = []
    for b in result.blobs:
        size = b.box_hi - b.box_lo
        plane = result.plane
        base = float(plane.height(result.points[result.blob_of_point == b.blob_id]).min())
        seen = sorted({v['camera'] for v in b.views.values() if v['status'] == 'seen'})
        out.append({'id': int(b.blob_id), 'centre_m': [float(v) for v in (b.box_lo + b.box_hi) / 2],
                    'footprint_centre_xy_m': [float(v) for v in ((b.box_lo + b.box_hi) / 2)[:2]],
                    'size_lwh_m': [float(b.footprint_size[0]), float(b.footprint_size[1]), float(b.height_m)],
                    'yaw_deg': float(np.degrees(b.footprint_yaw)), 'base_above_table_m': max(0.0, base),
                    'position_uncertainty_m': float(result.params['voxel_m'] / 2 + (b.cross_view_residual_m or 0.0)),
                    'cameras': seen, 'status': 'present', 'kind': 'object',
                    'distinct_viewpoints': int(b.viewpoints), 'confidence': float(b.confidence),
                    'axis_aligned_size_m': [float(v) for v in size], 'notes': list(b.notes),
                    'not_provided': ['hidden_side_fraction', 'last_seen_seq', 'near_robot', 'moved_count', 'parent_id']})
    return out
