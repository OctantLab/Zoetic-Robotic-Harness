"""Offline camera-mount diagnosis. No simulation, runtime mutation or model call."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]

def pose(value):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(value[3:]).as_matrix()
    t[:3, 3] = value[:3]
    return t

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('observations', type=Path)
    args = parser.parse_args()
    expected = np.eye(4)
    expected[:3, :3] = Rotation.from_euler('XYZ', [0,-80,-90], degrees=True).as_matrix() @ np.diag([1,-1,-1])
    expected[:3, 3] = [-.07,0,.05]
    result = {}
    for arm in ('left', 'right'):
        rows = []
        for path in sorted(args.observations.glob('*/observation.json')):
            observation = json.loads(path.read_text())
            t = pose(observation['proprioception']['end_effectors'][arm]['pose_xyz_xyzw'])
            calibration = json.loads((path.parent / f'{arm}_wrist/calibration.json').read_text())
            camera = np.asarray(calibration['cam2world_cv'])
            rows.append(np.linalg.inv(t) @ camera)
        values = np.stack(rows)
        result[arm] = {
            'observation_count': len(rows),
            'measured_relative_translation_m': rows[0][:3,3].tolist(),
            'relative_translation_range_m': np.ptp(values[:,:3,3],axis=0).tolist(),
            'relative_matrix_max_change': float(np.max(np.abs(values-values[0]))),
            'expected_relative_translation_m': expected[:3,3].tolist(),
            'position_mount_error_m': float(np.linalg.norm(rows[0][:3,3]-expected[:3,3])),
            'orientation_mount_error_deg': float(np.degrees(Rotation.from_matrix(expected[:3,:3].T@rows[0][:3,:3]).magnitude())),
        }
    # Pure-matrix reproduction of the SDK's inconsistent normalization.
    # A descendant rigid body with reset-stack has a WORLD authored transform;
    # naive recursive SDK getter nevertheless multiplies its ancestor.
    ancestor = pose([.3,-.45,.765,0,0,0,1])
    body_reset = pose([.4,.02,1.,0,0,0,1])
    local_camera = expected.copy()
    correct_world = body_reset @ local_camera
    naive_sdk_world = ancestor @ body_reset @ local_camera
    baked_local = np.linalg.inv(body_reset) @ naive_sdk_world
    assert not np.allclose(baked_local, local_camera)
    assert np.allclose(body_reset @ local_camera, correct_world)
    result['synthetic_normalization'] = {
        'wrong_getter_then_correct_setter_changes_local_pose': True,
        'reset_xform_properties_false_preserves_local_pose': True,
        'not_a_numerical_replay_of_live_constructor_state': True,
    }
    print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
