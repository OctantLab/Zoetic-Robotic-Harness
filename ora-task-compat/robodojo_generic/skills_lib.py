"""Read-only Python helper library published to public/lib/skills.py when --skill-mode atomic.

Pure Python stdlib only (`math` — zero top-level NumPy import) so every function runs both inside
the stdlib-only `run_program` sandbox (`/opt/python/bin/python3.11 -I -S -B`) and in the CLI sandbox.
Every threshold or waypoint is supplied explicitly by the caller; receipts are returned raw and unjudged.
"""
from pathlib import Path
import os
import uuid

SKILLS_SOURCE = '''"""Transparent atomic-tool helpers mounted read-only at `/lib/skills.py`.

You may inspect this file, import it inside `run_program`, copy and adapt any helper into `/work`,
or ignore it and write your own loops. Uses Python standard library only (`math`).
Returns measured receipts and state snapshots without guessing grasp or task success.
"""
import math


def _invoke(caller, name, args):
    if callable(caller):
        return caller(name, args)
    if hasattr(caller, 'invoke'):
        return caller.invoke(name, args)
    if hasattr(caller, 'call'):
        return caller.call(name, args)
    raise TypeError('caller must be call(name, args) or a tools object with invoke/call')


def _after_arm(receipt, arm):
    res = (receipt or {}).get('action_result') or {}
    inner = res.get('result') or {}
    return ((inner.get('after') or {}).get(arm) or {}), inner, res


def _finger_sum_m(arm_state):
    fingers = (arm_state or {}).get('gripper_finger_qpos')
    if not isinstance(fingers, (list, tuple)):
        return None
    return sum(abs(float(x)) for x in fingers)


def quat_approach_axis(quat_xyzw):
    """Return unit local +X approach axis in world coordinates for quaternion [qx, qy, qz, qw]."""
    qx, qy, qz, qw = [float(v) for v in quat_xyzw]
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 0.0:
        raise ValueError('zero-norm quaternion')
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    return [
        1.0 - 2.0 * (qy * qy + qz * qz),
        2.0 * (qx * qy + qw * qz),
        2.0 * (qx * qz - qw * qy),
    ]


def controlled_to_fingertip(pose_xyz_xyzw, fingertip_offset_m=0.0):
    """World XYZ of the distal fingertip from [x, y, z, qx, qy, qz, qw] and explicit offset along +X."""
    ax = quat_approach_axis(pose_xyz_xyzw[3:])
    return [float(pose_xyz_xyzw[i]) + float(fingertip_offset_m) * ax[i] for i in range(3)]


def settle_and_read(caller, *, arm, ticks=5):
    """Run `wait_ticks` and return measured arm pose, finger joints, sum, and raw receipt."""
    receipt = _invoke(caller, 'wait_ticks', {'ticks': int(ticks)})
    arm_state, inner, res = _after_arm(receipt, arm)
    return {
        'arm': arm,
        'execution_status': inner.get('execution_status') or res.get('state'),
        'pose_xyz_xyzw': arm_state.get('pose_xyz_xyzw'),
        'gripper_finger_qpos': arm_state.get('gripper_finger_qpos'),
        'finger_sum_m': _finger_sum_m(arm_state),
        'gripper_feedback': arm_state.get('gripper_feedback'),
        'controller_feedback': inner.get('controller_feedback'),
        'receipt': receipt,
    }


def approach_and_grasp(
    caller, *, arm, pregrasp_xyz, grasp_xyz, orientation_xyzw,
    lift_xyz=None, settle_ticks=5, abort_on_incomplete_approach=True,
):
    """Open jaws, move to pregrasp, descend to grasp, close, settle, and optionally lift.

    All positions are for the controlled point in world metres. No completion verdict is claimed.
    """
    receipts = []
    r_open = _invoke(caller, 'set_gripper', {'targets': {arm: 'open'}})
    receipts.append({'stage': 'open', 'receipt': r_open})

    r_pre = _invoke(caller, 'move_pose', {'targets': {arm: {
        'position_mode': 'absolute', 'position_m': [float(v) for v in pregrasp_xyz],
        'orientation_mode': 'absolute_quaternion', 'orientation_xyzw': [float(v) for v in orientation_xyzw],
        'interaction': 'free_space',
    }}})
    _, pre_inner, pre_res = _after_arm(r_pre, arm)
    receipts.append({'stage': 'pregrasp', 'receipt': r_pre})
    if abort_on_incomplete_approach and pre_inner.get('execution_status') not in ('reached', 'completed'):
        return {'arm': arm, 'stopped_stage': 'pregrasp', 'receipts': receipts,
                'failure_code': pre_inner.get('failure_code') or (pre_res.get('error') or {}).get('code')}

    r_desc = _invoke(caller, 'move_pose', {'targets': {arm: {
        'position_mode': 'absolute', 'position_m': [float(v) for v in grasp_xyz],
        'orientation_mode': 'hold_current', 'interaction': 'contact_approach',
    }}})
    _, desc_inner, desc_res = _after_arm(r_desc, arm)
    receipts.append({'stage': 'descend', 'receipt': r_desc})
    if abort_on_incomplete_approach and desc_inner.get('execution_status') not in ('reached', 'completed', 'not_reached'):
        return {'arm': arm, 'stopped_stage': 'descend', 'receipts': receipts,
                'failure_code': desc_inner.get('failure_code') or (desc_res.get('error') or {}).get('code')}

    r_close = _invoke(caller, 'set_gripper', {'targets': {arm: 'close'}})
    receipts.append({'stage': 'close', 'receipt': r_close})
    close_arm, _, _ = _after_arm(r_close, arm)
    bottom_pose = close_arm.get('pose_xyz_xyzw')
    bottom_fingers = _finger_sum_m(close_arm)

    if int(settle_ticks) > 0:
        settled = settle_and_read(caller, arm=arm, ticks=int(settle_ticks))
        receipts.append({'stage': 'settle', 'receipt': settled['receipt']})
        if settled.get('pose_xyz_xyzw') is not None:
            bottom_pose = settled['pose_xyz_xyzw']
        if settled.get('finger_sum_m') is not None:
            bottom_fingers = settled['finger_sum_m']

    top_pose = None
    top_fingers = None
    stopped_stage = None
    if lift_xyz is not None:
        r_lift = _invoke(caller, 'move_pose', {'targets': {arm: {
            'position_mode': 'absolute', 'position_m': [float(v) for v in lift_xyz],
            'orientation_mode': 'hold_current', 'interaction': 'precision',
        }}})
        lift_arm, lift_inner, _ = _after_arm(r_lift, arm)
        receipts.append({'stage': 'lift', 'receipt': r_lift})
        if lift_inner.get('execution_status') not in ('reached', 'completed'):
            stopped_stage = 'lift'
        top_pose = lift_arm.get('pose_xyz_xyzw')
        top_fingers = _finger_sum_m(lift_arm)

    lift_z_delta_m = None
    if bottom_pose is not None and top_pose is not None:
        lift_z_delta_m = float(top_pose[2]) - float(bottom_pose[2])

    return {
        'arm': arm,
        'stopped_stage': stopped_stage,
        'bottom_pose_xyz_xyzw': bottom_pose,
        'bottom_finger_sum_m': bottom_fingers,
        'top_pose_xyz_xyzw': top_pose,
        'top_finger_sum_m': top_fingers,
        'lift_z_delta_m': lift_z_delta_m,
        'receipts': receipts,
    }


def linear_carry(
    caller, *, arm, waypoints_xyz, orientation_xyzw=None,
    interaction='precision', settle_ticks=1, abort_on_incomplete_segment=True,
):
    """Move along an explicit list of controlled-point waypoints, collecting receipts per segment."""
    if not waypoints_xyz:
        raise ValueError('waypoints_xyz must contain at least one 3D point')
    receipts = []
    stopped_segment = None
    start_fingers = None
    end_fingers = None
    end_pose = None
    for idx, wp in enumerate(waypoints_xyz):
        target = {
            'position_mode': 'absolute',
            'position_m': [float(c) for c in wp],
            'interaction': interaction,
        }
        if orientation_xyzw is not None and idx == 0:
            target['orientation_mode'] = 'absolute_quaternion'
            target['orientation_xyzw'] = [float(c) for c in orientation_xyzw]
        else:
            target['orientation_mode'] = 'hold_current'
        r = _invoke(caller, 'move_pose', {'targets': {arm: target}})
        arm_state, inner, _ = _after_arm(r, arm)
        if start_fingers is None and arm_state.get('gripper_finger_qpos') is not None:
            start_fingers = _finger_sum_m(arm_state)
        end_fingers = _finger_sum_m(arm_state) if arm_state.get('gripper_finger_qpos') is not None else end_fingers
        if arm_state.get('pose_xyz_xyzw') is not None:
            end_pose = arm_state['pose_xyz_xyzw']
        receipts.append({'segment': idx, 'receipt': r, 'execution_status': inner.get('execution_status'),
                         'failure_code': inner.get('failure_code')})
        if abort_on_incomplete_segment and inner.get('execution_status') not in ('reached', 'completed'):
            stopped_segment = idx
            break
    if int(settle_ticks) > 0:
        settled = settle_and_read(caller, arm=arm, ticks=int(settle_ticks))
        receipts.append({'segment': 'settle', 'receipt': settled['receipt']})
        if settled.get('finger_sum_m') is not None:
            end_fingers = settled['finger_sum_m']
        if settled.get('pose_xyz_xyzw') is not None:
            end_pose = settled['pose_xyz_xyzw']
    return {
        'arm': arm,
        'segments_requested': len(waypoints_xyz),
        'segments_executed': sum(1 for row in receipts if isinstance(row.get('segment'), int)),
        'stopped_at_segment': stopped_segment,
        'initial_finger_sum_m': start_fingers,
        'final_finger_sum_m': end_fingers,
        'final_pose_xyz_xyzw': end_pose,
        'receipts': receipts,
    }


def gentle_place(
    caller, *, arm, preplace_xyz, place_xyz, retreat_xyz, orientation_xyzw=None,
    settle_ticks=2, admit_place_statuses=('reached', 'completed', 'not_reached'),
    abort_on_incomplete_preplace=True,
):
    """Move to preplace, move to place, settle, open if in `admit_place_statuses`, then retreat."""
    receipts = []
    pre_target = {'position_mode': 'absolute', 'position_m': [float(v) for v in preplace_xyz], 'interaction': 'precision'}
    if orientation_xyzw is not None:
        pre_target['orientation_mode'] = 'absolute_quaternion'
        pre_target['orientation_xyzw'] = [float(v) for v in orientation_xyzw]
    else:
        pre_target['orientation_mode'] = 'hold_current'
    r_pre = _invoke(caller, 'move_pose', {'targets': {arm: pre_target}})
    _, pre_inner, _ = _after_arm(r_pre, arm)
    receipts.append({'stage': 'preplace', 'receipt': r_pre})
    if abort_on_incomplete_preplace and pre_inner.get('execution_status') not in ('reached', 'completed'):
        return {'arm': arm, 'stopped_stage': 'preplace', 'opened': False, 'receipts': receipts}

    r_place = _invoke(caller, 'move_pose', {'targets': {arm: {
        'position_mode': 'absolute', 'position_m': [float(v) for v in place_xyz],
        'orientation_mode': 'hold_current', 'interaction': 'contact_approach',
    }}})
    place_arm, place_inner, _ = _after_arm(r_place, arm)
    receipts.append({'stage': 'place', 'receipt': r_place})
    place_status = place_inner.get('execution_status')
    if int(settle_ticks) > 0:
        settled = settle_and_read(caller, arm=arm, ticks=int(settle_ticks))
        receipts.append({'stage': 'settle', 'receipt': settled['receipt']})
        place_fingers = settled.get('finger_sum_m')
        place_pose = settled.get('pose_xyz_xyzw') or place_arm.get('pose_xyz_xyzw')
    else:
        place_fingers = _finger_sum_m(place_arm)
        place_pose = place_arm.get('pose_xyz_xyzw')

    if place_status not in tuple(admit_place_statuses):
        return {
            'arm': arm, 'stopped_stage': 'place', 'opened': False,
            'place_status': place_status, 'place_failure_code': place_inner.get('failure_code'),
            'place_pose_xyz_xyzw': place_pose, 'finger_sum_before_open_m': place_fingers,
            'receipts': receipts,
        }

    r_open = _invoke(caller, 'set_gripper', {'targets': {arm: 'open'}})
    open_arm, open_inner, _ = _after_arm(r_open, arm)
    receipts.append({'stage': 'open', 'receipt': r_open})

    r_ret = _invoke(caller, 'move_pose', {'targets': {arm: {
        'position_mode': 'absolute', 'position_m': [float(v) for v in retreat_xyz],
        'orientation_mode': 'hold_current', 'interaction': 'precision',
    }}})
    ret_arm, ret_inner, _ = _after_arm(r_ret, arm)
    receipts.append({'stage': 'retreat', 'receipt': r_ret})
    return {
        'arm': arm,
        'stopped_stage': None if ret_inner.get('execution_status') in ('reached', 'completed') else 'retreat',
        'opened': True,
        'place_status': place_status,
        'place_failure_code': place_inner.get('failure_code'),
        'place_pose_xyz_xyzw': place_pose,
        'finger_sum_before_open_m': place_fingers,
        'finger_sum_after_open_m': _finger_sum_m(open_arm),
        'open_status': open_inner.get('execution_status'),
        'retreat_pose_xyz_xyzw': ret_arm.get('pose_xyz_xyzw'),
        'retreat_status': ret_inner.get('execution_status'),
        'receipts': receipts,
    }


def _solve_3x3(A, b):
    """Gaussian elimination with partial pivoting for a 3x3 linear system."""
    M = [[float(A[r][c]) for c in range(3)] + [float(b[r])] for r in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            return None
        inv = 1.0 / M[col][col]
        for j in range(col, 4):
            M[col][j] *= inv
        for r in range(3):
            if r == col:
                continue
            f = M[r][col]
            for j in range(col, 4):
                M[r][j] -= f * M[col][j]
    return [M[0][3], M[1][3], M[2][3]]


def triangulate_rays(ray_origins_world, ray_dirs_world):
    """Least-squares 3D intersection of N >= 2 calibrated rays (pure stdlib math; works without depth)."""
    if len(ray_origins_world) < 2 or len(ray_origins_world) != len(ray_dirs_world):
        raise ValueError('triangulate_rays requires at least 2 matching (origin, direction) rays')
    origins = [[float(c) for c in o] for o in ray_origins_world]
    dirs = []
    for d in ray_dirs_world:
        v = [float(c) for c in d]
        n = math.sqrt(sum(c * c for c in v))
        if n < 1e-9:
            raise ValueError('ray direction must be non-zero')
        dirs.append([c / n for c in v])

    A = [[0.0, 0.0, 0.0] for _ in range(3)]
    b = [0.0, 0.0, 0.0]
    for o, d in zip(origins, dirs):
        for r in range(3):
            for c in range(3):
                proj = (1.0 if r == c else 0.0) - d[r] * d[c]
                A[r][c] += proj
                b[r] += proj * o[c]
    pt = _solve_3x3(A, b)
    if pt is None:
        return {'solvable': False, 'reason': 'nearly_parallel_rays', 'point_world_m': None}

    alongs, misses = [], []
    for o, d in zip(origins, dirs):
        diff = [pt[i] - o[i] for i in range(3)]
        t = sum(diff[i] * d[i] for i in range(3))
        perp = [diff[i] - t * d[i] for i in range(3)]
        alongs.append(t)
        misses.append(math.sqrt(sum(c * c for c in perp)))
    return {
        'solvable': True,
        'point_world_m': pt,
        'along_ray_depths_m': alongs,
        'per_ray_miss_m': misses,
        'max_ray_miss_m': max(misses),
        'rms_ray_miss_m': math.sqrt(sum(m * m for m in misses) / len(misses)),
    }
'''


def install_public_skills(public_root):
    """Atomically publish public/lib/skills.py (0o600 write -> close -> chmod 0o644 -> replace)."""
    lib_dir = Path(public_root) / 'lib'
    lib_dir.mkdir(parents=True, exist_ok=True, mode=0o755)
    target = lib_dir / 'skills.py'
    tmp = target.with_name('.skills.py.' + uuid.uuid4().hex[:8] + '.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(SKILLS_SOURCE)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target
