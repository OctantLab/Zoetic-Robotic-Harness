"""Robot-only evidence summaries. None of these certify object grasp success."""
import math
import numpy as np
from geometry import robot_pose

TRACKING_LIMITS={'joint_rad':.004,'max_joint_rad':.012,'tool_position_m':.003,
                 'tool_rotation_rad':.015,'stable_velocity_rad_s':.01,'stable_seconds':.1}


def tracking(robot, measured, target):
    q=np.asarray(measured);goal=np.asarray(target)
    delta=np.abs(q[:6]-goal[:6]);maximum=float(delta.max())
    result={'max_joint_error_rad':maximum,'tool_position_error_m':None,
            'tool_rotation_error_rad':None,'criterion':'joint_tolerance','within_tolerance':maximum<=.004}
    if robot is not None:
        a,b=robot_pose(robot,q),robot_pose(robot,goal)
        distance=float(np.linalg.norm(a[:3,3]-b[:3,3]))
        angle=float(math.acos(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1)))
        result.update(tool_position_error_m=distance,tool_rotation_error_rad=angle,
                      criterion='robot_fk_tool_and_joint_tolerances',
                      within_tolerance=maximum<=.012 and distance<=.003 and angle<=.015)
    return result


def gripper_diagnostics(positions, velocities, efforts):
    q=np.asarray(positions,dtype=float)[-2:]
    def pair(v):
        if v is None:return None
        a=np.asarray(v,dtype=float)[-2:]
        return a.tolist() if a.shape==(2,) and np.isfinite(a).all() else None
    v,e=pair(velocities),pair(efforts)
    hint='unavailable'
    if v is not None and e is not None:
        low=bool(np.all(np.abs(v)<.003));contact=np.abs(e)>=1.
        hint=('bilateral_force_candidate' if contact.all() else 'unilateral_force_candidate' if contact.any()
              else 'closed_without_force_candidate' if max(abs(q))<.002 else 'no_force_candidate') if low else 'moving'
    return {'finger_positions_m':q.tolist(),'finger_velocities_m_s':v,'measured_joint_forces_n':e,
            'position_asymmetry_m':float(abs(q[0]-q[1])),'hint':hint,
            'grasp_verified':False,'force_is_fingertip_normal_force':False}
