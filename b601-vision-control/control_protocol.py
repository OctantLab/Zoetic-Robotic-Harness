"""Public robot-only transaction schema. No host exception text or scene data."""
import math
import re

STATES = {'accepted','running','completed','partial','failed','cancelled','pending_stop'}
ERRORS = {None,'invalid_request','lease_invalid','expired','invalid_args','busy','interrupted',
          'stopped','limit_violation','lease_or_command_expired','rejected','adapter_closed',
          'tracking_failed','arm_tracking_failed','cancelled','id_conflict','unknown_command'}
GRIP = {'position','opening','closing','contact_suspected','holding_estimated','target_unreached','unavailable'}

def command_id(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',value):
        raise ValueError('Invalid command ID')
    return value

def validate_result(value):
    keys={'request_id','status','error','terminal','executed','elapsed_sim_s','joint_positions',
          'joint_error','arm_status','gripper_status','lease_valid'}
    if not isinstance(value,dict) or not keys<=set(value) or set(value)-keys-{'gripper_diagnostics','tracking_diagnostics','drive_joint_targets'}: raise ValueError('Invalid action result')
    g=value.get('gripper_diagnostics')
    if g is not None:
        if set(g)!={'finger_positions_m','finger_velocities_m_s','measured_joint_forces_n','position_asymmetry_m','hint','grasp_verified','force_is_fingertip_normal_force'}:raise ValueError('Invalid gripper diagnostics')
        if g['grasp_verified'] is not False or g['force_is_fingertip_normal_force'] is not False:raise ValueError('Unverified grasp claim')
        if g['hint'] not in ('unavailable','moving','bilateral_force_candidate','unilateral_force_candidate','closed_without_force_candidate','no_force_candidate'):raise ValueError('Invalid gripper hint')
        for name in ('finger_positions_m','finger_velocities_m_s','measured_joint_forces_n'):
            a=g[name]
            if a is not None and (not isinstance(a,list) or len(a)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) for x in a)):raise ValueError('Invalid finger feedback')
        if type(g['position_asymmetry_m']) not in (int,float) or not math.isfinite(g['position_asymmetry_m']) or g['position_asymmetry_m']<0:raise ValueError('Invalid asymmetry')
    t=value.get('tracking_diagnostics')
    if t is not None:
        if set(t)!={'max_joint_error_rad','tool_position_error_m','tool_rotation_error_rad','criterion','within_tolerance'}:raise ValueError('Invalid tracking diagnostics')
        if t['criterion'] not in ('joint_tolerance','robot_fk_tool_and_joint_tolerances') or type(t['within_tolerance']) is not bool:raise ValueError('Invalid tracking criterion')
        for k in ('max_joint_error_rad','tool_position_error_m','tool_rotation_error_rad'):
            x=t[k]
            if x is not None and (type(x) not in (float,int) or not math.isfinite(x) or x<0):raise ValueError('Invalid tracking error')
    command_id(value['request_id'])
    if value['status'] not in STATES or value['error'] not in ERRORS: raise ValueError('Invalid status')
    for key in ('terminal','executed','lease_valid'):
        if type(value[key]) is not bool: raise ValueError('Invalid status flag')
    if value['arm_status'] not in ('pending','reached','unreached','not_requested'): raise ValueError('Invalid arm state')
    if value['gripper_status'] not in GRIP: raise ValueError('Invalid grip state')
    if type(value['elapsed_sim_s']) not in (float,int) or not math.isfinite(value['elapsed_sim_s']) or value['elapsed_sim_s']<0:
        raise ValueError('Invalid elapsed time')
    for key in ('joint_positions','joint_error','drive_joint_targets'):
        a=value.get(key)
        if a is not None and (not isinstance(a,list) or len(a)!=8 or
                any(type(x) not in (int,float) or not math.isfinite(x) for x in a)):
            raise ValueError('Invalid robot feedback')
    if value['terminal'] != (value['status'] in ('completed','partial','failed','cancelled')):
        raise ValueError('Inconsistent terminal state')
    return value

class PublicControlError(RuntimeError):
    def __init__(self,detail):
        self.detail=detail
        super().__init__(detail['code'])

def public_error(exc):
    if isinstance(exc,PublicControlError):return exc.detail
    # Intentionally exclude str(exc): an arbitrary dependency can include private paths.
    return {'code': 'invalid_arguments' if isinstance(exc,(ValueError,TypeError,KeyError)) else
                    'timeout' if isinstance(exc,TimeoutError) else 'internal_error',
            'retryable':isinstance(exc,(ValueError,TypeError,KeyError)),
            'message':'Check approved arguments' if isinstance(exc,(ValueError,TypeError,KeyError)) else 'Reobserve and query command status'}
