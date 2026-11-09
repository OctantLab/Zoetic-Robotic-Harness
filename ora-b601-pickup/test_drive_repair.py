import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'ORA'))
import numpy as np
from robot_adapter import arm_effort_limits
from motion_profile import B601ProgressMonitor,segment_ticks
from drive_diagnostics import explain
from sensor_diagnostics import depth_stats


def test_design_limits():
    assert list(arm_effort_limits().values())==[36,36,36,14,14,14]


def test_slow_progress_is_not_stall():
    monitor=B601ProgressMonitor({'left':[0.]},{'left':[1.]},budget=30)
    for q in [.002,.004,.006]:
        monitor.sample({'left':[q]})
        monitor.observe_pose_progress({'left':{'arm_joint_qpos':[q],'pose_xyz_xyzw':[0,0,0,0,0,0,1]}})
    assert monitor.monitor.counts['left']==3
    assert not monitor.frozen('left')


def test_blocked_still_stops_and_latches():
    monitor=B601ProgressMonitor({'left':[0.]},{'left':[1.]},budget=30)
    state={'arm_joint_qpos':[0.],'pose_xyz_xyzw':[0,0,0,0,0,0,1]}
    for _ in range(3):
        monitor.sample({'left':[0.]});monitor.observe_pose_progress({'left':state})
    assert monitor.frozen('left')
    assert monitor.latch('left',state)==[0.]
    assert monitor.stalled('left')


def test_moving_away_is_not_progress():
    monitor=B601ProgressMonitor({'left':[0.]},{'left':[1.]},budget=30)
    for q in [-.002,-.004,-.006]:
        monitor.sample({'left':[q]});monitor.observe_pose_progress({'left':{'arm_joint_qpos':[q],'pose_xyz_xyzw':[0,0,0,0,0,0,1]}})
    assert monitor.frozen('left')


def test_budget_scales_and_remains_bounded():
    assert segment_ticks({'left':[0]},{'left':[.1]})==20
    assert segment_ticks({'left':[0]},{'left':[1.6]})==50
    assert segment_ticks({'left':[0]},{'left':[10]})==75


def test_old_evidence_does_not_invent_collision():
    d=explain({'action_id':'a','failure_code':'controller_stalled','arms':{'left':{'motion_progress':{'outcome':'stalled'}}}})
    assert d['trigger_codes']==['controller_stalled']
    assert d['root_cause_status']=='not_uniquely_identified'
    assert d['minimum_reported_separation_m'] is None
    assert not d['contact_reporting_active']


def test_invalid_depth_preserves_missing_values():
    d=np.array([[np.inf,np.nan],[0,-1]],dtype=np.float32)
    s=depth_stats(d)
    assert s['valid_fraction']==0 and s['range_m'] is None
    assert s['nan_count']==1 and s['inf_count']==1


def test_public_contract_exposes_b601_rules_not_contact_truth():
    from motion_profile import public_contract
    c=public_contract()
    assert c['gravity_enabled'] and c['native_actions_per_command'] is None
    assert c['arm_motion_window']['native_tick_range']==[20,75]
    assert c['arm_effort_limits_Nm']['joint1']==36
    assert c['arm_effort_limits_Nm']['joint6']==14
    assert not c['full_scene_collision_check']
    assert 'contacts' not in c and 'object_pose' not in c
    assert public_contract('original')['native_actions_per_command']==20


def test_validated_depth_is_the_same_acquisition_exported(tmp_path):
    from types import SimpleNamespace
    from sensor_diagnostics import validate_depth_streams
    from ora.environment.backends.robodojo.session import CAMERAS
    raw={'vision':{name:{'depth':np.ones((2,2),dtype=np.float32)} for name in CAMERAS.values()}}
    session=SimpleNamespace(output_root=tmp_path,observation_sequence=0,_clock=lambda:12,
        environment=SimpleNamespace(get_obs=lambda:raw))
    assert validate_depth_streams(session) is raw


def test_contact_evidence_is_not_promoted_to_unique_cause():
    contacts=[{'source':'physics_tensor_per_step','physics_step':21,'actor0':'arm/link3','actor1':'clutter',
        'contacts':[{'normal_force_N':4.,'separation_m':-.0002}]}]
    d=explain({'action_id':'a','arms':{}},contacts=contacts,contact_available=True)
    p=d['private_contact_pairs'][0]
    assert p['force_bearing_samples']==1 and p['first_physics_step']==21
    assert p['peak_reported_normal_force_N']==4.
    assert d['root_cause_status']=='not_uniquely_identified'


def test_b601_contract_passes_real_policy_allowlist_and_rejects_truth():
    import pytest
    from motion_profile import public_contract
    from ora.contracts.gripper_feedback import validate_controller_feedback
    c=public_contract()
    assert validate_controller_feedback(c)==c
    assert validate_controller_feedback(public_contract('original'))['native_actions_per_command']==20
    c['private_contacts']=[]
    with pytest.raises(ValueError):validate_controller_feedback(c)


def test_original_x5_feedback_contract_is_unchanged():
    from ora.contracts.robodojo_arx import public_feedback_contract
    from ora.contracts.gripper_feedback import validate_controller_feedback
    c=public_feedback_contract()
    assert c['schema']=='ora.controller-feedback.v1' and c['native_actions_per_command']==20
    assert validate_controller_feedback(c)==c
