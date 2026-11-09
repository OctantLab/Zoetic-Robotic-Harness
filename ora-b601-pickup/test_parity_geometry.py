from types import SimpleNamespace
import numpy as np
import b601_tools as b
from ora.agent.composition.tool_surface import resolve_tool_surface,validate_schema_instance
from ora.agent.tools import observed_clearance_runtime as oc,move_pose_reach as mr,grasp_jaw_symmetry as js
from ora.agent.composition.move_pose_reach_schema import JAW_PROPERTY
from tests.agent.motion.test_reach_check import _stub_bridge

def surface():return b.bind_b601_surface(resolve_tool_surface('robodojo_placement_closed_skills_v2'))

def test_geometry_really_loads_and_uses_measured_independent_fingers():
    g=oc._geometry(SimpleNamespace(surface=surface()))
    for arm in ('left','right'):
        assert g[arm].contact_center_local==(-.0075,0.,0.)
        assert g[arm].empty_close_reference==0
        assert oc._qpos({'gripper_finger_qpos':[.012,.018]},g[arm])==[.012,.018]
        assert np.dot(g[arm].fingers[0].opening_direction,g[arm].fingers[1].opening_direction)<-.999

def test_empty_close_and_open_do_not_count_as_holding():
    g=oc._geometry(SimpleNamespace(surface=surface()))['left']
    obs={'controller_feedback':{'gripper_tolerance_normalized':.03}}
    assert not oc.jaws_hold({'gripper_command_target':'close','gripper':.001},g,obs)
    assert not oc.jaws_hold({'gripper_command_target':'open','gripper':.6},g,obs)
    assert oc.jaws_hold({'gripper_command_target':'close','gripper':.3},g,obs)

def test_grasp_headroom_never_invents_joint6_isolation():
    rule=js.rule_for(surface(),'left',{})
    row={'reachable':True,'joint_limit_margin_rad':.2,'joint_delta_rad':.5}
    other={**row,'joint_limit_margin_rad':.4}
    x=js.choose({'exact':[row,row],'jaw_flip':[other,other]},rule)
    assert x['member']=='jaw_flip' and x['jaw_symmetry']['reason']=='larger_joint_limit_margin'
    assert x['jaw_symmetry']['joint6_margin_rad']=={'exact':None,'jaw_flip':None}

def test_move_flip_is_only_for_empty_jaw_free_space():
    requests=[]
    host=SimpleNamespace(surface=surface(),workspace_bounds_m={'x':[-2,2],'y':[-2,2],'z':[-2,2]},
        align_plan_callback=_stub_bridge(requests,reachable=lambda q:abs(q['pose_xyzw'][-1])<.5))
    obs={'proprioception':{'end_effectors':{'left':{'gripper_command_target':'open'}}}}
    target,ref=mr.plan_target(host,'left',current_pose=[0,0,1,0,0,0,1],target_pose=[.1,0,1,0,0,0,1],
        interaction='free_space',orientation_mode='absolute_quaternion',observation=obs)
    assert ref['jaw_symmetry']['variant']=='jaw_flip'
    validate_schema_instance(ref['jaw_symmetry'],JAW_PROPERTY)
    obs['proprioception']['end_effectors']['left']['gripper_command_target']='close'
    target,ref=mr.plan_target(host,'left',current_pose=[0,0,1,0,0,0,1],target_pose=[.1,0,1,0,0,0,1],
        interaction='free_space',orientation_mode='absolute_quaternion',observation=obs)
    assert target==[.1,0,1,0,0,0,1] and 'jaw_symmetry' not in ref

def test_upstream_surface_not_mutated_and_no_x5_floor_leaks():
    original=resolve_tool_surface('robodojo_placement_closed_skills_v2')
    assert original.view_config['controlled_frame_convention']=='arx_x5_link6'
    s=surface();text=next(d['description'] for d in s.definitions if d['name']=='set_gripper')
    assert '0.185' not in text and '0.24 s' not in text
    assert b.PORTED_CAPABILITIES <= set(s.capabilities)
