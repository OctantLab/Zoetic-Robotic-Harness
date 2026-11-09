"""Regression checks for the observed failure modes, without a simulator."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from render_geometry_gate import compare
from grasp_clearance_gate import support_plane,check_poses
from ora.agent.tools.observed_clearance import DepthView,FingerBounds
from ora.environment.backends.robodojo.camera_capture import synchronize_render_products


def test_refraction_profile_rejects_ignored_runtime_settings():
    from glass_render_quality import configure
    stale = SimpleNamespace(get=lambda key: None, set_bool=lambda *a: None,
                            set_int=lambda *a: None, set_float=lambda *a: None)
    with pytest.raises(RuntimeError, match='did not apply'):
        configure(stale)


def test_robot_geometry_rejects_translation_and_rotation_lag():
    expected=np.eye(4)
    assert compare(expected,expected)['passed']
    lag=expected.copy();lag[0,3]=.001
    assert not compare(lag,expected)['passed']
    lag=expected.copy();lag[:3,:3]=Rotation.from_euler('z',.01).as_matrix()
    assert not compare(lag,expected)['passed']


def fake_manager(gate):
    params={'cameraViewTransform':np.diag([1.,-1.,-1.,1.]).flatten()}
    view=SimpleNamespace(_render_product_path='camera',
        _harness_camera_params=SimpleNamespace(get_data=lambda:params),
        _harness_simulation_time=SimpleNamespace(get_data=lambda:{'simulationTime':1.}),
        _harness_reference_time=SimpleNamespace(get_data=lambda:{'referenceTimeNumerator':1,'referenceTimeDenominator':1}))
    return SimpleNamespace(num_envs=1,tiled_cameras=[view]*3,_robot_geometry_gate=gate,_robot_geometry_max_renders=8)


def test_current_camera_and_clock_cannot_accept_stale_robot(tmp_path):
    calls=[]
    def render():calls.append(1)
    manager=fake_manager(lambda:{'passed':len(calls)>=4})
    record=synchronize_render_products(manager=manager,render=render,physics_clock=lambda:1,
        simulation_time=lambda:1.,physical_poses=lambda:[np.eye(4)]*3,output_root=tmp_path)
    assert record['matched'] and len(calls)==5


def test_render_timeout_fails_closed_and_records_evidence(tmp_path):
    manager=fake_manager(lambda:{'passed':False})
    with pytest.raises(TimeoutError):
        synchronize_render_products(manager=manager,render=lambda:None,physics_clock=lambda:1,
            simulation_time=lambda:1.,physical_poses=lambda:[np.eye(4)]*3,output_root=tmp_path)
    assert not json.loads((tmp_path/'render-synchronization.jsonl').read_text())['matched']


def test_public_depth_plane_and_missing_depth():
    K=np.array([[200,0,80],[0,200,60],[0,0,1.]])
    T=np.diag([1.,-1.,-1.,1.]);T[2,3]=1.7
    d=np.full((120,160),1.0)
    plane=support_plane([DepthView('head',d,K,T)],[0,0])
    assert plane and abs(plane['z_m']-.7)<1e-8
    d[:]=np.nan
    assert support_plane([DepthView('head',d,K,T)],[0,0]) is None


def test_full_jaw_stroke_and_camera_envelope_must_clear_support():
    fingers=(FingerBounds([-.04,-.006,-.01],[0,.006,.01],[0,1,0]),
             FingerBounds([-.04,-.006,-.01],[0,.006,.01],[0,-1,0]))
    geometry=SimpleNamespace(fingers=fingers)
    assert check_poses({'contact':[0,0,.03,0,0,0,1]},geometry,{'z_m':0})['passed']
    assert not check_poses({'contact':[0,0,.012,0,0,0,1]},geometry,{'z_m':0})['passed']
    # At 90-degree roll the open finger, rather than the closed centre, is low.
    pose=[0,0,.035,*Rotation.from_euler('x',90,degrees=True).as_quat()]
    assert not check_poses({'contact':pose},geometry,{'z_m':0})['passed']


def test_support_adjustment_creates_new_candidate_without_mutating_parent():
    from copy import deepcopy
    from grasp_clearance_proposals import ClearanceProposer
    from b601_tools import B601_COMPILER_IDENTITIES
    original={'candidate_id':'grasp-parent','pose_convention':'contact_graspnet_panda_gripper_origin_opencv_v2',
        'source_gripper_origin_xyz_m':[0,0,.1119], 'source_pregrasp_origin_xyz_m':[0,0,.1519],
        'approach_world':[0,0,-1], 'jaw_world':[1,0,0],'gripper_opening_m':.04}
    saved=deepcopy(original)
    backend=SimpleNamespace(propose=lambda **kw:([original],{}))
    fingers=(FingerBounds([-.04,-.006,-.01],[0,.006,.01],[0,1,0]),
             FingerBounds([-.04,-.006,-.01],[0,.006,.01],[0,-1,0]))
    wrapped=ClearanceProposer(backend,{'right':SimpleNamespace(fingers=fingers)})
    scene=np.array([[x,y,0] for x in np.linspace(-.08,.08,31) for y in np.linspace(-.08,.08,31)])
    target=np.array([[x,y,z] for x in [-.01,.01] for y in [-.01,.01] for z in [.01,.06]])
    result,info=wrapped.propose(compiler_identity=B601_COMPILER_IDENTITIES['right'],camera_to_world=np.eye(4),
        target_points_camera_m=target,scene_points_camera_m=scene)
    assert original==saved
    assert result[0]['candidate_id']!='grasp-parent'
    assert 0<info['b601_support_clearance_proposals'][0]['applied_shift_m']<=.02


def test_support_proposal_accounts_for_asymmetric_roll_clearance():
    from grasp_clearance_proposals import ClearanceProposer
    from b601_tools import B601_COMPILER_IDENTITIES
    from ora.agent.tools import grasp
    rot=Rotation.from_euler('y',45,degrees=True).as_matrix()
    raw={'candidate_id':'asymmetric-finger-case','pose_convention':'pca_topdown_parallel_jaw_center_v1',
         'grasp_center_xyz_m':[0,0,.03],
         'pregrasp_center_xyz_m':(np.array([0,0,.03])-.04*rot[:,0]).tolist(),
         'approach_world':rot[:,0].tolist(),'jaw_world':rot[:,1].tolist(),'gripper_opening_m':.04}
    fingers=(FingerBounds([-.04,-.006,-.065],[0,.006,.01],[0,1,0]),
             FingerBounds([-.04,-.006,-.065],[0,.006,.01],[0,-1,0]))
    geometry=SimpleNamespace(fingers=fingers)
    backend=SimpleNamespace(propose=lambda **kw:([raw],{}))
    scene=np.array([[x,y,0] for x in np.linspace(-.08,.08,31) for y in np.linspace(-.08,.08,31)])
    target=np.array([[x,y,z] for x in [-.01,.01] for y in [-.01,.01] for z in [.01,.10]])
    result,info=ClearanceProposer(backend,{'right':geometry}).propose(
        compiler_identity=B601_COMPILER_IDENTITIES['right'],camera_to_world=np.eye(4),
        target_points_camera_m=target,scene_points_camera_m=scene)
    assert info['b601_support_clearance_proposals'][0]['orientation_variant']=='jaw_flip'
    compiled=grasp._compiled_grasp_geometry(result[0],compiler_identity=B601_COMPILER_IDENTITIES['right'])
    pose=[*compiled['grip_site'],*Rotation.from_matrix(compiled['rotation']).as_quat()]
    assert check_poses({'contact':pose},geometry,{'z_m':0})['passed']
    assert result[0]['candidate_id']!=raw['candidate_id']
