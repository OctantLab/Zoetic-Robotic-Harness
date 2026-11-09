"""Read-only diagnosis: synthetic data and in-memory proposed identity only.

Does not change frozen adapter, running process, compiler registry or run data.
"""
from copy import deepcopy
import numpy as np
import b601_tools
from ora.agent.tools import grasp

points = np.array([(x,y,z) for x in np.linspace(-.015,.015,11)
                   for y in np.linspace(-.004,.004,7) for z in (.02,.022,.024)])
plane = np.array([(x,y,0.) for x in np.linspace(-.08,.08,25)
                  for y in np.linspace(-.08,.08,25)])
scene = np.vstack([points, plane])
bounds = {'x':[-1,1], 'y':[-1,1], 'z':[-1,1]}

class EmptyLearned:
    backend_id = 'synthetic_empty_learned'
    backend_version = '1'
    def configuration(self): return {}
    def propose(self, **kwargs):
        assert kwargs['compiler_identity']['embodiment_descriptor_id'] == b601_tools.DESCRIPTOR_ID
        return [], {'rejected': []}

backend = grasp.AlohaHybridGraspProposer(contact_backend=EmptyLearned(),
                                       backend_id='contact_graspnet_plus_x5_rgbd_topdown')
for arm in ('left','right'):
    original = b601_tools.B601_COMPILER_IDENTITIES[arm]
    unchanged = deepcopy(original)
    arguments = dict(scene_points_camera_m=scene, target_points_camera_m=points,
                     camera_to_world=np.eye(4), target_ref='synthetic-current-target',
                     workspace_bounds_m=bounds, max_candidates=1)
    legacy=deepcopy(original);legacy.pop('public_rgbd_topdown_profile',None)
    raw, diagnostics = backend.propose(compiler_identity=legacy, **arguments)
    assert len(raw) == 1
    geometry = grasp._compiled_grasp_geometry(raw[0], compiler_identity=legacy)
    assert np.isclose(geometry['approach_distance'], .08)
    _, compiled, rejected = grasp._prepare_compiled_grasp_candidates(
        raw, compile_for_execution=True, compiler_identity=legacy)
    assert not compiled
    assert any('grasp approach exceeds bounded servo distance' in str(item) for item in rejected), rejected
    # Proposed explicit B601 profile, kept solely in local memory. Parameters
    # define generic depth geometry and a bounded servo; tip reach is sourced
    # from B601's own tip (0) minus nominal baseline (-7.5mm).
    proposed = deepcopy(original)
    assert proposed['public_rgbd_topdown_profile'] == {
        'height_rule':'support_aware_mid_height_v1', 'surface_percentile':95.,
        'top_clearance_m':.02, 'table_clearance_m':.008,
        'fingertip_beyond_contact_centre_m':
            original['gripper_geometry']['nominal_tip_x_m'] - original['controlled_point_to_contact_baseline_m'],
        'pregrasp_standoff_m':.04, 'maximum_candidates':2,
    }
    fixed, _ = backend.propose(compiler_identity=proposed, **arguments)
    _, compiled, rejected = grasp._prepare_compiled_grasp_candidates(
        fixed, compile_for_execution=True, compiler_identity=proposed)
    assert len(compiled) == 1 and not rejected, rejected
    g = grasp._compiled_grasp_geometry(fixed[0], compiler_identity=proposed)
    assert np.isclose(g['approach_distance'], .04)
    assert np.allclose(g['contact_baseline'], g['grip_site'] + b601_tools.BASELINE*g['x_axis'])
    assert np.isclose(g['contact_baseline'][2], fixed[0]['topdown_height']['contact_centre_z_m'])
    assert np.isclose(g['grip_site'][2], fixed[0]['topdown_height']['fingertip_z_m'])
    assert original == unchanged
print('PASS: both arms reproduce legacy 80mm rejection; production B601 40mm profile compiles and preserves nominal jaw/tip geometry')
