"""CPU-only interface regression on synthetic RGB-D, with upstream fake services."""
from pathlib import Path
import json
import tempfile
import numpy as np
import b601_tools as adapter
from ora.agent.composition.tool_surface import resolve_tool_surface, validate_schema_instance
from ora.agent.tools import grasp, grasp_overlay, jaw_center, alignment
from ora.agent.tools.grasp_query import _compiled_grasp_geometry as query_geometry
from tests.environments.robodojo.test_robodojo_perception import (
    _synthetic_robodojo_observation, FakeHeadGrounding, BOUNDS,
)

class SyntheticProposer:
    backend_id = 'synthetic_b601_interface_test'
    backend_version = '1'
    def configuration(self): return {'pregrasp_offset_m': .04}
    def propose(self, **kwargs):
        assert kwargs['compiler_identity']['embodiment_descriptor_id'] == adapter.DESCRIPTOR_ID
        return [{
            'candidate_id': 'grasp-0123456789abcdef01234567', 'source_index': 0, 'rank': 0,
            'source_gripper_origin_xyz_m': [0., 0., .6966],
            'source_pregrasp_origin_xyz_m': [0., 0., .6566],
            'approach_world': [0., 0., 1.], 'jaw_world': [1., 0., 0.],
            'gripper_opening_m': .05, 'backend_score': .7,
            'pose_convention': 'contact_graspnet_panda_gripper_origin_opencv_v2',
            'checks': {'workspace': 'passed', 'aperture': 'passed',
                       'ik': 'not_checked', 'collision': 'not_checked'},
            'execution_ready': False,
        }], {'request_id': 'synthetic-b601', 'rejected': []}

original = resolve_tool_surface('robodojo_placement_closed_skills_v2')
surface = adapter.bind_b601_surface(original)
assert original.view_config['controlled_frame_convention'] == 'arx_x5_link6'
assert surface.view_config['controlled_frame_convention'] == adapter.FRAME_CONVENTION
assert 'public_geometry_descriptor' in surface.view_config
assert adapter.PORTED_CAPABILITIES <= set(surface.capabilities)
assert not set(surface.capabilities) & adapter.UNPORTED_CAPABILITIES
assert alignment.frame_local_axes(adapter.FRAME_CONVENTION)['approach'] == [1, 0, 0]
assert jaw_center.jaw_center_offsets(surface.view_config)['left'] == [adapter.BASELINE, 0, 0]
assert 'arx_x5_robodojo_v1' not in json.dumps(surface.result_schemas)
assert query_geometry is adapter._b601_geometry

class DrawRecorder:
    def __init__(self): self.lines = []
    def text(self, position, text, **kwargs): self.lines.append(text)
class Fonts: body = None

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    obs_root, observation = _synthetic_robodojo_observation(root / 'obs')
    head = obs_root / 'head'
    common = dict(artifact_root=root / 'artifacts', observation_id=observation['observation_id'],
                  rgb_path=head / 'rgb.png', depth_path=head / 'depth-m.npy',
                  calibration_path=head / 'calibration.json')
    grounded, _ = grasp.materialize_grounded_targets(camera='head', text='red mug',
                                                    max_candidates=1, backend=FakeHeadGrounding(), **common)
    for arm in ('left', 'right'):
        compiler = adapter.B601_COMPILER_IDENTITIES[arm]
        assert 'x5' not in json.dumps(compiler).lower()
        manifest, overlay = grasp.materialize_grasp_query(
            target_ref=grounded['candidates'][0]['target_ref'], observation_root=obs_root,
            observation=observation, workspace_bounds_m=BOUNDS, max_candidates=1,
            backend=SyntheticProposer(), compile_for_execution=True,
            scene_cameras=('head', f'{arm}_wrist'), compiler_id=compiler['id'],
            execution_tool='move_pose', public_contact_pose=True, **common)
        public = grasp.grasp_plan_public_result(manifest, overlay)
        # Validate the exact closed compiler sub-schema, including required provenance.
        schema = surface.result_schemas['grasp_plan']['properties']['compiler']
        validate_schema_instance(public['compiler'], schema)
        assert public['compiler']['embodiment_descriptor_id'] == adapter.DESCRIPTOR_ID
        assert len(public['candidates']) == 1
        assert np.isclose(public['candidates'][0]['contact_pose']['position_m'][2], .8075)
        geometry = grasp._compiled_grasp_geometry(manifest['candidates'][0], compiler_identity=compiler)
        wire = grasp_overlay._gripper_wireframe(geometry, .02)
        palm = (wire['segments'][0][0] + wire['segments'][0][1]) / 2
        assert np.allclose(palm, geometry['grip_site'] - .041939 * geometry['x_axis'])
        assert not np.allclose(palm, geometry['source_gripper_origin'])
        draw = DrawRecorder()
        grasp_overlay._draw_contact_sheet_legend(draw, compiler_identity=compiler,
                                                execution_tool='move_pose', fonts=Fonts())
        assert any('B601-RS' in line for line in draw.lines)
        assert not any('Panda' in line or 'X5' in line for line in draw.lines)
        assert overlay.is_file()
    # Exercise the actual dispatcher, not only the compiler projection.
    control = root / 'control'
    control.mkdir()
    runtime = adapter.B601Tools(
        control_root=control, manual_path=adapter.HERE / 'MANUAL.txt',
        event_path=root / 'events.jsonl', workspace_bounds_m=BOUNDS, state_root=None,
        tool_surface_profile='robodojo_placement_closed_skills_v2',
        controlled_end_effector='right', segmentation_backend=FakeHeadGrounding(),
        grounding_backend=FakeHeadGrounding(), grasp_backend=SyntheticProposer())
    pointer = {'open': True, 'observation_id': observation['observation_id'],
               'observation_path': str(obs_root / 'observation.json')}
    runtime._current = lambda: (pointer, obs_root, observation)
    from tests.agent.motion.test_reach_check import _stub_bridge
    runtime.align_plan_callback = _stub_bridge([])
    targets = runtime.invoke('vision_ground', {'camera': 'head', 'text': 'red mug', 'max_candidates': 1})
    assert targets['success'], targets
    for arm in ('left', 'right'):
        delivered = runtime.invoke('grasp_plan', {'target_ref': targets['candidates'][0]['target_ref'], 'arm': arm})
        assert delivered['success'], delivered
        assert delivered['compiler']['embodiment_descriptor_id'] == adapter.DESCRIPTOR_ID
print('PASS: both-arm B601 compile/render/closed schema and real runtime dispatcher on synthetic RGB-D')
