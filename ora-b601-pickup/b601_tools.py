"""Process-local B601 bindings; upstream ORA sources and frozen surfaces stay intact.

Only manufacturer geometry and generic interface facts belong here. No task or
prior-run observations are used by this adapter.
"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import re

from ora.agent.tools.runtime import ManipulationToolRuntime
from ora.agent.tools import grasp, grasp_overlay

HERE = Path(__file__).resolve().parent
AUDIT = json.loads((HERE / 'robot/geometry-audit.json').read_text())
DESCRIPTOR_ID = 'b601_rs_manufacturer_v1'
FRAME_CONVENTION = 'b601_gripper_end'
PORTED_CAPABILITIES = frozenset({
    'observed_clearance_reference_v2',
    'grasp_plan_jaw_symmetry_headroom_v1',
    'move_pose_jaw_symmetry_headroom_v1',
})
UNPORTED_CAPABILITIES = frozenset()
from ora_geometry_binding import binding as geometry_binding, install as install_geometry
install_geometry()
# Distal 15 mm of manufacturer finger mesh, in gripper_end coordinates.
BASELINE = -.0075
B601_TOPDOWN_PROFILE = {
    'height_rule': 'support_aware_mid_height_v1',
    'surface_percentile': 95., 'top_clearance_m': .02,
    'table_clearance_m': .008,
    'fingertip_beyond_contact_centre_m': 0. - BASELINE,
    'pregrasp_standoff_m': .04, 'maximum_candidates': 2,
}
B601_COMPILER_IDENTITIES = {
    arm: {
        'id': f'contact_graspnet_to_b601_{arm}_gripper_end_v1',
        'embodiment_descriptor_id': DESCRIPTOR_ID,
        'source_pose_convention': 'contact_graspnet_panda_gripper_origin_opencv_v2',
        'controlled_point': 'end_effector',
        'controlled_point_semantics': 'b601_gripper_end_pose',
        'contact_graspnet_gripper_depth_m': .1034,
        'source_origin_to_controlled_point_m': .1034 - BASELINE,
        'controlled_point_to_contact_baseline_m': BASELINE,
        'axis_mapping': {'model_approach_z': 'end_effector_local_positive_x',
                         'model_jaw_x': 'end_effector_local_positive_y'},
        'arm': arm,
        'maximum_opening_m': .08,
        'maximum_approach_m': .05,
        'public_rgbd_topdown_profile': dict(B601_TOPDOWN_PROFILE),
        'maximum_opening_source': 'conservative_nominal_manufacturer_geometry_admission',
        'predicted_opening_source': 'learned:contact_graspnet_panda_width_head_bin;topdown:public_rgbd_mask_width_plus_clearance',
        'physical_jaw_aperture_calibrated': False,
        'aperture_caveat': 'manufacturer_mesh_nominal_geometry_not_contact_calibration',
        'source_binding': {'manufacturer_urdf_sha256': AUDIT['source_sha256'],
                           'adapter_urdf_sha256': hashlib.sha256((HERE / 'robot/robot.urdf').read_bytes()).hexdigest()},
        'gripper_geometry': {'controlled_link': 'gripper_end',
                             'approach_axis': [1, 0, 0], 'jaw_axis': [0, 1, 0],
                             'nominal_contact_baseline_x_m': BASELINE,
                             'nominal_tip_x_m': 0., 'finger_joint_limits_m': [0, .05],
                             'finger_joint_origin_x_m': -.041939,
                             'nominal_closed_distal_gap_m': .00014646},
    } for arm in ('left', 'right')
}
grasp.GRASP_COMPILER_IDENTITIES.update({v['id']: v for v in B601_COMPILER_IDENTITIES.values()})


def bind_b601_surface(surface):
    """Copy closed result schemas and rebind only their embodiment constants.

    Do not relax validation or mutate the cached upstream ToolSurface. Legacy
    capability names continue to select the original generic implementations.
    """
    replacements = {'arx_x5_robodojo_v1': DESCRIPTOR_ID,
                    'robodojo_link6_pose': 'b601_gripper_end_pose'}
    def rebound(value):
        if isinstance(value, dict):
            return {k: rebound(v) for k, v in value.items()}
        if isinstance(value, list):
            return [rebound(v) for v in value]
        return replacements.get(value, value) if isinstance(value, str) else value
    schemas = rebound(deepcopy(dict(surface.result_schemas)))
    # B601-only, explicit public proposal provenance. Keep the upstream
    # closed schema intact and do not allow arbitrary result fields.
    schemas['grasp_plan']['$defs']['diagnostics']['properties']['b601_support_clearance_proposals']={
        'type':'array','items':{'type':'object','additionalProperties':False,
            'required':['source_candidate_id','candidate_id','support_z_estimate_m','required_shift_m','applied_shift_m','scope'],
            'properties':{'orientation_variant':{'enum':['exact','jaw_flip']},
                **{key:{'type':'string'} for key in ('source_candidate_id','candidate_id','scope')},
                **{key:{'type':'number'} for key in ('support_z_estimate_m','required_shift_m','applied_shift_m')}}}}
    definitions = deepcopy(surface.definitions)
    for definition in definitions:
        text = definition['description']
        # X5's static controller appendix includes a fixed 20-tick window.
        # B601 publishes its versioned robot-specific contract per observation.
        if ' Controller arrival uses ' in text:
            text=text.split(' Controller arrival uses ',1)[0]
            text+=' B601 controller rules are supplied in current observation.controller_feedback and action receipts; ordinary arm motion has a distance-dependent window, while explicit gripper/recovery actions retain separate bounds. Preserve last applied gripper targets and distinguish commanded opening, measured encoders and visual grasp evidence.'
        text = re.sub(r' Jaw symmetry:.*? Planning-time IK numbers, not a carry guarantee\.', '', text)
        text = re.sub(r'; ik_reachability\.jaw_symmetry\.claim_boundary is ".*?"\.', '.', text)
        text = re.sub(r' With empty jaws .*?compiled_pose\.targets\.<arm>\.jaw_symmetry names it\.', '', text)
        text = re.sub(r' compiled_pose\.targets\.<arm>\.observed_clearance \(also on.*?not a collision check\.', '', text)
        text = re.sub(r'compiled_pose\.targets\.<arm>\.observed_clearance\.claim_boundary .*?"; ', '', text)
        if definition['name'] == 'set_gripper':
            text = re.sub(r' Timing:.*? Fixed texts stated once here',
                ' Timing and stopping: use the current B601 controller_feedback and measured action receipt. '
                'A stalled close can indicate obstruction but cannot establish a grasp. Fixed texts stated once here', text)
        text = text.replace('ARX X5 link6', 'B601-RS gripper_end').replace('link6', 'gripper_end')
        text = text.replace('ARX finger readings', 'B601 finger readings')
        text = text.replace('the embodiment card gives its fixed offset to the jaw contact centre',
                            'the manufacturer nominal jaw contact centre is at local X=-0.0075 m')
        definition['description'] = text + ' B601 adapter: observed_clearance uses this robot manufacturer finger bounds and current RGB-D, not hidden scene geometry. It is an endpoint reference, not full-arm path clearance. Grasp symmetry compares reachable variants and minimum joint-limit margins. Empty-jaw absolute free-space moves may use the symmetric orientation only when the exact orientation is unreachable. Joint6-only margins stay null because B601 has no X5 joint-isolation proof. Holding estimates do not establish a successful grasp.'
        def input_text(value):
            if isinstance(value,dict): return {k: input_text(v) for k,v in value.items()}
            if isinstance(value,list): return [input_text(v) for v in value]
            return value.replace('ARX X5', 'B601-RS') if isinstance(value,str) else value
        definition['inputSchema'] = input_text(definition['inputSchema'])

    digest = hashlib.sha256(json.dumps(schemas, sort_keys=True).encode()).hexdigest()
    view = deepcopy(dict(surface.view_config or {}))
    view['controlled_frame_convention'] = FRAME_CONVENTION
    for key in ('public_geometry_descriptor', 'controlled_point_projection', 'jaw_contact_center_projection'):
        view.pop(key, None)
    view['public_geometry_descriptor'] = geometry_binding()
    return replace(surface, definitions=definitions, result_schemas=schemas, view_config=view,
                   capabilities=tuple(c for c in surface.capabilities if c not in UNPORTED_CAPABILITIES),
                   provenance={**surface.provenance, 'b601_adapter': {
                       'descriptor_id': DESCRIPTOR_ID, 'result_schemas_sha256': digest,
                       'upstream_composition_sha256': surface.composition_sha256}})


# ORA imports these helpers by value. Install before grasp_query is imported,
# and update both existing helper owners. Other robot identities delegate intact.
_original_geometry = grasp._compiled_grasp_geometry
_original_wireframe = grasp_overlay._gripper_wireframe
_original_legend = grasp_overlay._draw_contact_sheet_legend


def _b601_geometry(candidate, *, compiler_identity=grasp.PANDA_GRIP_SITE_COMPILER_IDENTITY):
    geometry = _original_geometry(candidate, compiler_identity=compiler_identity)
    if compiler_identity.get('embodiment_descriptor_id') == DESCRIPTOR_ID:
        geometry['b601_nominal_geometry'] = compiler_identity['gripper_geometry']
    return geometry


def _b601_wireframe(geometry, opening):
    if 'b601_nominal_geometry' not in geometry:
        return _original_wireframe(geometry, opening)
    import numpy as np
    design = geometry['b601_nominal_geometry']
    tip = np.asarray(geometry['grip_site'])
    axis = np.asarray(geometry['x_axis'])
    jaw = np.asarray(geometry['jaw_axis'])
    palm = tip + axis * design['finger_joint_origin_x_m']
    half = max(float(opening), design['nominal_closed_distal_gap_m']) / 2
    left, right = palm - jaw * half, palm + jaw * half
    tips = (tip - jaw * half, tip + jaw * half)
    return {'segments': ((left, right), (left, tips[0]), (right, tips[1]),
                         (palm, geometry['contact_baseline'])),
            'points': (left, right, *tips, palm, geometry['contact_baseline'], tip,
                       geometry['pregrasp_grip_site'])}


def _b601_legend(draw, *, compiler_identity, execution_tool, fonts):
    if compiler_identity.get('embodiment_descriptor_id') != DESCRIPTOR_ID:
        return _original_legend(draw, compiler_identity=compiler_identity,
                                execution_tool=execution_tool, fonts=fonts)
    lines = ['B601-RS / manufacturer gripper_end',
             'Circle: controlled gripper_end; square: pregrasp',
             'U: nominal finger centre lines, predicted jaw opening',
             'Gray cross: Contact-GraspNet source origin (not palm)',
             'Nominal manufacturer geometry; contact uncalibrated',
             f'IK and execution delegated to {execution_tool}',
             'Preview does not establish contact or retention']
    for index, line in enumerate(lines):
        draw.text((480, 100 + 48 * index), line, fill=(242, 244, 248), font=fonts.body)


grasp._compiled_grasp_geometry = _b601_geometry
grasp._gripper_wireframe = grasp_overlay._gripper_wireframe = _b601_wireframe
grasp._draw_contact_sheet_legend = grasp_overlay._draw_contact_sheet_legend = _b601_legend


class B601Tools(ManipulationToolRuntime):
    def _closed_skill(self, skill, arguments):
        if skill=='grasp_execute':
            from grasp_clearance_gate import check_grasp
            check_grasp(self,arguments)
        return super()._closed_skill(skill,arguments)

    def __post_init__(self):
        super().__post_init__()
        self.surface = bind_b601_surface(self.surface)
        self.view_config = dict(self.surface.view_config)
        from grasp_clearance_proposals import ClearanceProposer
        from ora.agent.tools.observed_clearance_runtime import _geometry
        self.grasp_backend=ClearanceProposer(self.grasp_backend,_geometry(self))

    def _grasp_compiler_id(self, arm):
        return B601_COMPILER_IDENTITIES[arm]['id']

    def _attach_observe_public_facts(self, result, root, observation):
        for key in ('grip_xyz_m', 'aperture_mm', 'aperture_limits_mm', 'end_effectors'):
            result.pop(key, None)
        result['public_robot_facts'] = {
            'robot': 'B601-RS', 'controlled_link': 'gripper_end',
            'position_frame': 'episode_local_world', 'unit': 'metre',
            'quaternion_order': 'xyzw', 'local_approach_axis': [1, 0, 0],
            'local_jaw_axis': [0, 1, 0],
            'proprioception': deepcopy(observation['proprioception']),
            'physical_aperture_calibrated': False,
        }
        return result

# Generic orientation and jaw-centre algorithms read their local geometry here.
# The B601 convention deliberately has no X5 descriptor or joint-isolation proof.
from ora.agent.composition import embodiment_geometry
from ora.agent.tools import jaw_center
_original_local_axes = embodiment_geometry.public_local_axes
_original_jaw_offsets = jaw_center.jaw_center_offsets

def _b601_local_axes(convention):
    if convention == FRAME_CONVENTION:
        return {'approach': [1., 0., 0.], 'closing': [0., 1., 0.]}
    return _original_local_axes(convention)

def _b601_jaw_offsets(view_config, **kwargs):
    if view_config.get('controlled_frame_convention') == FRAME_CONVENTION:
        return {arm: [BASELINE, 0., 0.] for arm in ('left', 'right')}
    return _original_jaw_offsets(view_config, **kwargs)

embodiment_geometry.public_local_axes = _b601_local_axes
jaw_center.jaw_center_offsets = _b601_jaw_offsets

from ora.agent.context import contact_point_projection
_original_contact_offsets = contact_point_projection.jaw_contact_center_offsets

def _b601_contact_offsets(view_config, **kwargs):
    if view_config.get('controlled_frame_convention') == FRAME_CONVENTION:
        return {arm: [BASELINE, 0., 0.] for arm in ('left', 'right')}
    return _original_contact_offsets(view_config, **kwargs)

contact_point_projection.jaw_contact_center_offsets = _b601_contact_offsets
