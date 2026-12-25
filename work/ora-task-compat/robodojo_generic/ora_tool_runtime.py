"""ORA's tool runtime behind one adapter (T2 step 13).

The tool layer (formal_tools.py) no longer imports ORA's tool modules or replaces ORA's ``resolve_tool_surface`` itself.
What it needs from ORA is here: schema validation, the policy state store, and the tool runtime built for this robot
with the tools this run allows. ORA's runtime reads its tool surface through a module function and has no parameter
for a filtered one, so that function is still replaced for the moment the runtime is built; the replacement now lives
in this one place (design note 0.3: without a change in ORA such a hook moves, it does not disappear).
"""
import hashlib
import uuid
from dataclasses import replace

SURFACE = 'robodojo_placement_closed_skills_v2'


class DisabledBackend:
    def __getattr__(self, name):
        raise RuntimeError('disabled perception/grasp backend accessed')


def validate(arguments, schema):
    from ora.agent.composition.schema_validation import validate_schema_instance
    return validate_schema_instance(arguments, schema)


def policy_state_store(run, task):
    from ora.agent.evidence.policy_state import PolicyStateStore
    return PolicyStateStore(run, uuid.uuid4().hex, hashlib.sha256(('robodojo-generic-public-v1:' + task).encode()).hexdigest())


def build(*, run, session, profile, allowed, models_enabled, control, store, manual_path, base_origin):
    """The robot's ORA tool runtime, offering only ``allowed`` tools. ``base_origin(arm)`` is the arm's mount origin for
    the generic grasp proposer."""
    from ora.agent.tools import robot
    from ora.agent.composition.tool_surface import resolve_tool_surface
    if profile['tool_runtime'] == 'ora_native':
        from ora.agent.tools.runtime import ManipulationToolRuntime as RobotTools   # native embodiment: ORA's own bindings
    else:
        from b601_tools import B601Tools as RobotTools
    # v0.4.35 (Codex review R01): a signed half turn keeps its direction (rotate_wrist / rotate_pitch / axis_angle_delta at +-180).
    import signed_turn; signed_turn.install(run / 'private-signed-turn-adjustments.jsonl')
    surface = resolve_tool_surface(SURFACE)
    filtered = replace(surface, definitions=tuple(d for d in surface.definitions if d['name'] in allowed),
                       mutation_tools=tuple(x for x in surface.mutation_tools if x in allowed),
                       lifecycle_tools=tuple(x for x in surface.lifecycle_tools if x in allowed))
    original = robot.resolve_tool_surface
    robot.resolve_tool_surface = lambda *a, **k: filtered
    try:
        denied = DisabledBackend()
        if models_enabled:
            from model_backends import Backend
            segmenter = Backend(run, 'sam3'); proposer = Backend(run, 'grasp', profile)
            if hasattr(proposer.inner.topdown_backend, 'base_origin'):
                proposer.inner.topdown_backend.base_origin = base_origin
        else:
            segmenter = proposer = denied
        return RobotTools(control_root=control, manual_path=manual_path,
                          event_path=run / 'private-tool-events.jsonl', workspace_bounds_m=session.config['workspace_bounds_m'],
                          state_root=store.root, tool_surface_profile=surface.profile_id, allowed_tools=tuple(allowed),
                          motion_probe_callback=session.probe_motion, align_plan_callback=session.align_plan,
                          segmentation_backend=segmenter, grounding_backend=segmenter, grasp_backend=proposer)
    finally:
        robot.resolve_tool_surface = original
