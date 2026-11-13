"""Shared information board: record format and the table of who may write what (research prototype, module M03/M13).

One entry is one line of an append-only log. Nothing is edited in place; a correction is a new entry with `supersedes`.
Pure Python, no simulator or harness imports.

Entry (schema zoetic.blackboard.entry.v0):
  seq        position in the log, assigned by the board
  id         'bb-000017'
  kind       one of KINDS
  author     {'role': one of ROLES, 'model': str|None, 'instance': str|None}    who wrote it
  written    {'round': int, 'world_mutation': int, 'sim_s': float|None, 'wall_unix_s': float|None}
  basis      {'observations': [obs ids], 'actions': [action ids], 'entries': [entry ids]}   what it was derived from
  confidence {'level': 'measured'|'estimated'|'claimed'|'unknown', 'value': float|None}
  valid      {'until': 'superseded'|'world_mutation'|'action'|'sim_s'|'never', 'value': ...}
  subject    {'robot': str|None, 'arm': str|None, 'object': str|None}
  supersedes entry id or None
  ref        path (inside the run directory) of the record this entry points at, or None
  body       kind-specific content, kept small; long content stays in the referenced file
"""
ENTRY_SCHEMA = 'zoetic.blackboard.entry.v0'
STATE_SCHEMA = 'zoetic.blackboard.state.v0'

# kind -> does its content describe the world at a moment (and so go stale when the world changes)?
KINDS = {
    'observation': False,     # a published sensor packet (pointer to public/observations/<id>/)
    'robot_state': False,     # measured joints, gripper, end-effector pose per arm, from one packet
    'spatial': True,          # pointer to a scene-space state (spatial/scene_space), an estimate
    'estimate': True,         # a derived quantity filled in by a role (data completion)
    'assessment': True,       # an independent reading of the situation (second view)
    'intent': True,           # what a role is trying to do next and how it will check it
    'proposal': True,         # one concrete tool call somebody wants executed
    'claim': True,            # occupancy claim: resource + region + until when
    'review': True,           # allow / veto / needs_info on one proposal
    'decision': False,        # the arbiter's ruling (which proposal runs, which claim wins)
    'action_receipt': False,  # what the execution channel measured for one action
    'tool_result': False,     # a read-only tool's result (pointer + digest)
    'question': False,        # something a role needs to know
    'answer': False,          # reply to a question
    'control': False,         # execution seat granted / handed over / revoked
    'note': False,
}

# The division-of-labour table reduced to its write permissions. Reading is the same for all roles: the whole board.
# (What each role is *shown* when it runs — e.g. the reviewer not seeing the executor's reasoning — is a prompt rule.)
ROLES = {
    'host.observation': {'observation', 'robot_state'},                      # M04
    'host.tools': {'tool_result'},                                           # M05
    'host.execution': {'action_receipt', 'control'},                         # M06
    'host.arbiter': {'decision', 'control', 'note'},                         # M03
    'spatial': {'spatial'},                                                  # spatial/scene_space service
    'executor': {'intent', 'proposal', 'claim', 'question', 'answer', 'note'},
    'data_completer': {'estimate', 'answer', 'question', 'note'},
    'second_view': {'assessment', 'question', 'note'},
    'alternative_planner': {'proposal', 'intent', 'note'},
    'safety_reviewer': {'review', 'question'},
}
MODEL_ROLES = ('executor', 'data_completer', 'second_view', 'alternative_planner', 'safety_reviewer')
CONFIDENCE = ('measured', 'estimated', 'claimed', 'unknown')
VALID_UNTIL = ('superseded', 'world_mutation', 'action', 'sim_s', 'never')

# T6 design draft, 'mutates_world' tag. A tool not listed is treated as 'unknown'.
MUTATING_TOOLS = {'move_pose', 'set_gripper', 'wait_ticks', 'move_to', 'rotate_wrist', 'rotate_pitch', 'recover_pose',
                  'grasp_execute', 'action_cancel', 'surface_pinch', 'grasp_and_verify', 'carry_to', 'place_and_release',
                  'end_turn', 'run_program'}
READ_ONLY_TOOLS = {'observe', 'artifact_read', 'finish_episode', 'report_issue', 'compute', 'mark_point', 'geometry_query',
                   'align_plan', 'vision_ground', 'vision_segment', 'grasp_plan', 'action_query', 'reach_map',
                   'scene_truth', 'scene_truth_todos'}


class Rejected(ValueError):
    """The board refused an entry; the message says which rule."""


def entry(kind, role, written, body, *, model=None, instance=None, observations=(), actions=(), entries=(),
          confidence='unknown', value=None, until='superseded', until_value=None, robot=None, arm=None, obj=None,
          supersedes=None, ref=None):
    return {'schema': ENTRY_SCHEMA, 'kind': kind, 'author': {'role': role, 'model': model, 'instance': instance},
            'written': dict(written),
            'basis': {'observations': list(observations), 'actions': list(actions), 'entries': list(entries)},
            'confidence': {'level': confidence, 'value': value}, 'valid': {'until': until, 'value': until_value},
            'subject': {'robot': robot, 'arm': arm, 'object': obj}, 'supersedes': supersedes, 'ref': ref, 'body': body}


def check(item):
    """Format and permission rules that do not need the log. Raises Rejected."""
    kind, role = item.get('kind'), (item.get('author') or {}).get('role')
    if kind not in KINDS: raise Rejected(f'unknown kind {kind!r}')
    if role not in ROLES: raise Rejected(f'unknown role {role!r}')
    if kind not in ROLES[role]: raise Rejected(f'role {role} may not write {kind}')
    if item['confidence']['level'] not in CONFIDENCE: raise Rejected('unknown confidence level')
    if item['valid']['until'] not in VALID_UNTIL: raise Rejected('unknown validity rule')
    if any(part.startswith('private-') for part in (item.get('ref') or '').split('/')):
        raise Rejected('an entry may not point at a host-private file')
    written = item.get('written') or {}
    if not isinstance(written.get('round'), int) or not isinstance(written.get('world_mutation'), int):
        raise Rejected('written.round and written.world_mutation are required')
    basis = item['basis']
    if KINDS[kind] and not (basis['observations'] or basis['entries']):
        raise Rejected(f'{kind} must name the observation or entries it rests on')
    if role in MODEL_ROLES and item['confidence']['level'] == 'measured':
        raise Rejected('a model role may not label its own output as measured')
    body = item.get('body')
    if not isinstance(body, dict): raise Rejected('body must be an object')
    if kind == 'review':
        if body.get('verdict') not in ('allow', 'veto', 'needs_info'): raise Rejected('review verdict')
        if len(basis['entries']) < 1: raise Rejected('a review must name the proposal it reviews')
    if kind == 'claim':
        if not body.get('resource') or body.get('mode') not in ('exclusive', 'shared'):
            raise Rejected('claim needs resource and mode')
    if kind == 'control' and body.get('event') not in ('grant', 'handover', 'revoke'): raise Rejected('control event')
    return item
