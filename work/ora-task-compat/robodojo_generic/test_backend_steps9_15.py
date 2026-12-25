"""T2 steps 9-15: declared motion options, kinematics handle, task events, scene gate, tool registry, the static check that
the tool layer / execution channel / executor / coordinator no longer reach into the simulator, and the fake backend."""
import ast
import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import backend_fake as F
import backend_isaac as B
import backend_protocol as P
import line_motion
from motion_options import MotionOptions
from tool_registry import GROUPS, REQUIRES, ToolRegistry

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('ROBOTICS_ROOT') or HERE.parents[2])

# --- step 14: static check ---------------------------------------------------------------------------------------------
#: Modules that must work against the narrow protocol alone.
CHECKED = ('formal_tools.py', 'composite_tools.py', 'program_tools.py', 'pinch_tools.py', 'oblique_candidates.py',
           'line_motion.py', 'formal_execution.py', 'formal_io.py', 'formal_worker.py', 'workstation.py',
           'motion_options.py', 'tool_registry.py')
#: Simulator / ORA-session internals: none of these may be read as an attribute or a name in a checked module.
BANNED = {'environment', 'robot_manager', 'reward_manager', 'sim_step', 'step_lim', 'take_action_cnt', 'layout_manager',
          'scene_manager', 'ik_solver', '_proprioception', '_clock', '_run_native_control', '_task_instruction',
          '_persist_receipt', '_fault', 'pose_targets', 'gripper_directives', 'home_joints', 'home_poses', 'native_action_limit',
          'max_sim_steps', 'drive_diagnostics', 'line_table_z', 'line_speed_scale', 'line_goal_joints', 'resolve_tool_surface'}
#: ORA imports still allowed, with the reason. Everything under ora.environment.backends is refused.
ALLOWED_ORA_IMPORTS = {
    'formal_execution.py': {'ora.orchestrator.action_executor': 'the action executor the channel submits to (backend-neutral ORA layer)',
                            'ora.contracts': 'action schema constant'}}


def _uses(path):
    tree = ast.parse(path.read_text()); names, imports = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute): names.add(node.attr)
        elif isinstance(node, ast.Name): names.add(node.id)
        elif isinstance(node, ast.Import): imports |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module: imports.add(node.module)
    return names, imports


def test_checked_modules_do_not_reach_into_the_simulator():
    problems = []
    for name in CHECKED:
        names, imports = _uses(HERE / name)
        problems += [f'{name}: uses {hit}' for hit in sorted(names & BANNED)]
        allowed = ALLOWED_ORA_IMPORTS.get(name, {})
        problems += [f'{name}: imports {module}' for module in sorted(imports)
                     if (module == 'ora' or module.startswith('ora.')) and module not in allowed]
        problems += [f'{name}: imports {module}' for module in sorted(imports) if module in ('isaacsim', 'omni', 'pxr', 'curobo', 'torch')]
    assert problems == []


def test_the_static_check_would_catch_a_regression(tmp_path):
    bad = tmp_path / 'bad.py'; bad.write_text('def f(session):\n    from ora.environment.backends.robodojo import ik\n    return session.environment.step_lim\n')
    names, imports = _uses(bad)
    assert {'environment', 'step_lim'} <= names & BANNED and 'ora.environment.backends.robodojo' in imports


def test_simulator_modules_are_imported_only_on_the_backend_side():
    """The simulator backend of ORA is imported by the backend files, the adapter, the bench / check scripts and nothing else."""
    hits = sorted(p.name for p in HERE.glob('*.py') if not p.name.startswith('test_')
                  and 'ora.environment.backends.robodojo' in p.read_text() and p.name not in CHECKED)
    assert set(hits) <= {'backend_isaac.py', 'backend_isaac_kinematics.py', 'backend_isaac_scoring.py', 'adapter.py', 'calibration_bench.py',
                         'direct_scene.py', 'cloth_bench.py', 'mechanism_checks.py', 'acceptance_checks.py', 'launch.py', 'model_backends.py'}, hits


# --- step 9: motion options --------------------------------------------------------------------------------------------
def test_motion_options_keep_the_rules_the_session_attributes_had():
    options = MotionOptions()
    assert options.installed is False and options.table_top_z_m is None and options.speed_scale == 1.
    options.set_table_plane({'table_top_z_m': .765, 'kind': 'declared_cell_constant'})
    assert options.installed and options.table_top_z_m == .765
    with pytest.raises(RuntimeError):
        with options.slowed(.5):
            assert options.speed_scale == .5
            raise RuntimeError('a stage failed')
    assert options.speed_scale == 1.                                  # restored also when the block raises, as the finally did
    options.set_goal_joints('left', [1, 2, 3])
    assert options.take_goal_joints('right') is None and options.take_goal_joints('left') == [1, 2, 3] and options.take_goal_joints('left') is None
    options.set_goal_joints('left', [1]); options.clear_goal_joints('left'); options.clear_goal_joints('left')
    assert options.as_dict()['goal_joints_pending'] == []


def _isaac_session(**config):
    env = types.SimpleNamespace()
    return types.SimpleNamespace(config=config, environment=env, robots={'left': None, 'right': None},
                                 pose_targets={}, gripper_directives={'left': .9}, home_joints={'left': [0, 1]}, home_poses={'left': [0] * 7},
                                 _task_instruction=lambda: 'put the coin in', native_action_limit=300, max_sim_steps=3000)


def test_isaac_backend_forwards_the_step_9_to_12_reads():
    s = _isaac_session(); b = B.IsaacRobodojoBackend(s)
    assert b.home('left') == {'joints': [0, 1], 'pose': [0] * 7} and b.home('right') is None
    b.record_pose_target('left', np.arange(7)); assert s.pose_targets['left'] == [0., 1., 2., 3., 4., 5., 6.]
    assert b.gripper_directive('left') == .9 and b.task_instruction() == 'put the coin in'
    events = b.task_events(); assert events.opponent_turns() == 0 and events.opponent_queue_len() == 0      # no opponent: as before
    s.environment.query_support_times = [3]; s.environment.support_arm_action = [[1, 2]]
    assert events.opponent_turns() == 3 and events.opponent_queue_len() == 2
    assert b.has('scripted_task_events') is False and b.has('scene_truth') is False and b.has('depth_camera') is True
    s.environment.interact = True; assert b.has('scripted_task_events') is True
    with pytest.raises(ValueError): b.has('telepathy')
    assert isinstance(b, P.PolicyBackend) and set(B.COVERAGE) == set(P.POLICY_METHODS)


def test_scene_gate_opens_only_for_a_direct_read_run_or_a_host_bench():
    closed = B.IsaacRobodojoBackend(_isaac_session())
    with pytest.raises(P.CapabilityUnavailable) as refused: closed.scene_access()
    assert refused.value.code == 'capability_unavailable:scene_truth'
    assert closed.scene_access(host_bench=True) is closed._session.environment
    opened = B.IsaacRobodojoBackend(_isaac_session(privileged_scene_info=True))
    assert opened.scene_access() is opened._session.environment
    source = (HERE / 'truth_tools.py').read_text()
    assert 'session.environment' not in source and source.count('session.backend.scene_access(') == 2


def test_host_face_sets_the_three_copies_of_the_episode_limit_together():
    s = _isaac_session(); s.environment.step_lim = 300; host = B.IsaacHostPrivate(s)
    host.set_episode_ticks(1200)
    assert host.episode_limits() == {'applied': 1200, 'session_native_action_limit': 1200, 'session_max_sim_steps': 12000}
    assert list(host.episode_limits()) == ['applied', 'session_native_action_limit', 'session_max_sim_steps']   # order in motion-options.json


# --- step 13: registry -------------------------------------------------------------------------------------------------
def _definition(name): return {'name': name, 'description': name, 'inputSchema': {}}


def test_registry_keeps_order_and_withdraws_what_the_backend_cannot_do():
    registry = ToolRegistry(); handler = lambda name, arguments: (name, arguments)
    registry.add([_definition(n) for n in ('move_pose', 'mark_point', 'observe', 'align_plan')], 'ora_runtime')
    registry.add([_definition('scene_truth'), _definition('end_turn')], 'harness', handler)
    with pytest.raises(ValueError): registry.add([_definition('observe')], 'harness')
    registry.drop(('observe',)); registry.add([_definition('observe')], 'harness', handler)
    assert registry.names() == ['move_pose', 'mark_point', 'align_plan', 'scene_truth', 'end_turn', 'observe']
    registry.rewrite(lambda definitions: [dict(d, description=d['description'].upper()) for d in definitions])
    assert registry.definition('move_pose')['description'] == 'MOVE_POSE' and registry.definition('nothing') is None
    with pytest.raises(ValueError): registry.rewrite(lambda definitions: definitions[1:])
    assert registry.handler('move_pose') is None and registry.handler('scene_truth') is handler
    real = F.FakeBackend(capabilities=F.REAL_ROBOT)
    gone = registry.withdraw_unavailable(real.has)
    assert gone == [{'name': 'scene_truth', 'requires': 'scene_truth'}, {'name': 'end_turn', 'requires': 'scripted_task_events'}]
    assert registry.names() == ['move_pose', 'mark_point', 'align_plan', 'observe']
    blind = F.FakeBackend(capabilities=[c for c in F.REAL_ROBOT if c != 'depth_camera'])
    assert [g['name'] for g in registry.withdraw_unavailable(blind.has)] == ['mark_point', 'align_plan']
    assert {row['name']: row['group'] for row in registry.table()} == {'move_pose': 'motion', 'observe': 'observation'}
    assert set(REQUIRES) <= set(GROUPS) and set(REQUIRES.values()) <= set(P.CAPABILITIES)


#: sha256 of the tool definitions (sorted keys, indent 1) TaskTools built at harness-v0.4.27, per configuration.
#: b601_nodepth is the one deliberate change: align_plan reads depth and is no longer offered in an RGB-only run.
GOLDEN = {'b601_default': 'b07b2368b7ff9122', 'b601_models': '7fa7d5abe41ac222', 'b601_clean': 'ecc3677126750287',
          'b601_direct': 'b2bcbb6675010ddb',      # v0.4.44: scene_read / scene_read_all (dcb20b02e3c4b5e3 with the names and wording until v0.4.43)
          'b601_thin': '09e0fef68073ece1', 'b601_classic': 'd11b41ca4608a7ed',
          'arx_interact': '868c6e0764b4601b', 'arx_classic': 'd117af55974d7841'}
_BASE = {'task': 'deposit_coin', 'workspace_bounds_m': {'x': [-1, 1], 'y': [-1, 1], 'z': [0, 2]}, 'model_backends': 'disabled'}
_B601 = dict(_BASE, robot='b601', toolset='composite', line_motion=True, program_tool=True)
CASES = {'b601_default': _B601, 'b601_models': dict(_B601, model_backends='isolated'), 'b601_nodepth': dict(_B601, depth_camera=False),
         'b601_clean': dict(_B601, clean_prompts=True),
         'b601_direct': dict(_B601, privileged_scene_info=True, reach_map_tool=True, scene_truth_todos=True),
         'b601_thin': dict(_BASE, robot='b601', toolset='composite', line_motion=True, thin_object_tools=True),
         'b601_classic': dict(_BASE, robot='b601', toolset='classic'),
         'arx_interact': dict(_BASE, robot='arx_x5', toolset='composite', program_tool=True),
         'arx_classic': dict(_BASE, robot='arx_x5', toolset='classic', reach_map_tool=True)}


def _task_tools(tag, tmp_path, monkeypatch):
    if not (ROOT / 'ORA/ora').is_dir() or not (ROOT / 'work/ora-b601-pickup/robot/geometry-audit.json').exists():
        pytest.skip('ORA sources or the B601 robot files are not at ROBOTICS_ROOT')
    for entry in (str(ROOT / 'ORA'), str(ROOT / 'work/ora-b601-pickup')): monkeypatch.syspath_prepend(entry)
    import prompt_mode
    config = CASES[tag]; monkeypatch.setattr(prompt_mode, 'CLEAN', bool(config.get('clean_prompts')))
    import formal_tools
    run = tmp_path / tag; (run / 'public/task').mkdir(parents=True)
    publisher = types.SimpleNamespace(public=run / 'public', raw_names={}, current={'observation_id': 'obs-1'}, started=0.,
                                      raw=({'observation_id': 'obs-1'}, run))
    session = types.SimpleNamespace(config=config, robots={'left': None, 'right': None}, _task_instruction=lambda: 'task',
                                    environment=types.SimpleNamespace(interact=tag == 'arx_interact'),
                                    probe_motion=lambda *a, **k: {}, align_plan=lambda *a, **k: {})
    B.attach(session)
    monkeypatch.setattr(formal_tools.TaskTools, 'refresh_pointer', lambda self: None)
    return formal_tools.TaskTools(run, publisher, session, types.SimpleNamespace()), run


@pytest.mark.parametrize('tag', sorted(GOLDEN))
def test_the_policy_is_offered_exactly_the_tools_of_v0427(tag, tmp_path, monkeypatch):
    tools, run = _task_tools(tag, tmp_path, monkeypatch)
    text = json.dumps(tools.definitions(), indent=1, sort_keys=True, ensure_ascii=False)
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == GOLDEN[tag]
    table = json.loads((run / 'tool-registry.json').read_text())
    assert [row['name'] for row in table['offered']] == [d['name'] for d in tools.definitions()] and table['withdrawn_for_missing_capability'] == []
    assert all(row['group'] != 'other' for row in table['offered']), [row for row in table['offered'] if row['group'] == 'other']


def test_an_rgb_only_run_is_not_offered_any_tool_that_reads_depth(tmp_path, monkeypatch):
    tools, run = _task_tools('b601_nodepth', tmp_path, monkeypatch)
    names = [d['name'] for d in tools.definitions()]
    assert not {'mark_point', 'geometry_query', 'align_plan'} & set(names)
    assert tools.withdrawn == [{'name': 'align_plan', 'requires': 'depth_camera'}]      # offered until v0.4.27 although the manual said it was not
    with pytest.raises(ValueError, match='tool_disabled'): tools._invoke_inner('align_plan', {})
    default, _ = _task_tools('b601_default', tmp_path, monkeypatch)
    assert [n for n in (d['name'] for d in default.definitions()) if n not in ('mark_point', 'geometry_query', 'align_plan')] == names


# --- step 15: the fake backend -----------------------------------------------------------------------------------------
def test_fake_backend_implements_the_protocol_without_a_simulator():
    backend = F.FakeBackend()
    assert isinstance(backend, P.PolicyBackend) and isinstance(backend.kinematics(), P.KinematicsService)
    assert set(F.COVERAGE) == set(P.POLICY_METHODS) and all(callable(getattr(backend.kinematics(), n)) for n in P.KINEMATICS_METHODS)
    assert not {'isaacsim', 'omni', 'pxr', 'curobo', 'ora'} & _uses(HERE / 'backend_fake.py')[1]
    described = backend.describe()
    assert described['time_model'] == 'paused_between_actions' and described['capabilities']['scene_truth']['available'] is False


def test_a_real_robot_capability_set_refuses_what_it_does_not_have():
    backend = F.FakeBackend(capabilities=F.REAL_ROBOT)
    assert backend.describe()['time_model'] == 'free_running' and backend.clock().kind == 'robot_monotonic'
    for call, capability in ((backend.scene_access, 'scene_truth'), (backend.task_events, 'scripted_task_events'), (backend.task_source_root, 'scene_truth')):
        with pytest.raises(P.CapabilityUnavailable) as refused: call()
        assert refused.value.code == f'capability_unavailable:{capability}' and refused.value.backend_kind == 'fake_gantry'
    with pytest.raises(P.CapabilityUnavailable): P.require(backend.describe(), 'official_scoring')
    assert P.require(backend.describe(), 'emergency_stop') is True
    assert backend.idle_end(backend.idle_begin()).max_joint_drift_rad == 0.      # a free-running backend reports drift, not "paused"
    with pytest.raises(ValueError): F.FakeBackend(capabilities=('telepathy',))


class _Execution:
    """What the line executor uses of the stock executor's action object."""
    def __init__(self, session, arm, action='move_pose'):
        self.session, self.arms, self.action = session, [arm], {'action': action, 'action_id': 'act-1'}
        self.before = session.backend.proprioception()['end_effectors']; self.held_targets = {}; self.journal = []; self.tracking = {}
        self.used = 0; self.segments = {arm: []}; self.begun = None; self.result = None
    def arm_key(self, arm): return self.session.backend.arm_key(arm)
    def begin(self, keys): self.begun = list(keys)
    def finish(self, **result): self.result = result; return result


def _move(backend, target, interaction='precision', config=None):
    session = F.FakeSession(backend, {'workspace_bounds_m': {'x': [-1, 1], 'y': [-1, 1], 'z': [0, 2]}})
    execution = _Execution(session, 'left')
    out = line_motion.execute(execution, {'left': target}, {'left': interaction}, None, config or {})
    return out, execution


DOWN = [0., 0., 0., 1.]


def test_line_executor_reaches_a_target_on_the_fake_backend():
    backend = F.FakeBackend(); out, execution = _move(backend, [.2, .1, .9, *DOWN])
    assert out['status'] == 'reached' and out['strategy'] == 'line' and out['extra']['line_motion']['path'] == 'requested'
    assert np.allclose(backend.q['left'][:3], [.2, .1, .9], atol=.01) and execution.begun == ['left_arm']
    assert execution.used == out['extra']['line_motion']['executed']['ticks'] == backend.ticks > 0 and len(execution.journal) == backend.ticks
    assert backend.pose_targets['left'][:3] == [.2, .1, .9] and backend.backtrack and execution.segments['left'][0]['reached'] is True


def test_line_executor_goes_slower_inside_a_slowed_block():
    fast = F.FakeBackend(); _move(fast, [0., 0., .7, *DOWN])
    slow = F.FakeBackend()
    with slow.motion.slowed(.2): _move(slow, [0., 0., .7, *DOWN])
    assert slow.ticks > fast.ticks and slow.motion.speed_scale == 1.


def test_line_executor_stops_at_an_obstruction_and_at_a_keep_out_box():
    backend = F.FakeBackend(); backend.floor_z = .85                     # something solid at 0.85 m
    out, _ = _move(backend, [0., 0., .7, *DOWN])
    assert out['status'] == 'not_reached' and out['code'] == 'controller_stalled' and abs(backend.q['left'][2] - .85) < 1e-9
    assert np.allclose(backend.target['left'], backend.q['left'])        # the drive holds where the arm is, not at the last waypoint
    boxed = F.FakeBackend(); boxed.keep_out = [((-.05, .25, .5), (.05, .35, 1.5))]
    out, _ = _move(boxed, [0., .6, 1., *DOWN])
    summary = out['extra']['line_motion']
    assert out['status'] == 'not_reached' and out['code'].startswith('line_partial:') and 0 < summary['planned_fraction'] < .5
    assert boxed.q['left'][1] < .25 and summary['blocked']['collision_pair'] == ['controlled_point', 'keep_out_box']


def test_line_executor_refuses_a_target_outside_the_workspace_and_uses_stored_goal_joints():
    backend = F.FakeBackend(); out, execution = _move(backend, [0., 0., 2.5, *DOWN])
    assert out['status'] == 'plan_rejected' and out['code'] == 'workspace_target_z' and backend.ticks == 0 and execution.begun is None
    home = F.FakeBackend(); home.q['left'] = np.array([.4, .2, 1.2, 0., 0., 0.]); goal = home.home('left')
    home.motion.set_goal_joints('left', goal['joints'])
    out, _ = _move(home, goal['pose'], 'free_space')
    assert out['status'] == 'reached' and out['extra']['line_motion']['path'] == 'joint_goal' and home.motion.take_goal_joints('left') is None
    assert np.allclose(home.q['left'], goal['joints'], atol=.01)


def test_the_stop_condition_ends_a_stream_and_the_arm_holds_there():
    backend = F.FakeBackend(); stop = P.StopCondition(lambda: (5, 60.)); backend.guard_control(stop)
    stop.begin('act-1'); out, _ = _move(backend, [0., 0., .2, *DOWN]); stop.end()
    assert 'act-1' in stop.cancelled and backend.ticks == 6 and out['status'] == 'not_reached'
    assert np.allclose(backend.target['left'], backend.q['left'])        # retain_arm_target: not chasing the last waypoint
    stop.begin('act-1'); again, _ = _move(backend, [0., 0., .2, *DOWN])
    assert backend.ticks == 6 and again['status'] == 'not_reached'       # an action that is already stopped does not move at all


def test_episode_budget_ends_a_stream_on_the_fake_backend():
    backend = F.FakeBackend(ticks_allowed=4); out, _ = _move(backend, [0., 0., .2, *DOWN])
    assert backend.ticks == 4 and backend.is_terminal and out['code'] == 'episode_terminal_during_execution'


def test_composite_tools_read_through_any_backend():
    import composite_tools as ct, robot_profile
    backend = F.FakeBackend(capabilities=F.REAL_ROBOT); session = F.FakeSession(backend, {'robot': 'arx_x5', 'toolset': 'composite', 'line_motion': True})
    tools = types.SimpleNamespace(session=session, profile=robot_profile.load('arx_x5'), publisher=types.SimpleNamespace(current={'observation_id': 'obs'}),
                                  channel=types.SimpleNamespace(), project=lambda v: v, _invoke_inner=lambda name, args: {'action_result': {'state': 'completed', 'executed_physics_steps': 0, 'result': {'execution_status': 'reached', 'failure_code': None}}})
    composite = ct.Composite(tools)
    cost = composite.recover_cost({'targets': {'left': 'home'}})
    assert cost['largest_joint_travel_rad'] == 0. and cost['ticks_left_before'] == 1000
    with composite.gentle(): assert backend.motion.speed_scale == .5
    assert backend.motion.speed_scale == 1. and composite.clear_way_home({'targets': {'left': 'home'}}) is None   # already there
    with pytest.raises(P.CapabilityUnavailable): composite.end_turn({})   # no scripted opponent on this backend: refused, not faked
