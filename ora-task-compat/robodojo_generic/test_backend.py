"""T2 step 1 offline tests: the narrow backend protocol and the forwarding Isaac/RoboDojo backend.

Run: PYTHONPATH=$R/ORA:$R/work $R/ora-runtime/robodojo-runtime/env/bin/python -m pytest -q -p no:cacheprovider test_backend.py
No simulator. A fake session records what the backend calls; where the harness has an existing code path for the same
thing (ActionChannel.hold_measured, the expressions in formal_io.publish) the test compares against that path.
"""
import ast
import json
import types
from pathlib import Path

import pytest

import backend_isaac as B
import backend_protocol as P
import workstation as W

HERE = Path(__file__).resolve().parent
torch = pytest.importorskip('torch')


class _Art:
    device = 'cpu'

    def __init__(self):
        self.data = types.SimpleNamespace(joint_vel=torch.arange(8.).reshape(1, 8) * .1, applied_torque=torch.arange(8.).reshape(1, 8) * -2.)
        self.targets = []

    def set_joint_position_target(self, tensor, joint_ids=None): self.targets.append((tensor.tolist(), list(joint_ids)))


def _session(**config):
    arts = {'left': _Art(), 'right': _Art()}
    robots = {arm: types.SimpleNamespace(arm_joint_indices=[0, 1, 2, 3, 4, 5], gripper_joint_indices=[6, 7], arm_name=arm + '_arm',
                                         gripper_name=arm + '_gripper') for arm in arts}
    manager = types.SimpleNamespace(robot_list=list(robots.values()), robot_key=[arts[a] for a in robots],
        process_name=lambda name: 'p_' + name,
        control_manager=types.SimpleNamespace(prev_control=[{'p_%s_%s' % (a, k): {'position': None} for a in arts for k in ('arm', 'gripper')}]))
    state = {'step': 12345, 'renders': 0, 'aborted': None, 'controls': []}
    env = types.SimpleNamespace(robot_manager=manager, take_action_cnt=[37], step_lim=1600,
                                render=lambda: state.__setitem__('renders', state['renders'] + 1))
    measured = {arm: {'arm_joint_qpos': [.1 * i + (0 if arm == 'left' else 1) for i in range(6)], 'gripper_finger_qpos': [.011, .012],
                      'gripper': .37, 'pose_xyz_xyzw': [.3, .1, .9, 0, 0, 0, 1]} for arm in arts}
    session = types.SimpleNamespace(config={'task': 'deposit_coin', 'robot': 'b601', **config}, environment=env, robots=robots,
        gripper_directives={}, pose_targets={}, is_terminal=False,
        _clock=lambda: state['step'], _proprioception=lambda: {'end_effectors': json.loads(json.dumps(measured))},
        observe=lambda destination: ({'observation_id': 'raw-1', 'destination': str(destination)}, []),
        status=lambda: {'phase': 'running', 'terminal': False},
        abort=lambda reason: state.__setitem__('aborted', reason),
        _run_native_control=lambda **kw: state['controls'].append(('original', kw)) or 3)
    session._state, session._arts = state, arts
    return session


def test_protocol_module_has_no_simulator_imports():
    tree = ast.parse((HERE / 'backend_protocol.py').read_text())
    names = {alias.name.split('.')[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    names |= {node.module.split('.')[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert names <= {'dataclasses', 'typing', 'time'}


def test_capability_table_is_complete_and_strict():
    table = P.capability_table({'hold_measured': True})
    assert set(table) == set(P.CAPABILITIES) and table['hold_measured'] == {'available': True}
    assert table['scene_truth']['available'] is False and table['scene_truth']['reason']
    with pytest.raises(ValueError): P.capability_table({'teleport': True})
    with pytest.raises(P.CapabilityUnavailable) as caught: P.require({'kind': 'real', 'capabilities': table}, 'scene_truth')
    assert caught.value.code == 'capability_unavailable:scene_truth'
    assert P.require({'kind': 'x', 'capabilities': table}, 'hold_measured')


def test_backend_implements_every_policy_method():
    backend = B.IsaacRobodojoBackend(_session())
    assert isinstance(backend, P.PolicyBackend)
    assert set(B.COVERAGE) == set(P.POLICY_METHODS) and all(callable(getattr(backend, name)) for name in P.POLICY_METHODS)


def test_describe_reports_capabilities_from_the_run_configuration():
    plain = B.IsaacRobodojoBackend(_session(), 'formal').describe()
    assert plain['protocol'] == P.PROTOCOL_VERSION and plain['arms'] == ['left', 'right'] and plain['time_model'] == 'paused_between_actions'
    assert plain['capabilities']['scene_truth']['available'] is False and plain['capabilities']['host_bench_override']['available'] is False
    assert plain['capabilities']['depth_camera']['available'] is True and plain['capabilities']['emergency_stop']['available'] is False
    direct = B.IsaacRobodojoBackend(_session(privileged_scene_info=True, depth_camera=False), 'calibration').describe()
    assert direct['capabilities']['scene_truth']['available'] and direct['capabilities']['host_bench_override']['available']
    assert direct['capabilities']['depth_camera']['available'] is False
    json.dumps(plain)


def test_clock_and_budget_equal_the_expressions_used_today():
    s = _session(native_step_limit_scale=4.0); s.original_native_step_limit = 400; b = B.IsaacRobodojoBackend(s)
    clock = b.clock(); budget = b.budget()
    assert clock.physics_step == s._clock() and clock.backend_s == s._clock() * .004 and clock.ticks == 37 and clock.kind == 'sim_physics'
    # formal_io.publish: max(0, int(step_lim) - int(take_action_cnt[0])); formal_worker run_status: the two raw numbers
    assert budget.ticks_left == max(0, int(s.environment.step_lim) - int(s.environment.take_action_cnt[0])) == 1563
    assert (budget.ticks_used, budget.ticks_allowed, budget.original_ticks_allowed, budget.scale) == (37, 1600, 400, 4.0)
    s.environment.take_action_cnt[0] = 1700
    assert b.budget().ticks_left == 0
    plain = _session(); assert B.IsaacRobodojoBackend(plain).budget().original_ticks_allowed == 1600


def test_joint_feedback_equals_the_formal_io_reads():
    s = _session(); out = B.IsaacRobodojoBackend(s).joint_feedback()
    manager = s.environment.robot_manager
    for arm, robot in s.robots.items():
        art = manager.robot_key[manager.robot_list.index(robot)]
        for kind, ids in (('arm', robot.arm_joint_indices), ('gripper', robot.gripper_joint_indices)):
            assert out[arm][kind + '_joint_velocity'] == art.data.joint_vel[0, ids].detach().cpu().tolist()
            assert out[arm][kind + '_applied_drive_effort'] == art.data.applied_torque[0, ids].detach().cpu().tolist()
        assert 'not calibrated fingertip force' in out[arm]['additional_feedback_source']['effort']


@pytest.mark.parametrize('gripper', [False, True])
def test_hold_makes_the_same_writes_as_the_execution_channel(gripper, tmp_path):
    import torch
    from formal_execution import ActionChannel
    old, new = _session(), _session(); B.attach(new)
    # Reference: the body ActionChannel.hold_measured had up to v0.4.16, kept here verbatim (reads through _proprioception).
    s = old; m = s.environment.robot_manager; measured = s._proprioception()['end_effectors']
    for arm in ['left', 'right']:
        robot = s.robots[arm]; art = m.robot_key[m.robot_list.index(robot)]
        if gripper:
            values = measured[arm]['gripper_finger_qpos']; ids = robot.gripper_joint_indices
            key = m.process_name(robot.gripper_name)
            s.gripper_directives[arm] = float(measured[arm]['gripper'])
        else:
            values = measured[arm]['arm_joint_qpos']; ids = robot.arm_joint_indices
            key = m.process_name(robot.arm_name); s.pose_targets[arm] = list(measured[arm]['pose_xyz_xyzw'])
        m.control_manager.prev_control[0][key]['position'] = list(values)
        art.set_joint_position_target(torch.tensor([values], device=art.device), joint_ids=ids)
    returned = ActionChannel(tmp_path, new).hold_measured(['left', 'right'], gripper=gripper)   # now goes through backend.hold
    for arm in ('left', 'right'):
        assert new._arts[arm].targets == old._arts[arm].targets and new._arts[arm].targets
    assert new.environment.robot_manager.control_manager.prev_control == old.environment.robot_manager.control_manager.prev_control
    assert new.gripper_directives == old.gripper_directives and new.pose_targets == old.pose_targets
    assert returned == new._proprioception()['end_effectors']


def test_hold_both_and_bad_argument():
    s = _session(); B.IsaacRobodojoBackend(s).hold(['left'], 'both')
    assert [ids for _, ids in s._arts['left'].targets] == [[0, 1, 2, 3, 4, 5], [6, 7]] and not s._arts['right'].targets
    assert s.gripper_directives == {'left': .37} and list(s.pose_targets) == ['left']
    with pytest.raises(ValueError): B.IsaacRobodojoBackend(s).hold(['left'], 'wrist')


def test_run_control_uses_whatever_is_installed_on_the_session_at_call_time(tmp_path):
    from formal_execution import ActionChannel
    s = _session(); b = B.IsaacRobodojoBackend(s); s.backend = b
    channel = ActionChannel(tmp_path, s)                      # asks the backend to put its stop condition into the control loop
    channel.stop.begin('a1'); channel.cancelled.add('a1')
    assert b.run_control(action_id='a1', reached=lambda m: False, budget=5) == 0 and s._state['controls'] == []
    channel.cancelled.clear()
    assert b.run_control(action_id='a1', reached=lambda m: False, budget=5) == 3
    assert s._state['controls'][0][0] == 'original' and s._state['controls'][0][1]['budget'] == 5


def test_idle_reports_physics_that_moved_while_waiting():
    s = _session(); b = B.IsaacRobodojoBackend(s); token = b.idle_begin()
    b.idle_pump(token); b.idle_pump(token)
    still = b.idle_end(token)
    assert s._state['renders'] == 2 and still.physics_advanced is False and still.physics_steps == 0
    s._state['step'] += 10
    assert b.idle_end(token).physics_advanced is True and b.idle_end(token).physics_steps == 10


def test_workcell_uses_the_declared_plane_without_simulator_direct_read():
    s = _session(); cell = B.IsaacRobodojoBackend(s).workcell()
    assert cell['table_plane'] == W.declared(s.config) and cell['table_plane']['kind'] != 'scene_truth'
    b = B.IsaacRobodojoBackend(s); b.motion.set_table_plane({'kind': 'depth_estimate', 'table_top_z_m': .76586, 'source': 'test'})
    assert b.workcell()['table_plane']['table_top_z_m'] == .76586   # T2 step 9: the plane is a declared motion option


def test_lifecycle_forwards_and_unwrapped_parts_say_so():
    s = _session(); b = B.IsaacRobodojoBackend(s)
    assert b.status() == {'phase': 'running', 'terminal': False} and b.is_terminal is False
    assert b.observe('/x')[0]['destination'] == '/x' and b.proprioception()['end_effectors']['left']['gripper'] == .37
    b.abort('test'); assert s._state['aborted'] == 'test'
    kin = b.kinematics()                                             # T2 step 10: one handle, every listed method
    assert kin is b.kinematics() and all(callable(getattr(kin, name)) for name in P.KINEMATICS_METHODS)
    assert B.IsaacHostPrivate(s)._physics_callbacks == []            # per-step subscription: test_backend_step6.py


def test_attach_keeps_the_two_faces_apart_and_writes_the_host_file(tmp_path):
    s = _session(); policy, host = B.attach(s, tmp_path, 'acceptance')
    assert s.backend is policy and isinstance(host, P.HostPrivate)
    assert all(value is not host for value in vars(policy).values()) and not hasattr(s, 'host_backend')
    info = json.loads((tmp_path / 'backend-info.json').read_text())
    assert info['policy_backend']['mode'] == 'acceptance' and set(info['host_private']['members']) == set(B.HOST_COVERAGE)
    assert not (tmp_path / 'public').exists()


def test_worker_attaches_the_backend_right_after_session_start():
    lines = (HERE / 'formal_worker.py').read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if 'session.start()' in line)
    attach = next(i for i, line in enumerate(lines) if 'backend_isaac.attach(session,run,args.mode)' in line)
    assert 0 < attach - start <= 2
    # The host transfer fixture timestamps its live geometry using the same public step clock as the egg audit.
    # test_backend_step2.py independently prohibits direct simulator clock reads.
    import re
    readers = sorted(p.name for p in HERE.glob('*.py') if not p.name.startswith('test_') and not p.name.startswith('backend_isaac')
                     and re.search(r'\.backend\.(%s)\b' % '|'.join(P.POLICY_METHODS), p.read_text()))
    assert readers == ['acceptance_checks.py', 'calibration_bench.py', 'composite_tools.py', 'egg_pose_audit.py', 'formal_execution.py', 'formal_io.py', 'formal_tools.py', 'formal_worker.py',
                       'line_motion.py', 'pinch_tools.py', 'program_tools.py', 'truth_tools.py']   # steps 10 and 12 added the last-but-one and last
    assert set(re.findall(r'\.backend\.(\w+)', (HERE / 'acceptance_checks.py').read_text())) == {'physics_step'}


def test_retain_arm_target_is_the_write_line_motion_made():
    old, new = _session(), _session(); q = [.1, -.2, .3, .4, -.5, .6]
    m = old.environment.robot_manager; key = m.process_name(old.robots['left'].arm_name)
    retained = m.control_manager.prev_control[0]; retained[key] = {**retained[key], 'position': q}      # v0.4.16 line_motion.stream
    B.IsaacRobodojoBackend(new).retain_arm_target('left', q)
    assert new.environment.robot_manager.control_manager.prev_control == m.control_manager.prev_control
    assert not new._arts['left'].targets and new.pose_targets == old.pose_targets                       # drive not commanded, bookkeeping untouched


def test_drive_targets_are_written_only_in_the_backend():
    import re
    from pathlib import Path
    here = Path(__file__).resolve().parent; found = {}
    for path in sorted(here.glob('*.py')):
        if path.name.startswith('test_'): continue
        hits = len(re.findall(r'prev_control|set_joint_position_target', path.read_text()))
        if hits: found[path.name] = hits
    assert set(found) == {'backend_isaac.py'}, found
