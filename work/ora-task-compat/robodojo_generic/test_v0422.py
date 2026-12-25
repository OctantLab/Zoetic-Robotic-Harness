"""v0.4.22 offline tests: clean mode, the task time limit switch and the limits sentence, measured results of carry_to and
place_and_release, the per-condition scoring readout, and the three defects of Codex's third review (B1, E3, Q1; E1 and
E2 are covered with place_and_release and set_gripper).

Run: python -m pytest -q -p no:cacheprovider test_v0422.py
"""
import hashlib
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / 'tools'
sys.path.insert(0, str(TOOLS))

import prompt_mode


@pytest.fixture
def clean():
    prompt_mode.configure({'clean_prompts': True})
    yield
    prompt_mode.configure({})


def definition(name, description, properties, required=None):
    return {'name': name, 'description': description, 'inputSchema': {'type': 'object', 'properties': properties, 'required': required or []}}


def everything():
    """Every text block of ours that a model can be sent, as one string per block."""
    import composite_tools as ct, formal_cli, program_tools as pt, robot_profile
    names = {'grasp_and_verify', 'carry_to', 'place_and_release', 'end_turn', 'reach_map'}
    out = {'composite_notes': ct.notes(names, line=True), 'composite_notes_steps': ct.notes(names, line=False),
           'composite_defs': json.dumps(ct.definitions(definition, True)), 'program_notes': pt.notes(),
           'program_defs': json.dumps(pt.definitions(definition)), 'line_motion_note': formal_cli.line_motion_note()}
    for robot in ('b601', 'arx_x5'):
        p = robot_profile.load(robot)
        for name in ('POLICY_MANUAL.txt', 'MODEL_POLICY_MANUAL.txt', 'PRIVILEGED_MANUAL.txt', 'REACH_MANUAL.txt', 'NO_DEPTH_MANUAL.txt'):
            out[f'{robot}/{name}'] = p.manual(name, 'composite')
    return out


# ---- clean mode -----------------------------------------------------------------------------------------------------
#: sha256[:16] of the texts at harness-v0.4.21 that this version must not change when clean mode is off.
UNCHANGED_AT_V0421 = {('b601', 'POLICY_MANUAL.txt', 'composite'): None, ('b601', 'MODEL_POLICY_MANUAL.txt', 'composite'): None,
                      ('arx_x5', 'POLICY_MANUAL.txt', 'classic'): None,   # PRIVILEGED_MANUAL.txt was reworded in v0.4.40 (user 2026-11-16)
                      ('b601', 'REACH_MANUAL.txt', 'composite'): None}


def test_without_clean_mode_the_manuals_read_exactly_as_at_v0421():
    import robot_profile
    pins = json.loads((HERE / 'test_v0422_text_pins.json').read_text())
    for robot, name, toolset in UNCHANGED_AT_V0421:
        text = robot_profile.load(robot).manual(name, toolset)
        assert '[[' not in text and hashlib.sha256(text.encode()).hexdigest()[:16] == pins[f'{robot}/{name}/{toolset}'], (robot, name)
    import formal_tools
    assert hashlib.sha256(json.dumps(formal_tools.DESCRIPTIONS, sort_keys=True).encode()).hexdigest()[:16] == pins['descriptions']
    value = {'description': 'Rotate selected wrist joints by signed degrees; inspect actual execution feedback.'}
    assert prompt_mode.strip(value, formal_tools.CLEAN_PHRASES) is value                       # untouched when clean mode is off


ADVICE = ('Plan your own approach', 'do not establish a grasp', 'Verify lift-off', 'must remain stable', 'use it instead', 'Typical pattern',
          'Keep programs short', 'keep `result` up to date', 'so choose segments', 'continue from it', 'your decision', 'judge it from',
          'verify following', 'verify the object', 'verify from fresh', 'Verify placement', 'fresh RGB-D', 'Use it for closed loops', 'You may use it as', 'Use it before', 'compare with remaining_native_control_ticks')
NEVER = ('because the episode ends with the arms', 'start the way home', 'arms are back near their start poses', 'see task protocol', 'oracle runs')


def test_clean_mode_leaves_out_the_advice_and_keeps_the_interface(clean):
    blocks = everything()
    for where, text in blocks.items():
        assert '[[' not in text
        for phrase in ADVICE + NEVER: assert phrase not in text, (where, phrase)
    # what a tool needs to be called and read stays
    assert 'recover_cost' in blocks['composite_notes'] and 'error_xyz_m' in blocks['composite_defs'] and 'gripper_opened' in blocks['composite_defs']
    assert 'Syntax: r = call(' in blocks['program_notes'] and 'action_result.result.after.<arm>' in blocks['program_notes']
    assert 'the next call() does not return' in blocks['program_defs'] and 'line_partial:<reason>' in blocks['line_motion_note']
    assert 'controller_feedback lists thresholds' in blocks['b601/POLICY_MANUAL.txt'] and 'Each response gives observation' in blocks['b601/POLICY_MANUAL.txt']
    import formal_tools
    cleaned = prompt_mode.strip({'d': ['Rotate selected wrist joints by signed degrees; inspect actual execution feedback.',
                                       'Left-arm translation-only target; use only after its current orientation is already suitable.']}, formal_tools.CLEAN_PHRASES)
    assert cleaned == {'d': ['Rotate selected wrist joints by signed degrees.', 'Left-arm translation-only target.']}


def test_completion_hints_are_in_neither_mode():
    for where, text in everything().items():
        for phrase in NEVER: assert phrase not in text, (where, phrase)


def test_tool_results_carry_no_advice_in_clean_mode(clean):
    from test_composite import make
    w, t, c = make(); w.object_width = .03; w.contact_z = .82
    grasp = c.grasp_and_verify({'arm': 'left'}); carry = c.carry_to({'arm': 'left', 'position_m': [.05, 0., 1.0]})
    place = c.place_and_release({'arm': 'left', 'target_xy': [0., 0.], 'support_surface_z_m': .78, 'fingertip_offset_m': 0., 'held_below_fingertip_m': .04})
    for result in (grasp, carry, place): assert 'fresh RGB-D' not in json.dumps(result), result


# ---- task time limit and the limits sentence ------------------------------------------------------------------------
def session(**config):
    return types.SimpleNamespace(config={'toolset': 'composite', 'line_motion': True, 'program_tool': True,
                                         'workspace_bounds_m': {'x': [-1.5, 1.5], 'y': [-1.5, 1.5], 'z': [-.5, 1.5]}, **config}, original_native_step_limit=300)


def test_task_time_limit_follows_the_chosen_rule():
    import limits
    assert limits.resolve({}, 300) == {'rule': 'robodojo', 'original_ticks': 300, 'applied_ticks': 300, 'applied_seconds': 12.0, 'scale': 1.0,
                                       'deviation_from_original_episode_length': False}
    custom = limits.resolve({'task_time_limit': {'rule': 'custom', 'seconds': 120, 'ticks': 3000}}, 300)
    assert custom['applied_ticks'] == 3000 and custom['deviation_from_original_episode_length'] and custom['rule'] == 'custom'
    assert limits.resolve({'task_time_limit': {'rule': 'none'}}, 300)['applied_ticks'] == limits.NO_LIMIT_TICKS
    assert limits.resolve({'native_step_limit_scale': 2.0}, 300)['rule'] == 'robodojo_scaled'
    multiple = limits.resolve({'task_time_limit': {'rule': 'multiple', 'factor': 4.0}}, 300)
    assert multiple['applied_ticks'] == 1200 and multiple['rule'] == 'multiple' and multiple['deviation_from_original_episode_length']


def test_model_runs_have_no_simulated_time_limit_unless_told_otherwise():
    """User 2026-11-16: the total time limit of a task run is the model's own running time; simulated time is not part of it.
    (v0.4.22 to v0.4.41, user 2026-11-13: model runs defaulted to 4x the original budget.) Host modes keep the original budget."""
    import limits
    assert limits.MODEL_RUN_DEFAULT == 'none' and limits.MODEL_RUN_DEFAULT_FACTOR == 4.0
    source = (HERE / 'launch_formal.py').read_text()
    assert "(_limits.MODEL_RUN_DEFAULT if args.mode in _limits.POLICY_MODEL_MODES and args.native_step_limit_scale==1.0 else 'robodojo')" in source
    assert "p.add_argument('--task-time-limit',default=None" in source
    assert "p.add_argument('--policy-time-limit-s',type=int,default=3600" in source
    assert "p.add_argument('--policy-time-counts',choices=('model','wall'),default='model'" in source
    told = limits.sentence(session(task_time_limit={'rule': 'none'}))
    assert 'Task budget: none (the original RoboDojo limit for this task, 300 ticks, is not applied in this run).' in told
    assert 'When the budget is used up' not in told
    earlier = limits.sentence(session(task_time_limit={'rule': 'multiple', 'factor': 4.0}))
    assert 'Task budget: 1200 ticks (48 s of robot motion), set for this run; the original RoboDojo limit for this task (300 ticks) is not applied.' in earlier


def test_the_model_is_told_which_limits_apply(clean):
    import limits
    original = limits.sentence(session())
    assert 'Task budget: 300 ticks (12 s of robot motion), the original RoboDojo limit for this task.' in original
    assert 'at most 1.6 m or 9.6 rad' in original and '0.05 rad per tick, 0.02 rad per tick in the gentle moves' in original
    assert 'One action may last at most 500 ticks.' in original and 'at most 80 tool calls, 20 s of computation between calls, 1200 s in total' in original
    custom = limits.sentence(session(task_time_limit={'rule': 'custom', 'seconds': 120, 'ticks': 3000}))
    assert 'Task budget: 3000 ticks (120 s of robot motion), set for this run; the original RoboDojo limit for this task (300 ticks) is not applied.' in custom
    none = limits.sentence(session(task_time_limit={'rule': 'none'}))
    assert 'Task budget: none' in none and 'When the budget is used up' not in none
    prompt_mode.configure({}); assert limits.sentence(session()) == original        # facts: the same in both modes


# ---- carry_to: the error is reported and the policy says what it accepts ---------------------------------------------
def test_carry_to_reports_the_error_per_axis_and_takes_the_accepted_error_from_the_policy():
    from test_composite import make
    w, t, c = make(); w.pos['left'] = [.55, 0., 1.0]
    r = c.carry_to({'arm': 'left', 'position_m': [.604, 0., 1.0]})
    assert r['error_xyz_m'][0] > 0 and r['error_xyz_m'][1:] == [0., 0.] and abs(r['remaining_m'] - r['error_xyz_m'][0]) < 1e-4, r
    w, t, c = make(); w.contact_z = .99                                               # every step executes; the arm ends 1 cm above the target
    strict = c.carry_to({'arm': 'left', 'position_m': [.05, 0., .98], 'accept_error_m': .005})
    assert strict['reached'] is False and strict['failed_step'] is None and strict['tolerance_m'] == .005 and strict['error_xyz_m'][2] == -.01, strict
    w, t, c = make(); w.contact_z = .99
    assert c.carry_to({'arm': 'left', 'position_m': [.05, 0., .98]})['reached'] is True          # default 1.5 cm


# ---- place_and_release: measured opening, measured retreat -----------------------------------------------------------
PLACE = {'arm': 'left', 'target_xy': [0., 0.], 'support_surface_z_m': .78, 'fingertip_offset_m': 0., 'held_below_fingertip_m': .04}


def test_place_and_release_reports_what_was_measured_and_makes_no_claim_about_the_object():
    from test_composite import make
    w, t, c = make(); w.object_width = .03; w.contact_z = .82
    c.grasp_and_verify({'arm': 'left'})
    r = c.place_and_release(dict(PLACE))
    assert 'released' not in r and r['gripper_opened'] is True and r['retreated'] is True, r
    assert r['finger_gap_before_open_m'] == .03 and r['finger_gap_after_open_m'] == .088 and r['finger_opened_by_m'] == .058
    assert r['retreat_requested_m'] == .06 and abs(r['retreat_measured_m'] - .06) < 1e-6 and r['open_command_status'] == 'reached'


def test_a_retreat_that_did_not_happen_is_not_reported_as_done():
    # Codex review E1: the retreat failed to plan, the height did not change, and the result still said retreated=true.
    from test_composite import make
    w, t, c = make(); w.object_width = .03; w.contact_z = .82
    c.grasp_and_verify({'arm': 'left'}); inner = t._invoke_inner; seen = []
    def after_open_nothing_moves(name, args):
        if name == 'set_gripper': seen.append(name)
        if seen and name in ('move_pose', 'move_to'): w.fail_descent_below = 10.
        return inner(name, args)
    t._invoke_inner = after_open_nothing_moves
    r = c.place_and_release(dict(PLACE))
    assert r['gripper_opened'] is True and r['retreated'] is False and r['retreat_measured_m'] == 0. and c.interrupt_round, r
    import program_tools as pt
    space = {}; exec(pt.RUNNER[pt.RUNNER.index('def status(r):'):pt.RUNNER.index('_ns = {')], {'json': json}, space)
    assert space['status'](r)['ok'] is False and space['status'](dict(r, retreated=True))['ok'] is True


def test_an_open_that_did_not_reach_its_target_can_be_asked_again():
    # Codex review E2: the failed open was remembered as applied and the second request came back as a no_op.
    from test_composite import make
    w, t, c = make(); w.fingers['left'] = [.01, .01]; w.open_stalls = True
    first = c.set_gripper({'targets': {'left': 'open'}}); second = c.set_gripper({'targets': {'left': 'open'}})
    assert 'no_op' not in first and 'no_op' not in second and [n for n, _ in w.calls].count('set_gripper') == 2
    w.open_stalls = False
    third = c.set_gripper({'targets': {'left': 'open'}}); fourth = c.set_gripper({'targets': {'left': 'open'}})
    assert 'no_op' not in third and fourth.get('no_op') is True and [n for n, _ in w.calls].count('set_gripper') == 3
    w, t, c = make(); w.object_width = .03                                            # a close that stops on an object is still remembered
    c.set_gripper({'targets': {'left': 'close'}})
    assert c.set_gripper({'targets': {'left': 'close'}}).get('no_op') is True


# ---- B1: a program that does not read cannot hold the host -----------------------------------------------------------
def test_writing_to_a_program_that_does_not_read_gives_up_in_time():
    import program_tools as pt
    proc = subprocess.Popen(['sleep', '20'], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    try:
        started = time.monotonic()
        assert pt._write_line(proc, 'x' * (1 << 20), .4) is False and time.monotonic() - started < 3
    finally: proc.kill(); proc.wait()
    proc = subprocess.Popen(['cat'], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    try: assert pt._write_line(proc, 'x' * (1 << 20), 5) is True
    finally: proc.kill(); proc.wait()
    source = (HERE / 'program_tools.py').read_text()
    assert 'proc.stdin.write' not in source and 'proc.stdin.flush' not in source


# ---- E3: the arm is held even when the diagnostic cannot be written ----------------------------------------------------
def test_a_failed_diagnostic_write_does_not_skip_the_hold(tmp_path, monkeypatch):
    from test_v0421 import channel, action
    import formal_execution as FE
    made = channel(tmp_path, monkeypatch, None)
    def broken(session, act):
        made.session.backend.physics_step = lambda: 10
        raise RuntimeError('controller fault after physics advanced')
    sys.modules['ora.orchestrator.action_executor'].execute_runtime_action = broken
    held = []; monkeypatch.setattr(made, 'hold_measured', lambda arms, gripper=False: held.append(list(arms)))
    real_save = FE.save
    def save(path, value):
        if 'private-action-errors' in str(path): raise OSError('disk full')
        return real_save(path, value)
    monkeypatch.setattr(FE, 'save', save)
    state = made.execute(action(1))
    assert held == [['left']] and state['state'] == 'failed' and state['terminal'] and state['fault_handling_problems'] == 1, state
    assert made.active is None and state['executed_physics_steps'] == 10 and 'after' in state


# ---- Q1: a restarted queue lets go of runs whose processes are gone ----------------------------------------------------
def test_a_run_without_any_process_left_is_recognised(tmp_path):
    source = (TOOLS / 'queue_runner.py').read_text()
    space = {'Path': Path}; exec(source[source.index('def started_at('):source.index('state = read_state() if STATE.exists() else')], space)
    proc = tmp_path / 'proc'
    def process(pid, *argv): (proc / str(pid)).mkdir(parents=True); (proc / str(pid) / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in argv))
    process(100, 'python', 'something_else.py'); process(200, 'python', '-B', 'formal_worker.py', '--run', '/data/run-b')
    assert space['alive']('/data/run-a', {'state': 'running', 'pid': 4242}, proc) is False        # launcher gone, nothing mentions the run
    assert space['alive']('/data/run-b', {'state': 'running', 'pid': 4242}, proc) is True         # its worker is still there
    process(300, 'python', '-B', 'launch_formal.py', '--task', 'x')
    assert space['alive']('/data/run-a', {'state': 'running', 'pid': 300}, proc) is True          # the recorded launcher is alive
    assert space['alive']('/data/run-a', {}, tmp_path / 'missing') is True                        # cannot tell: not declared dead
    assert 'ORPHANED' in source and "job not restarted" in source


# ---- the scoring readout names the condition that is not met -----------------------------------------------------------
def test_the_private_readout_lists_every_remaining_condition_with_the_evaluators_own_result(tmp_path):
    import backend_isaac as B
    world = {'a': 0, 'b': 0, 'c': 0, 'asked': []}
    class Reward:
        def __init__(self):
            self.check_list = [[[('touch', 'a'), [('near', 'b'), ('near', 'c')]], [('home', 'a')]]]     # group 0: a AND (b OR c); group 1: home
            self.final_check_list = [[]]; self.trigger_check_list = [[]]; self.score_list = [[]]; self.query_list = [[]]
        def call_func_parser(self, check, env_idx):
            world['asked'].append(check); return world[check[1]] if check[0] != 'home' else 0
        def step(self):
            group = self.check_list[0][0] if self.check_list[0] else []
            for check in group:
                ok = self.call_func_parser(check, 0) >= 1 if isinstance(check, tuple) else any(self.call_func_parser(c, 0) > 0 for c in check)
                if not ok: return
            if self.check_list[0]: self.check_list[0].pop(0)
        def get_reward(self, final_check=False): return [0.0 if self.check_list[0] else 1.0]
        def get_score(self, reward): return [None]
    reward = Reward()
    env = types.SimpleNamespace(reward_manager=reward, take_action_cnt=[0], step_lim=50, success=[True])
    host = types.SimpleNamespace(environment=env, config={'task': 'unit'}, official_terminal=None, original_native_step_limit=50,
                                 _fault=lambda code: None, _persist_receipt=lambda receipt, **kw: receipt, output_root=tmp_path)
    guard = B.IsaacHostPrivate(host).start_scoring()
    reward.step(); world['a'] = 1; reward.step(); reward.step()                       # a holds from tick 2; b and c never
    asked = len(world['asked'])
    value = guard.finish()
    # v0.4.46: the reading without arms-home (v0.4.44) now also works on this stand-in manager. It asks the four remaining
    # conditions once more through the manager's plain call; the rows of `explained` below keep the manager's own counts.
    # v0.4.50 (Codex review of v0.4.49, item 07): it no longer asks again. Group 0 was evaluated by the manager on the last
    # tick (its own results are used) and does not hold, so group 1 is not reached, as under the original rules.
    assert len(world['asked']) == asked
    told = value['original_conditions_still_unmet']['explained']; first, second = told['sequential_groups']
    assert first['being_checked'] is True and first['first_condition_not_met'] == {'any_of': first['conditions'][1]['any_of']}
    touch = first['conditions'][0]
    assert touch['condition'] == 'touch a' and touch['last_value'] == 1.0 and touch['first_tick_positive'] == 2 and touch['evaluations'] == 3 and touch['changes'] == 1
    either = first['conditions'][1]['any_of']
    assert [row['condition'] for row in either] == ['near b', 'near c'] and all(row['last_value'] == 0.0 and row['evaluations'] == 2 for row in either)
    assert second['being_checked'] is False and second['first_condition_not_met'] is None and second['conditions'][0]['evaluations'] == 0
    assert value['original_final_task_condition'] is False and 'not task success' in value['evaluator_readout']
