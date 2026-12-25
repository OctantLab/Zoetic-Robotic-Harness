"""v0.4.23: fixes for Codex's review of v0.4.22 (R1-R7 and the protocol leftovers). Offline; no simulator, no model."""
import hashlib
import json
import sys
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


# ---- R1: a launcher that is still waiting for the GPU is not taken for dead ---------------------------------------------
def queue_functions():
    source = (TOOLS / 'queue_runner.py').read_text()
    space = {'Path': Path}; exec(source[source.index('def started_at('):source.index('state = read_state() if STATE.exists() else')], space)
    return space, source


def fake_proc(tmp_path):
    proc = tmp_path / 'proc'
    def process(pid, start, *argv):
        (proc / str(pid)).mkdir(parents=True); (proc / str(pid) / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in argv))
        (proc / str(pid) / 'stat').write_text(f'{pid} (python) S ' + ' '.join(['0']*18) + f' {start} 0 0')
    return proc, process


def test_a_waiting_launcher_without_a_status_file_is_alive_for_a_restarted_queue(tmp_path):
    space, source = queue_functions(); alive = space['alive']; proc, process = fake_proc(tmp_path)
    process(100, 5000, 'python', 'something_else.py'); process(300, 7000, 'python', '-B', 'launch_formal.py', '--task', 'x')
    assert space['started_at'](300, proc) == '7000'
    # no status file yet (the launcher waits for the GPU), no worker: only the queue's own record names the launcher
    assert alive('/data/run-a', {}, proc, launcher={'pid': 300, 'pid_start': '7000'}) is True
    # the same pid now belongs to a later process: that is not the recorded launcher
    assert alive('/data/run-a', {}, proc, launcher={'pid': 300, 'pid_start': '6000'}) is False
    assert alive('/data/run-a', {}, proc, launcher={'pid': 999, 'pid_start': '1'}) is False          # recorded launcher is gone
    assert alive('/data/run-a', {'state': 'starting', 'pid': 300, 'pid_start': '7000'}, proc) is True
    assert alive('/data/run-a', {}, proc) is True                 # no identity recorded anywhere (older state file): cannot tell, not declared dead
    assert alive('/data/run-a', {}, proc, launcher={'job': 'x', 'started': 1.}) is True
    assert "'pid': p.pid, 'pid_start': started_at(p.pid)" in source and 'alive(run, status, launcher=info)' in source


def test_the_launcher_records_itself_before_it_waits():
    source = (HERE / 'launch_formal.py').read_text()
    starting = source.index("{'state':'starting'"); announced = source.index("print('RUN',run,flush=True)"); waits = source.index("print('WAIT_GPU_LOCK'")
    assert starting < announced < waits and "'pid':os.getpid(),'pid_start':_pid_start" in source[starting:announced]


# ---- R7: every mode that calls a policy model gets the same default ----------------------------------------------------
def test_the_default_time_limit_follows_whether_a_policy_model_is_called():
    import limits
    assert limits.POLICY_MODEL_MODES == ('formal', 'smoke')
    source = (HERE / 'launch_formal.py').read_text()
    assert "if args.mode in _limits.POLICY_MODEL_MODES and args.native_step_limit_scale==1.0 else 'robodojo'" in source
    worker = (HERE / 'formal_worker.py').read_text()
    assert "args.mode=='smoke'" in worker           # the smoke mode does call the policy (formal_worker.py)


# ---- R3 / R2: clean mode covers the thin-object tools and the source-mode note -----------------------------------------
def test_thin_object_tools_can_be_combined_with_clean_and_keep_their_interface(clean):
    import pinch_tools, robot_profile
    source = (HERE / 'launch_formal.py').read_text()
    assert 'args.clean and (args.protocol_notes or args.grasp_journal)' in source and 'args.grasp_journal or args.thin_object_tools' not in source
    text = robot_profile.load('b601').manual('THIN_OBJECT_MANUAL.txt', 'composite')
    assert '[[' not in text and 'reach_map answers' in text and 'surface_pinch performs' in text and 'Both arms can be commanded' in text
    for advice in ('Use it before', 'cannot be pinched', 'Lift slowly', 'Retry with', 'hold an item down', 'observe after waits', 'manipulation notes'):
        assert advice not in text, advice
    cleaned = json.loads(prompt_mode.render(json.dumps(pinch_tools.definitions(definition))))
    prompt_mode.configure({})
    normal = json.loads(prompt_mode.render(json.dumps(pinch_tools.definitions(definition))))
    assert [d['name'] for d in cleaned] == [d['name'] for d in normal] == ['reach_map', 'surface_pinch']
    assert [d['inputSchema'] for d in cleaned] == [d['inputSchema'] for d in normal]              # same tools, same arguments
    assert 'verify lift-off' in normal[1]['description'] and 'verify lift-off' not in cleaned[1]['description']
    assert 'Finger closure is not a grasp. Arm-body clearance is not certified.' in cleaned[1]['description']


def test_without_clean_the_thin_object_texts_are_unchanged():
    import pinch_tools, robot_profile
    text = robot_profile.load('b601').manual('THIN_OBJECT_MANUAL.txt', 'composite')
    assert '[[' not in text and 'manipulation notes (not specific' in text and text.count('\n- ') == 6
    assert 'Deformable items keep moving after contact; observe after waits before judging.' in text
    normal = json.loads(prompt_mode.render(json.dumps(pinch_tools.definitions(definition))))
    assert 'Finger closure is not a grasp: verify lift-off and following in fresh observations. Arm-body clearance is not certified.' in normal[1]['description']
    assert pinch_tools.guide('a', 'b') == 'a'


def test_the_source_mode_note_loses_its_advice_in_clean_mode():
    import formal_cli
    normal = formal_cli.todos_note()
    assert normal.startswith('scene_read_all gives you the complete simulator description of the scene: call it once early. It writes')
    assert normal.endswith('and the task definition to know exactly what the end state must satisfy.')
    prompt_mode.configure({'clean_prompts': True})
    try: cleaned = formal_cli.todos_note()
    finally: prompt_mode.configure({})
    assert 'call it once early' not in cleaned and 'Use the meshes' not in cleaned and 'end state must satisfy' not in cleaned
    assert 'the measured mesh values are the real ones.' in cleaned and '/task/scene_read_all/' in cleaned and 'truth' not in normal      # v0.4.44: the tool and its folder are scene_read_all


# ---- R4: the retreat counts only when the move finished and the shortfall is within the stated tolerance ----------------
PLACE = {'arm': 'left', 'target_xy': [0., 0.], 'support_surface_z_m': .78, 'fingertip_offset_m': 0., 'held_below_fingertip_m': .04}


def placing(after_open):
    from test_composite import make
    w, t, c = make(); w.object_width = .03; w.contact_z = .82
    c.grasp_and_verify({'arm': 'left'}); inner = t._invoke_inner; opened = []
    def invoke(name, args):
        if name == 'set_gripper' and 'open' in (args.get('targets') or {}).values(): opened.append(1); return inner(name, args)
        if opened and name in ('move_pose', 'move_to'): return after_open(w, inner, name, args)
        return inner(name, args)
    t._invoke_inner = invoke
    return w, t, c


def test_a_partial_retreat_is_not_reported_as_done():
    import composite_tools as ct
    assert ct.retreat_tolerance(.02) == .005 and abs(ct.retreat_tolerance(.06) - .006) < 1e-12 and abs(ct.retreat_tolerance(.15) - .015) < 1e-12
    def short_and_not_reached(w, inner, name, args):
        # Codex's case: 2 cm asked, the arm rises 1.1 cm and the move ends as not_reached
        out = inner(name, args); z = w.pos['left'][2]; w.pos['left'][2] = z - .009
        out['action_result']['result'].update(execution_status='not_reached', failure_code='tracking_error')
        return out
    w, t, c = placing(short_and_not_reached)
    r = c.place_and_release(dict(PLACE, retreat_m=.02))
    assert r['gripper_opened'] is True and r['retreated'] is False and c.interrupt_round, r
    assert abs(r['retreat_measured_m'] - .011) < 1e-6 and abs(r['retreat_shortfall_m'] - .009) < 1e-6 and r['retreat_tolerance_m'] == .005
    assert r['retreat_move_status'] == 'tracking_error'
    def short_but_finished(w, inner, name, args):
        out = inner(name, args); w.pos['left'][2] -= .009; return out
    w, t, c = placing(short_but_finished)
    r = c.place_and_release(dict(PLACE, retreat_m=.02))
    assert r['retreated'] is False and r['retreat_move_status'] == 'finished', r         # finished, but 9 mm short of 2 cm
    def lagging_three_millimetres(w, inner, name, args):
        out = inner(name, args); w.pos['left'][2] -= .003; return out
    w, t, c = placing(lagging_three_millimetres)
    r = c.place_and_release(dict(PLACE))
    assert r['retreated'] is True and abs(r['retreat_shortfall_m'] - .003) < 1e-6 and r['retreat_tolerance_m'] == .006 and not c.interrupt_round, r
    def full_distance_but_cancelled(w, inner, name, args):
        out = inner(name, args); out['action_result']['result'].update(execution_status='cancelled', failure_code=None); return out
    w, t, c = placing(full_distance_but_cancelled)
    r = c.place_and_release(dict(PLACE))
    assert r['retreated'] is False and r['retreat_move_status'] == 'cancelled', r
    text = json.dumps(ct.definitions(definition, False))
    assert 'within retreat_tolerance_m of retreat_m (5 mm, or 10% of retreat_m if larger)' in text and 'retreat_shortfall_m' in text


# ---- R5: a settle wait that fails is part of carry_to's outcome -------------------------------------------------------
@pytest.mark.parametrize('line', [False, True])
def test_carry_to_does_not_report_reached_when_its_settle_wait_failed(line):
    from test_composite import make
    w, t, c = make(); c.line = line; inner = t._invoke_inner
    def invoke(name, args):
        out = inner(name, args)
        if name == 'wait_ticks': out['action_result'].update(state='cancelled'); out['action_result']['result'].update(execution_status='cancelled')
        return out
    t._invoke_inner = invoke
    r = c.carry_to({'arm': 'left', 'position_m': [.01, 0., 1.0]})
    assert r['reached'] is False and r['failed_step']['stage'] == 'settle' and r['stop_reason'] == 'cancelled' and r['steps'] == 1, r
    assert r['within_tolerance'] is True and c.interrupt_round                         # the arm is there; the tool as a whole did not finish
    w, t, c = make(); c.line = line
    ok = c.carry_to({'arm': 'left', 'position_m': [.01, 0., 1.0]})
    assert ok['reached'] is True and ok['failed_step'] is None and ok['steps'] == 1, ok


# ---- R6: "done within the original limit" is decided from the state at that limit, or left open ------------------------
def test_within_the_original_limit_is_true_false_or_unknown():
    from backend_isaac_scoring import within_original_limit as f
    state = lambda **kw: {'private_steps': 3, 'native_ticks': 3, 'sequential_groups_left': 0, 'triggered_groups_left': 0, 'end_only_groups_left': 0,
                          'counters_required_and_counted': [], 'triggered_counters_required_and_counted': [], 'environment_marked_failed': False, **kw}
    assert f(None, 10, None, True, 12)[0] is None
    assert f(300, 280, None, True, 1200)[0] is True and f(300, 300, state(), False, 300)[0] is False       # no extension: the final readout
    assert f(300, 100, None, False, 100)[0] is None                                                        # given less than the original
    assert f(300, 900, state(), True, 1200)[0] is True
    assert f(300, 900, state(sequential_groups_left=1), True, 1200)[0] is False                            # finished later, in the extra time
    assert f(300, 900, state(counters_required_and_counted=[[2, 1]]), True, 1200)[0] is False              # Codex: the counter got there at tick 5
    assert f(300, 900, state(triggered_counters_required_and_counted=[[1, 2]]), True, 1200)[0] is False
    assert f(300, 900, state(environment_marked_failed=True), False, 1200)[0] is False
    answer, why = f(300, 900, state(end_only_groups_left=1), True, 1200)
    assert answer is None and 'end-only' in why                                                           # Codex: the end check held only at tick 5
    assert f(300, 900, state(sequential_groups_left=None), True, 1200)[0] is None and f(300, 900, {'error': 'x'}, True, 1200)[0] is None
    assert f(300, 900, state(), False, 1200)[0] is True              # done at the original limit, undone afterwards: still "within the limit"


def scoring(tmp_path, reward, limit, applied):
    import backend_isaac as B
    env = types.SimpleNamespace(reward_manager=reward, take_action_cnt=[0], step_lim=applied, success=[True])
    host = types.SimpleNamespace(environment=env, config={'task': 'unit'}, official_terminal=None, original_native_step_limit=limit,
                                 _fault=lambda code: None, _persist_receipt=lambda receipt, **kw: receipt, output_root=tmp_path)
    return B.IsaacHostPrivate(host).start_scoring(), env


def test_the_state_at_the_original_limit_is_recorded_without_asking_the_evaluator(tmp_path):
    world = {'a': 0, 'asked': 0}
    class Reward:
        def __init__(self):
            self.check_list = [[[('touch', 'a')]]]; self.final_check_list = [[]]; self.trigger_check_list = [[]]; self.score_list = [[]]
            self.query_list = [[[[('count', 'a')], 2, 0]]]; self.trigger_query_list = [[]]
        def call_func_parser(self, check, env_idx): world['asked'] += 1; return world['a']
        def step(self):
            if self.check_list[0] and self.call_func_parser(self.check_list[0][0][0], 0) >= 1: self.check_list[0].pop(0)
            if self.call_func_parser(self.query_list[0][0][0][0], 0) >= 1: self.query_list[0][0][2] += 1
        def get_reward(self, final_check=False): return [1.0 if not self.check_list[0] and self.query_list[0][0][2] == self.query_list[0][0][1] else 0.0]
        def get_score(self, reward): return [None]
    reward = Reward(); guard, env = scoring(tmp_path, reward, limit=3, applied=12)
    world['a'] = 1
    reward.step(); reward.step(); world['a'] = 0; asked = world['asked']; reward.step()      # tick 3 = the original limit: group gone, counter 2 of 2
    assert world['asked'] == asked + 1                                                # the snapshot asked nothing (only the manager's own step did)
    world['a'] = 1; reward.step()                                                     # tick 4: the counter goes to 3, past its required number
    value = guard.finish()
    at = value['state_at_original_tick_limit']
    assert at['private_steps'] == 3 and at['sequential_groups_left'] == 0 and at['counters_required_and_counted'] == [[2, 2]], at
    assert value['met_within_original_tick_limit'] is True and value['original_final_task_condition'] is False       # done at the limit, lost afterwards
    assert value['private_steps_at_end'] == 4 and value['applied_tick_limit'] == 12 and 'basis' in ' '.join(value)

    # Codex's counter-example: the group clears on tick 1, the counter reaches its number only on tick 5; original limit 3
    world.update(a=0); reward = Reward(); reward.query_list = [[[[('count', 'a')], 1, 0]]]; guard, env = scoring(tmp_path, reward, limit=3, applied=12)
    world['a'] = 1; reward.check_list[0].pop(0)                                       # group met at once, without counting
    world['a'] = 0; reward.step(); reward.step(); reward.step(); reward.step(); world['a'] = 1; reward.step()
    value = guard.finish()
    assert value['original_final_task_condition'] is True and value['met_within_original_tick_limit'] is False, value
    assert 'counter' in value['met_within_original_tick_limit_basis']


def test_two_registrations_of_the_same_condition_keep_separate_statistics(tmp_path):
    world = {'x': 0}
    class Reward:
        def __init__(self):
            self.check_list = [[[('lift', {'label': 'x'})], [('lift', {'label': 'x'})]]]
            self.final_check_list = [[]]; self.trigger_check_list = [[]]; self.score_list = [[]]; self.query_list = [[]]; self.trigger_query_list = [[]]
        def call_func_parser(self, check, env_idx): return world['x']
        def step(self):
            if self.check_list[0] and self.call_func_parser(self.check_list[0][0][0], 0) >= 1: self.check_list[0].pop(0)
        def get_reward(self, final_check=False): return [0.0 if self.check_list[0] else 1.0]
        def get_score(self, reward): return [None]
    reward = Reward(); guard, env = scoring(tmp_path, reward, limit=50, applied=50)
    world['x'] = 1; reward.step(); world['x'] = 0; reward.step()                      # first lift met on tick 1; second asked once, not met
    row = guard.finish()['original_conditions_still_unmet']['explained']['sequential_groups'][0]['conditions'][0]
    assert row['evaluations'] == 1 and row['first_tick_positive'] is None and row['last_value'] == 0.0 and 'registered' not in row, row


# ---- program protocol leftovers ---------------------------------------------------------------------------------------
def test_a_program_line_that_is_json_but_not_an_object_ends_as_protocol_error_with_a_record(tmp_path):
    from test_v04 import run
    out, tools = run(tmp_path, "import os, time\nos.write(1, b'[1, 2]\\n')\ntime.sleep(2)")
    assert out['termination'] == 'protocol_error', out
    assert (tmp_path / 'program-runs' / out['program_id'] / 'record.json').is_file()


def test_a_log_that_is_not_a_list_does_not_lose_the_record(tmp_path):
    from test_v04 import run
    out, tools = run(tmp_path, "import os, json, time\nos.write(1, (json.dumps({'done': True, 'result': 7, 'log': 1}) + '\\n').encode())\ntime.sleep(2)")
    assert out['termination'] == 'completed' and out['result'] == 7 and out['log'] == ['1'], out
    assert (tmp_path / 'program-runs' / out['program_id'] / 'record.json').is_file()


def test_a_result_that_arrives_after_the_total_time_limit_is_not_completed(tmp_path, monkeypatch):
    import program_tools as pt
    from test_v04 import run
    monkeypatch.setattr(pt, 'WALL_LIMIT_S', .2)
    out, tools = run(tmp_path, "import time\ntime.sleep(.6)\nresult = 1")
    assert out['termination'] == 'stopped' and out['stopped'] == 'wall_limit' and out['result'] == 1, out


# ---- v0.4.24: the per-run policy time is a switch ------------------------------------------------------------------------
def test_the_policy_time_limit_is_taken_from_the_run_config():
    launcher = (HERE / 'launch_formal.py').read_text(); worker = (HERE / 'formal_worker.py').read_text(); tools = (HERE / 'formal_tools.py').read_text()
    assert "p.add_argument('--policy-time-limit-s',type=int,default=3600" in launcher and "if not 60<=args.policy_time_limit_s<=3600" in launcher
    assert "'max_new_call_wall_seconds':config['policy_time_limit_s']" in launcher
    assert "BUDGET_S=int(session.config.get('policy_time_limit_s') or 10**9)" in worker and 'BUDGET_S=3600' not in worker
    assert "'wall_time_s':int(self.session.config.get('policy_time_limit_s') or 3600)" in tools
