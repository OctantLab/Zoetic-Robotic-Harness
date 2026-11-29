"""T2 step 7: original task scoring lives on the backend side (backend_isaac_scoring.py) and the coordinator starts it
through the host face. The class was moved without a change; its text is pinned so a later edit is a deliberate one."""
import hashlib
import re
import types
from pathlib import Path

import pytest

import backend_isaac as B

HERE = Path(__file__).resolve().parent
#: sha256 of the class text. Through v0.4.20 this was the text as it stood in formal_execution.py at harness-v0.4.18
#: (65250820bb25..., moved without a change). v0.4.21 changed two things on purpose (Codex review F8): the first-met tick
#: counts triggered condition groups too, and the readout says so. v0.4.22 adds the per-condition readout (explained).
#: v0.4.43 writes the counters registered with trigger_query (Codex review 2026-11-17, R05).
#: v0.4.44 adds the reading without all_robot_back_to_origin (without_arms_home, task_sentence_readout).
#: v0.4.46 (Codex review 2026-11-17, item 07): that reading no longer evaluates a movement condition a second time and reads
#: lists in three values.
#: v0.4.50 (Codex review of v0.4.49, item 07): that reading follows the original short-circuit order, never evaluates a member
#: the original rules skip and never evaluates a condition that writes stored state.
#: The pin now guards against unintended edits.
MOVED_CLASS_SHA256 = 'b0429165ea756a0c78d7fcd8f72eaca6423cc861b8b3e940fccb558c06be2caa'


def world(groups=2, limit=5):
    state = {'checks': [[object()] * groups], 'reads': 0, 'faults': [], 'receipts': []}
    def step():
        if state['checks'][0]: state['checks'][0].pop()
        return 'stepped'
    def get_reward(final_check=False):
        state['reads'] += 1; return [0.0 if state['checks'][0] else 1.0]
    reward = types.SimpleNamespace(step=step, get_reward=get_reward, check_list=state['checks'], score_list=[[]],
                                   final_check_list=[[]], trigger_check_list=[[]], get_score=lambda r: [None])
    env = types.SimpleNamespace(reward_manager=reward, take_action_cnt=[0], step_lim=limit, success=[False])
    session = types.SimpleNamespace(environment=env, config={'task': 'unit'}, official_terminal='stale', original_native_step_limit=limit,
                                    _fault=lambda code: state['faults'].append(code),
                                    _persist_receipt=lambda receipt, **kw: state['receipts'].append(dict(receipt)) or receipt)
    return session, state


def test_class_text_is_the_one_that_was_moved():
    text = (HERE / 'backend_isaac_scoring.py').read_text()
    body = text[text.index('class OfflineEvaluation:'):].rstrip('\n') + '\n'
    assert hashlib.sha256(body.encode()).hexdigest() == MOVED_CLASS_SHA256


def test_scoring_is_started_through_the_host_face_and_stays_private(tmp_path):
    session, state = world(); session.output_root = tmp_path
    host = B.IsaacHostPrivate(session); guard = host.start_scoring()
    assert host.scoring is guard and session.official_terminal is None
    env = session.environment; reward = env.reward_manager
    with pytest.raises(RuntimeError): reward.get_reward()                 # online reads are refused and counted
    assert reward.step() == 'stepped' and guard.first_met_tick is None
    assert reward.step() == 'stepped' and guard.first_met_tick == 2       # both condition groups met on the second tick
    assert env.advance_official_terminal() is None and state['faults'] == []
    env.take_action_cnt[0] = 5; env.advance_official_terminal()
    assert state['faults'] == ['native_action_budget_exhausted']          # the only terminal rule: the tick budget
    session._persist_receipt({'a': 1}); assert state['receipts'] == [{'a': 1, 'official_evaluator_queried': False}]
    value = guard.finish()
    assert value['original_reward'] == [1.0] and value['online_reward_reads_blocked'] == 1 and value['online_private_reward_steps'] == 2
    assert value['met_within_original_tick_limit'] is True and state['reads'] == 1 and (tmp_path / 'private-offline-evaluation.json').is_file()
    with pytest.raises(RuntimeError): guard.finish()


def test_execution_and_tool_modules_do_not_touch_the_scoring_objects():
    names = ('formal_execution.py', 'formal_tools.py', 'formal_io.py', 'program_tools.py', 'composite_tools.py', 'line_motion.py', 'formal_worker.py')
    for name in names:
        source = (HERE / name).read_text()
        assert not re.search(r'reward_manager|advance_official_terminal|get_reward|OfflineEvaluation', source), name
    assert '_host_backend.start_scoring()' in (HERE / 'formal_worker.py').read_text()
    assert B.HOST_COVERAGE['scoring'].startswith('in_backend')
