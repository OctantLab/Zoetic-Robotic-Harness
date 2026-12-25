"""v0.4.49 offline tests: the interface self-test reads a move's status in the shape a task run really returns."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round_rules


def real(status, state='completed'):
    """Shape of a move_pose result in a task run (keys as in push_T/smoke-875a9575, round 0)."""
    return {'tool_result': {'status': 'submitted', 'action': 'move_pose', 'compiled_pose': {'targets': {}}},
            'action_result': {'action_id': 'action-1', 'state': state, 'terminal': True,
                              'result': {'action_id': 'action-1', 'action': 'move_pose', 'execution_status': status,
                                         'consumed': True, 'state_changed': True, 'motion_strategy': 'line'},
                              'executed_physics_steps': 70, 'wall_seconds': 4.7},
            'observation_id': 'obs-1'}


def test_status_is_read_from_the_action_result_of_a_task_run():
    assert round_rules.execution_status(real('reached')) == 'reached'
    assert round_rules.execution_status(real('not_reached', 'failed')) == 'not_reached'


def test_the_two_older_shapes_are_still_read():
    assert round_rules.execution_status({'result': {'execution_status': 'reached'}}) == 'reached'
    assert round_rules.execution_status({'execution_status': 'not_reached'}) == 'not_reached'
    assert round_rules.execution_status({'accepted': True}) is None and round_rules.execution_status(None) is None
    assert round_rules.execution_status({'tool_result': {'status': 'submitted'}, 'action_result': None}) is None


def rows(move):
    made = lambda name, value: {'name': name, 'returned': True, 'success': value.get('success') is not False,
                                'execution_status': round_rules.execution_status(value)}
    return [made('observe', {'observation_id': 'obs-0'}), made('compute', {'value': 1}), made('move_pose', move),
            made('finish_episode', {'declared': True})]


def test_a_real_reached_move_passes_the_self_test_and_a_real_missed_one_does_not():
    ok = round_rules.smoke_checks(rows(real('reached')), True, 'policy_declaration')
    assert all(ok.values()), ok
    missed = round_rules.smoke_checks(rows(real('not_reached', 'failed')), True, 'policy_declaration')
    assert missed['a_move_returned_with_success_and_its_own_result_says_reached'] is False
    assert [k for k, v in missed.items() if not v] == ['a_move_returned_with_success_and_its_own_result_says_reached']
