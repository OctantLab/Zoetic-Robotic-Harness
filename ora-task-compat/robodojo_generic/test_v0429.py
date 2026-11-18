"""v0.4.29 (user 2026-11-15): policy time counts the model's own time; reply-check and tool fixes from the 11-13 acceptance batch.
No simulator. Run: python -m pytest -q test_v0429.py"""
from pathlib import Path

import composite_tools as ct
import program_tools
import prompt_mode
import round_rules
from test_composite import make, names

HERE = Path(__file__).resolve().parent


class Time:
    def __init__(self): self.t = 100.; self.credit = 0.
    def now(self): return self.t
    def credited(self): return self.credit


# -- policy time ------------------------------------------------------------------------------------------------------
def test_model_time_counts_reply_waits_only():
    k = Time(); clock = round_rules.PolicyClock('model', k.credited, k.now)
    clock.asked(); k.t += 40; assert clock.answered() == (40, 40)
    k.t += 300                                           # the host runs the tool calls of the round
    assert clock.elapsed() == 40
    clock.asked(); k.t += 25; clock.answered()
    assert clock.elapsed() == 65 and clock.model_s == 65


def test_waits_logged_during_a_reply_are_taken_off_and_waits_logged_during_tools_are_not():
    k = Time(); clock = round_rules.PolicyClock('model', k.credited, k.now)
    clock.asked(); k.t += 100; k.credit += 30            # provider at capacity for 30 s of the 100 s wait
    assert clock.answered() == (100, 70)
    k.t += 50; k.credit += 20                            # a model-load queue while a tool ran: already outside the count
    clock.asked(); k.t += 10; clock.answered()
    assert clock.elapsed() == 80
    clock.asked(); k.t += 5; k.credit += 9; assert clock.answered() == (5, 0.)       # never negative


def test_wall_rule_of_v0424_to_v0428_is_still_available():
    k = Time(); clock = round_rules.PolicyClock('wall', k.credited, k.now)
    clock.asked(); k.t += 40; clock.answered(); k.t += 300; k.credit += 15
    assert clock.elapsed() == 325 and clock.model_s == 40
    try: round_rules.PolicyClock('tools', k.credited, k.now); raise AssertionError('accepted an unknown rule')
    except ValueError: pass


def test_the_sentence_the_model_reads_about_time():
    k = Time()
    assert round_rules.PolicyClock('wall', k.credited, k.now).note() == \
        'no new round starts after the time or round limit; one tick is 0.04 s of simulation'          # as in v0.4.28
    assert round_rules.PolicyClock('model', k.credited, k.now).note() == \
        ('no new round starts after the time or round limit; policy_seconds_used counts the time of your own replies, '
         'not the time the host takes to run tool calls; one tick is 0.04 s of simulation')


def test_worker_and_launcher_use_the_clock():
    worker = (HERE/'formal_worker.py').read_text(); launcher = (HERE/'launch_formal.py').read_text()
    assert "clock=round_rules.PolicyClock(session.config.get('policy_time_counts','model'),budget.credited,reply_credited=budget.credited_reply,scope=budget.scope);elapsed=clock.elapsed" in worker
    assert 'clock.asked()' in worker and 'waited,own=clock.answered()' in worker and 'round_rules.run_status(turn,episode,clock,BUDGET_S,' in worker
    assert 'time.monotonic()-started-budget.credited()' not in worker
    assert "p.add_argument('--policy-time-counts',choices=('model','wall'),default='model'" in launcher
    assert "config['policy_time_counts']=args.policy_time_counts" in launcher
    assert "why=round_rules.skip_reason(name,composite.interrupt_round if composite is not None else None,last_round or elapsed()>=BUDGET_S or session.is_terminal)" in worker
    assert "last_round=late or turn==39" in worker and "name!='finish_episode'" not in worker


# -- calls written after one that did not finish as asked ---------------------------------------------------------------
def test_observe_is_run_and_finish_is_held_back_after_an_unfinished_call():
    why = 'carry_to stopped before its target'
    prompt_mode.CLEAN = False
    try:
        assert round_rules.skip_reason('observe', why, False) is None
        assert round_rules.skip_reason('move_to', why, False) == 'not executed: carry_to stopped before its target; re-plan from the measured state'
        assert round_rules.skip_reason('finish_episode', why, False) == \
            ('not executed: carry_to stopped before its target; this finish_episode was written before that result was known '
             'and was not accepted; re-plan from the measured state')
        assert round_rules.skip_reason('finish_episode', why, True) is None           # no further round: the declaration stands
        assert round_rules.skip_reason('move_to', why, True) is not None
        for name in ('observe', 'move_to', 'finish_episode'): assert round_rules.skip_reason(name, None, False) is None
        prompt_mode.CLEAN = True                                                      # advice off: the facts stay
        assert round_rules.skip_reason('finish_episode', why, False) == \
            'not executed: carry_to stopped before its target; this finish_episode was written before that result was known and was not accepted'
    finally: prompt_mode.CLEAN = False


def test_skip_reason_still_reads_as_tool_then_cause_for_the_experience_tools():
    import re
    reason = round_rules.skip_reason('place_and_release', 'carry_to finished its move 2.1 mm from the target, outside the accepted 2.0 mm', False)
    found = re.match(r'not executed: (\w+) (.*?)(?:;|$)', reason)
    assert found.group(1) == 'carry_to' and found.group(2).startswith('finished its move 2.1 mm')


# -- carry_to ---------------------------------------------------------------------------------------------------------
def test_carry_to_says_whether_it_stopped_or_finished_outside_the_accepted_error():
    w, t, c = make(); w.contact_z = .9021                 # the move finishes normally but ends 2.1 mm above the asked height
    r = c.carry_to({'arm': 'left', 'position_m': [.05, 0., .9], 'accept_error_m': .002})
    assert r['failed_step'] is None and r['reached'] is False and r['within_tolerance'] is False and 'stop_reason' not in r, r
    # v0.4.51 (user 2026-11-17): the sentence states the numbers only (was "... from the target, outside the accepted 2.0 mm")
    assert c.interrupt_round == 'carry_to finished its move 2.100 mm from position_m (accept_error_m 2.000 mm)'
    w, t, c = make(); w.pos['left'] = [.55, 0., 1.0]
    r = c.carry_to({'arm': 'left', 'position_m': [.7, 0., 1.0]})
    # v0.4.51: the measured distance follows after '; ' (the experience tools read up to the first ';')
    assert r['failed_step'] is not None and c.interrupt_round.startswith('carry_to stopped before its target; measured end point ')


# -- place_and_release ------------------------------------------------------------------------------------------------
def test_place_goes_on_when_the_fingers_closed_further_but_still_read_holding():
    # 11-13 acceptance batch, arrange_largest_number: 45 to 25 mm and 45 to 36 mm, grip_state_now=holding, and the tool
    # refused with "the object is probably no longer held"; the images showed the digit still held.
    w, t, c = make(); w.fingers['left'] = [.0225, .0225]; w.slip_below = .95; w.slip_to = [.0125, .0125]
    r = c.place_and_release({'arm': 'left', 'target_xy': [.1, .1], 'support_surface_z_m': .765})
    assert r['gripper_opened'] is True and r['stop_reason'] == 'reached_clearance' and 'advice' not in r, r
    assert r['grip_state_at_start'] == 'holding' and r['finger_gap_at_start_m'] == .045
    assert r['grip_state_before_open'] == 'holding' and r['finger_gap_before_open_m'] == .025


def test_place_stops_when_the_reading_went_to_empty_and_names_only_tools_the_run_has():
    def refused(registry):
        w, t, c = make(); w.fingers['left'] = [.015, .015]; w.slip_below = .95; w.slip_to = [0., 0.]
        if registry is not None: t.registry = registry
        r = c.place_and_release({'arm': 'left', 'target_xy': [.1, .1], 'support_surface_z_m': .765})
        assert r['gripper_opened'] is False and r['reason'] == 'held_object_lost:descent' and 'set_gripper' not in names(w), r
        return r['advice']
    lists = lambda *n: type('R', (), {'names': lambda self: list(n)})()
    prompt_mode.CLEAN = False
    try:
        fact = 'the fingers read holding when this tool started and read empty now. Nothing was opened.'
        assert refused(None) == fact + ' Locate the object (observe) before doing anything else.'
        assert refused(lists('observe', 'carry_to')) == fact + ' Locate the object (observe) before doing anything else.'
        assert refused(lists('observe', 'scene_read')) == fact + ' Locate the object (observe / scene_read) before doing anything else.'      # scene_truth until v0.4.43
        prompt_mode.CLEAN = True; ct.guide = prompt_mode.guide
        assert refused(lists('observe', 'scene_read')) == fact
    finally: prompt_mode.CLEAN = False


# -- status line of a program's calls ---------------------------------------------------------------------------------
def test_status_line_shows_how_the_retreat_ended_next_to_retreated_false():
    row = program_tools._brief('place_and_release', {'gripper_opened': True, 'retreated': False, 'stop_reason': 'reached_clearance',
                                                     'retreat_move_status': 'line_partial:self_collision_path', 'retreat_measured_m': .012})
    assert row == {'tool': 'place_and_release', 'gripper_opened': True, 'retreated': False, 'stop_reason': 'reached_clearance',
                   'retreat_move_status': 'line_partial:self_collision_path', 'retreat_measured_m': .012}
    row = program_tools._brief('place_and_release', {'gripper_opened': True, 'retreated': True, 'stop_reason': 'reached_clearance',
                                                     'retreat_move_status': 'finished', 'retreat_measured_m': .06})
    # v0.4.51: the measured retreat is in the line in every case; the move status only next to retreated=false, as before
    assert 'retreat_move_status' not in row and row['retreat_measured_m'] == .06
