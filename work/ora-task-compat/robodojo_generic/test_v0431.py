"""v0.4.31 offline tests: the thinking-time limit is applied by the host and not shown to the model (user 2026-11-15);
--tell-policy-time restores the text of v0.4.29-v0.4.30 word for word."""
from pathlib import Path
from types import SimpleNamespace

import round_rules

HERE = Path(__file__).resolve().parent
EPISODE = SimpleNamespace(ticks_used=120, ticks_allowed=1200)


def clock(counts='model', used=75.4):
    c = round_rules.PolicyClock(counts, lambda: 0., now=lambda: 0.); c.model_s = used
    return c


def test_run_status_default_has_no_thinking_time():
    status = round_rules.run_status(3, EPISODE, clock(), 1320, False)
    assert list(status) == ['round', 'rounds_allowed', 'rounds_left_after_this', 'native_control_ticks_used', 'native_control_ticks_allowed', 'note']
    assert status['round'] == 3 and status['rounds_left_after_this'] == 36 and status['native_control_ticks_allowed'] == 1200
    assert status['note'] == 'no new round starts after the round limit; one tick is 0.04 s of simulation'
    text = repr(status).lower()
    assert 'second' not in text and 'time' not in text and '1320' not in text and '75' not in text


def test_run_status_told_is_the_block_of_v0429():
    status = round_rules.run_status(3, EPISODE, clock(), 1320, True)
    assert list(status) == ['round', 'rounds_allowed', 'rounds_left_after_this', 'policy_seconds_used', 'policy_seconds_allowed',
                            'native_control_ticks_used', 'native_control_ticks_allowed', 'note']
    assert status['policy_seconds_used'] == 75 and status['policy_seconds_allowed'] == 1320
    assert status['note'] == ('no new round starts after the time or round limit; policy_seconds_used counts the time of your own replies, '
                              'not the time the host takes to run tool calls; one tick is 0.04 s of simulation')
    assert round_rules.run_status(0, EPISODE, clock('wall'), 3600, True)['note'] == 'no new round starts after the time or round limit; one tick is 0.04 s of simulation'


def test_manual_and_lead_lose_the_time_only_by_default():
    for name in ('POLICY_MANUAL.txt', 'MODEL_POLICY_MANUAL.txt'):
        manual = (HERE/name).read_text()
        assert manual.count('no new call after 40 rounds or 3600s.') == 1                      # the file itself is not changed
        shown = round_rules.manual_text(manual, False)
        assert '3600' not in shown and 'Model calls have no hard timeout; no new call after 40 rounds.' in shown
        assert len(manual) - len(shown) == len(' or 3600s')
        assert round_rules.manual_text(manual, True) == manual
    cli = (HERE/'formal_cli.py').read_text()
    assert cli.count("'\\nEach prompt carries run_status (round, time and simulation ticks used and allowed) and earlier_rounds") == 1
    assert cli.count("Each prompt carries run_status (round, time and simulation ticks '\n") == 1 and cli.count("'used and allowed) and previous_tool_results") == 1
    for lead in ('Each prompt carries run_status (round, time and simulation ticks used and allowed) and earlier_rounds, a digest',
                 'Each prompt carries run_status (round, time and simulation ticks used and allowed) and previous_tool_results, the full'):
        assert round_rules.manual_text(lead, False) == lead.replace('round, time and simulation', 'round and simulation')
        assert round_rules.manual_text(lead, True) == lead


def test_switch_is_wired_and_the_limit_still_applies():
    launcher = (HERE/'launch_formal.py').read_text(); worker = (HERE/'formal_worker.py').read_text(); cli = (HERE/'formal_cli.py').read_text()
    assert "p.add_argument('--tell-policy-time',action='store_true'" in launcher
    assert "config['tell_policy_time']=bool(args.tell_policy_time)" in launcher and "'tell_policy_time':bool(args.tell_policy_time)," in launcher
    assert "round_rules.run_status(turn,episode,clock,BUDGET_S,bool(session.config.get('tell_policy_time')))" in worker
    assert "'policy_seconds_used'" not in worker                                               # only round_rules writes it
    assert "if elapsed()>=BUDGET_S:reason='new_call_time_budget';break" in worker              # the host still ends the run on time
    assert "policy_time_told=bool(session.config.get('tell_policy_time'))" in worker           # recorded in the run's report
    assert "system=round_rules.manual_text(system,bool(tools.session.config.get('tell_policy_time')))" in cli
    assert cli.index('round_rules.manual_text(system') > cli.index("lead=('\\nEach prompt carries run_status")
