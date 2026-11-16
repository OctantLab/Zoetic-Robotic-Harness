"""v0.4.37 offline tests: run-all-rounds, fluid layouts on CPU physics, the settle gate left out for fill_egg_holder."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_wiring():
    launch = (HERE / 'launch_formal.py').read_text(); worker = (HERE / 'formal_worker.py').read_text(); adapter = (HERE / 'adapter.py').read_text()
    assert "NO_SETTLE_GATE_TASKS=('fill_egg_holder',)" in launch and "config['accept_unsettled_layout']=True" in launch
    assert "config['run_all_rounds']=True;config['task_time_limit']={'rule':'none','chosen_by':'--run-all-rounds'};config['policy_time_limit_s']=None" in launch
    assert "needs_gpu=bool(sections.get('Garment'))" in launch and "layout has fluid: RoboDojo creates fluid objects only under CPU physics" in launch
    assert "not rejected and not ALL_ROUNDS:reason='model_stopped'" in worker and "or 10**9" in worker
    assert "env.success[0]=True;env.end_flag[0]=False" in adapter and "'accepted_although_not_settled':accepted" in adapter


def test_no_limit_rule_exists():
    import limits
    assert limits.NO_LIMIT_TICKS >= 2_000_000


def test_closing_fields_are_not_shadowed_by_a_loop_variable():
    """v0.4.39: v0.4.35 kept the closing functions in a dict named like the loop's own boolean (`late`), so every model run
    that got through one round ended on a TypeError when its report was written (fill_egg_holder/formal-2e41dce0)."""
    import ast
    tree = ast.parse((HERE / 'formal_worker.py').read_text())
    assigned = [n.targets[0].id for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)]
    assert assigned.count('closing') == 1 and 'late' in assigned
