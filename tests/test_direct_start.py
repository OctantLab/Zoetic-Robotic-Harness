from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from zoetic import sim_robodojo
from zoetic.protocol import RunConfig


@pytest.mark.parametrize("mode", ["smoke", "formal"])
@pytest.mark.parametrize("events_only", [False, True])
def test_direct_start_observes_clock_without_advancing_or_scoring(mode, events_only, monkeypatch):
    env = SimpleNamespace(sim=SimpleNamespace(sim=SimpleNamespace(current_time_step_index=344)))
    db = Mock()
    checker = Mock(side_effect=AssertionError("direct startup invoked a scene check"))
    monkeypatch.setattr(sim_robodojo, "run_settle_precheck", checker)
    cfg = RunConfig(task="fill_egg_holder", mode=mode, egg_events_only=events_only).validated()
    diag = sim_robodojo._startup_settle(cfg, env, db)
    assert diag == {"policy": "direct", "status": "skipped", "passed": None, "steps": 0,
                    "source_physics_step": 344, "native_layout_stability": "skipped"}
    db.set_meta.assert_called_once_with("settle_diagnostic", diag)
    checker.assert_not_called()


@pytest.mark.parametrize("mode", ["settle_check", "acceptance"])
def test_explicit_diagnostic_uses_actual_result(mode, monkeypatch):
    env, db = object(), object()
    checker = Mock(return_value={"passed": False})
    monkeypatch.setattr(sim_robodojo, "run_settle_precheck", checker)
    cfg = RunConfig(task="play_Xylophone", mode=mode, layout_id=11).validated()
    assert sim_robodojo._startup_settle(cfg, env, db) == {"passed": False}
    checker.assert_called_once_with(env, steps=500, task=cfg.task, eval_seed=0, layout_id=11, db=db)
