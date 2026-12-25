"""Unit tests for Zoetic v2 core protocol, Pairwise lock, atomic writer, and RunDB."""
from pathlib import Path
import pytest

from zoetic.protocol import PairwiseLockViolation, RunConfig, verify_pairwise_suite
from zoetic.storage import RunDB, verify_test_storage, write_atomic, STORAGE_UUID, DATA_MOUNT


def test_run_config_spatial_open_auto_enables_guidance():
    cfg = RunConfig(task="deposit_coin", info_mode="spatial_open", spatial_guidance="off").validated()
    assert cfg.spatial_guidance == "first"
    cfg_ptr = RunConfig(task="deposit_coin", info_mode="spatial_open", spatial_guidance="pointer").validated()
    assert cfg_ptr.spatial_guidance == "pointer"


def test_run_config_run_all_rounds_clears_time_limits():
    cfg = RunConfig(task="press_by_number", run_all_rounds=True, policy_time_limit_s=1800, task_time_limit_ticks=500).validated()
    assert cfg.policy_time_limit_s is None
    assert cfg.task_time_limit_ticks is None


def test_pairwise_lock_catches_physics_confound():
    c1 = RunConfig(task="hang_mugs", eval_seed=0, layout_id=13, info_mode="sensor_only", physics_device="cpu")
    c2 = RunConfig(task="hang_mugs", eval_seed=0, layout_id=13, info_mode="spatial_open", physics_device="cuda:0")
    with pytest.raises(PairwiseLockViolation, match="physics_device"):
        verify_pairwise_suite([c1, c2], vary_axis="info_mode")

    c2_fixed = RunConfig(task="hang_mugs", eval_seed=0, layout_id=13, info_mode="spatial_open", physics_device="cpu")
    res = verify_pairwise_suite([c1, c2_fixed], vary_axis="info_mode")
    assert res["verified"] is True
    assert res["cells"] == 1


def test_write_atomic_and_rundb_on_test_container():
    info = verify_test_storage()
    assert STORAGE_UUID and info["storage_uuid"] == STORAGE_UUID
    test_dir = DATA_MOUNT / "work/zoetic-v2/_unit_test_tmp"
    test_dir.mkdir(parents=True, exist_ok=True)
    f = test_dir / "shrink.json"
    write_atomic(f, '{"long_key": "' + ("x" * 200) + '"}')
    write_atomic(f, '{"short": 1}')
    assert f.read_text() == '{"short": 1}'

    db_path = test_dir / "test_run.db"
    if db_path.exists():
        db_path.unlink()
    db = RunDB(db_path)
    db.set_meta("config", {"task": "deposit_coin"})
    h1 = db.record_model_request(
        round_idx=0, provider="codex", model="gpt-6.2-astra", http_status=200, duration_s=4.2,
        usage={"input_tokens": 1000, "cached_tokens": 800, "output_tokens": 50, "reasoning_tokens": 10},
        req_bytes=b'{"a":1}', resp_bytes=b'{"b":2}',
    )
    h2 = db.record_model_request(
        round_idx=1, provider="codex", model="gpt-6.2-astra", http_status=200, duration_s=3.1,
        usage={"input_tokens": None, "cached_tokens": None, "output_tokens": None, "reasoning_tokens": None},
        req_bytes=b'{"a":2}', resp_bytes=b'{"b":3}',
    )
    assert h1 != h2
    summary = db.token_summary()
    assert summary["single_requests"] == 2
    assert summary["has_unknown_tokens"] is True
    assert summary["input_tokens"] == 1000
    db.close()

    import shutil
    shutil.rmtree(test_dir, ignore_errors=True)
