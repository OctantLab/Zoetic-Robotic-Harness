"""Registration, evidence hashes and honest missing data across normal/failed task endings."""

import json

import pytest

from zoetic import collection_v1 as c


def fixture(tmp_path, version, mode):
    path = c.registry_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        c.publish(
            path,
            {
                "batch_id": c.BATCH,
                "schema_sha256": c.digest(c.SCHEMA),
                "historical_runs_eligible": False,
                "acceptance_verified": dict.fromkeys(c.VERSIONS, False),
                "collection_status": "awaiting_format_acceptance",
                "registered_run_ids": [],
                "eligible_run_ids": [],
            },
        )
    run = tmp_path / (mode + "-fixture")
    run.mkdir()
    c.publish(run / "config.json", {"test": True})
    config = dict(
        zrh_version=version,
        source_commit="b" * 40,
        task="fill_egg_holder",
        layout=26,
        seed=0,
        robot="b601",
        model=None,
        information_mode="仅传感器模式",
        depth_enabled=True,
        physics_device="cpu",
    )
    return run, config


@pytest.mark.parametrize("version", c.VERSIONS)
@pytest.mark.parametrize(
    "termination", ["runtime_error", "cancelled", "controller_finished", "model_finished"]
)
def test_export_unknowns_and_isolation(tmp_path, version, termination):
    run, config = fixture(tmp_path, version, "acceptance")
    c.start(run, tmp_path, version=version, mode="acceptance", commit="b" * 40, clean=True)
    r = c.Record(run, config)
    config["launch_config_ref"] = r.ref("config.json")
    r.result["termination"] = termination
    r.write(tmp_path)
    record = c.read(run / "record.json")
    assert record["result"]["token_counts"]["input"] is None
    assert record["result"]["physical_goal_met"] is None
    assert len([ln for ln in (run / c.REPORT).read_text().splitlines() if ln.startswith("## ")]) == 6
    assert c.read(c.registry_path(tmp_path))["eligible_run_ids"] == []
    with pytest.raises(ValueError):
        c.accept_format(run, tmp_path)
    with pytest.raises(ValueError):
        c.safe_file(run, "private-cli-home/payload")
    c.publish(run / "config.json", {"tampered": True})
    with pytest.raises(ValueError, match="hash"):
        c.validate(run, record)


def test_closed_registry_and_old_run_cannot_be_registered(tmp_path):
    run, cfg = fixture(tmp_path, c.VERSIONS[0], "formal")
    with pytest.raises(RuntimeError, match="verified format"):
        c.start(
            run, tmp_path, version=c.VERSIONS[0], mode="formal", commit=cfg["source_commit"], clean=True,
            register_batch=True, batch_id=c.BATCH,
        )
    assert not (run / "collection-start.json").exists()
    c.publish(run / "trial-report.json", {})
    with pytest.raises(ValueError, match="fresh run"):
        c.start(run, tmp_path, version=c.VERSIONS[0], mode="smoke", commit=cfg["source_commit"], clean=True)


def test_interface_success_and_physical_task_failure_have_different_goals(tmp_path):
    run, cfg = fixture(tmp_path, c.VERSIONS[0], "smoke")
    c.start(run, tmp_path, version=c.VERSIONS[0], mode="smoke", commit=cfg["source_commit"], clean=True)
    r = c.Record(run, cfg)
    cfg["launch_config_ref"] = r.ref("config.json")
    c.publish(run / "physical-observation.json", {"stack_complete": False})
    physical_observation = r.ref("physical-observation.json")
    r.result.update(self_report_met=True, physical_goal_met=False, physical_evidence_ids=[physical_observation])
    r.write(tmp_path)
    report = (run / c.REPORT).read_text()
    assert "模型自评接口检查通过（AI 自评参考，非人类评分） 是。宿主程序核实的完整任务物理结果（AI／程序参考判定，非人类评分） 否。" in report
    assert "非真实人类根据录像判定的分数" in report
    assert "模型自评与宿主物理核验不一致" not in report
    assert c.read(run / "collection-summary.json")["self_assessment_scope"] == "interface_check"
    formal_report = c.render(c.read(run / "record.json"), {"self_assessment_scope": "task_goal"})
    assert "模型自评与宿主物理核验不一致" in formal_report


def test_failed_task_admitted_only_if_input_is_verifiable(tmp_path):
    run, cfg = fixture(tmp_path, c.VERSIONS[1], "formal")
    with c.locked_registry(tmp_path) as registry:
        registry.update(
            acceptance_verified=dict.fromkeys(c.VERSIONS, True),
            collection_status="open",
            format_receipts={c.VERSIONS[1]: {"commit": cfg["source_commit"]}},
        )
    c.start(run, tmp_path, version=c.VERSIONS[1], mode="formal", commit=cfg["source_commit"], clean=True, register_batch=True, batch_id=c.BATCH)
    r = c.Record(run, cfg)
    cfg["launch_config_ref"] = r.ref("config.json")
    r.gap("request_input", "无法确认送达", hold=True)
    r.write(tmp_path)
    state = c.read(c.registry_path(tmp_path))
    assert state["registered_run_ids"] == [run.name] and state["eligible_run_ids"] == []


def test_local_only_default_allows_dirty_without_registry_and_uses_wall_fallback(tmp_path):
    run = tmp_path / "formal-local-dirty"
    run.mkdir()
    c.publish(run / "config.json", {"test": True})
    cfg = dict(
        zrh_version=c.VERSIONS[1],
        source_commit="b" * 40,
        task="fill_egg_holder",
        layout=26,
        seed=0,
        robot="b601",
        model=None,
        information_mode="仅传感器模式",
        depth_enabled=False,
        physics_device="cpu",
    )
    # No admission.json exists under tmp_path, clean=False -> must succeed locally!
    ticket = c.start(run, tmp_path, version=c.VERSIONS[1], mode="formal", commit="b" * 40, clean=False)
    assert ticket["batch_registration"] == "local_only" and ticket["register_batch"] is False
    assert not c.registry_path(tmp_path).exists()

    obs_dir = run / "public/observations/obs-0001"
    for cam in c.CAMERAS:
        (obs_dir / cam).mkdir(parents=True, exist_ok=True)
        (obs_dir / cam / "rgb.jpg").write_bytes(b"jpg")
        (obs_dir / cam / "calibration.json").write_text("{}")
    c.publish(obs_dir / "packet.json", {
        "obs_id": "obs-0001",
        "clock": {"sim_seconds": 0.0, "physics_step": 0},
        "cameras": {
            cam: {
                "rgb_path": f"/public/observations/obs-0001/{cam}/rgb.jpg",
                "calibration_path": f"/public/observations/obs-0001/{cam}/calibration.json",
            }
            for cam in c.CAMERAS
        },
    })
    r = c.Record(run, cfg)
    cfg["launch_config_ref"] = r.ref("config.json")
    r.observations_from_packets(wall_times={"obs-0001": ticket["started_unix_s"] + 1.25})
    assert r.events[r.observations["obs-0001"]]["wall_s"] == pytest.approx(1.25, abs=1e-4)
    r.write(tmp_path)
    assert not c.registry_path(tmp_path).exists()


def test_smoke_requires_one_camera_set_and_a_connected_action(tmp_path):
    run, cfg = fixture(tmp_path, c.VERSIONS[0], "smoke")
    c.start(run, tmp_path, version=c.VERSIONS[0], mode="smoke", commit=cfg["source_commit"], clean=True)
    r = c.Record(run, cfg)
    imgs = [{"id": camera, "path": f"public/observations/obs-0/{camera}/rgb.jpg"} for camera in c.CAMERAS]
    req = r.event("request_input", "sent_to_model", refs=c.CAMERAS, req="request-1")
    resp = r.event("request_output", "host_only", req="request-1", parents=[req])
    cmd = r.event("action_command", "host_only", action="a1", parents=[resp])
    feedback = r.event("action_feedback", "host_only", action="a1", parents=[cmd])
    obs = r.event("observation", "published", parents=[feedback])
    record = {"evidence": imgs, "events": r.ordered()}
    assert c.smoke_action_chain(record)
    imgs[-1]["path"] = imgs[-1]["path"].replace("obs-0", "obs-1")
    assert not c.smoke_action_chain(record)
    imgs[-1]["path"] = imgs[-1]["path"].replace("obs-1", "obs-0")
    r.events[feedback]["action_id"] = "a2"
    assert not c.smoke_action_chain(record)
    r.events[feedback]["action_id"] = "a1"
    r.events[obs]["parent_ids"] = [r.start_event]
    assert not c.smoke_action_chain(record)


def test_inspection_preserves_raw_database_hash(tmp_path):
    from zoetic.__main__ import _inspect_db
    from zoetic.storage import RunDB

    path = tmp_path / "run.db"
    db = RunDB(path)
    db.set_meta("run_id", "new-run")
    db.close()
    before = c.digest(path)
    assert _inspect_db(path, "tokens")["tokens"]["single_requests"] == 0
    assert before == c.digest(path)
    assert not path.with_name("run.db-wal").exists()
def test_egg_event_scope_seals_only_grasp_and_release(tmp_path):
    from zoetic.egg_events_only import empty_events, summarize, write_audit
    version = c.VERSIONS[1]
    run, config = fixture(tmp_path, version, "smoke")
    c.start(run, tmp_path, version=version, mode="smoke", commit="b"*40, clean=True)
    rec = c.Record(run, config)
    config["launch_config_ref"] = rec.ref("config.json")
    rec.result["termination"] = "model_finished"
    events = empty_events()
    events["target0"]["grasp"].update(verified=True, source_steps=[22])
    write_audit(run, events)
    summarize(rec, run)
    rec.write(tmp_path)
    stats = c.read(run / "collection-summary.json")
    assert stats["egg_events_only"] and stats["egg_events"] == events
    text = (run / c.REPORT).read_text()
    assert "抓取有实证 1/4 颗" in text and "释放有实证 0/4 颗" in text
    assert "target0 抓取源步 22，释放未知" in text
    assert "原版奖励" not in text and "物理完成情况" not in text
