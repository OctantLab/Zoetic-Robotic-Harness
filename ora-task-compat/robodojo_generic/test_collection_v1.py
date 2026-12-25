"""Registration, evidence hashes and honest missing data across normal/failed task endings."""

import json
from pathlib import Path

import pytest

import collection_v1 as c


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
        c.start(run, tmp_path, version=c.VERSIONS[0], mode="smoke", commit=cfg["source_commit"], clean=True,
                register_batch=True, batch_id=c.BATCH)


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
    c.start(run, tmp_path, version=c.VERSIONS[1], mode="formal", commit=cfg["source_commit"], clean=True,
            register_batch=True, batch_id=c.BATCH)
    r = c.Record(run, cfg)
    cfg["launch_config_ref"] = r.ref("config.json")
    r.gap("request_input", "无法确认送达", hold=True)
    r.write(tmp_path)
    state = c.read(c.registry_path(tmp_path))
    assert state["registered_run_ids"] == [run.name] and state["eligible_run_ids"] == []


def test_local_only_default_exports_without_admission_registry_and_allows_dirty(tmp_path):
    import collection_run as exporter

    run = tmp_path / "formal-local"
    run.mkdir()
    c.publish(run / "config.json", {
        "task": "stack_blocks", "layout_id": 1, "eval_seed": 0, "robot": "b601",
        "physics_device": "cpu", "depth_camera": True, "policy_model": "gpt-6.2-astra",
    })
    # No admission.json at all, and clean=False (dirty working tree).
    ticket = c.start(run, tmp_path, version=c.VERSIONS[0], mode="formal", commit="b" * 40, clean=False)
    assert ticket["register_batch"] is False
    assert ticket["batch_registration"] == "local_only"
    assert ticket["clean"] is False
    assert not c.registry_path(tmp_path).exists()

    c.publish(run / "trial-report.json", {"termination": "policy_declaration", "passed": True})
    verification = exporter.finish(run, tmp_path, 0)
    assert verification["verified"] is True
    assert (run / "record.json").is_file()
    assert (run / c.REPORT).is_file()
    assert (run / "collection-verification.json").is_file()
    assert not c.registry_path(tmp_path).exists()

    # Even if an admission.json exists, local_only runs must NOT mutate it.
    run2, cfg2 = fixture(tmp_path, c.VERSIONS[0], "formal")
    before = c.registry_path(tmp_path).read_bytes()
    t2 = c.start(run2, tmp_path, version=c.VERSIONS[0], mode="formal", commit=cfg2["source_commit"], clean=False)
    assert t2["batch_registration"] == "local_only"
    rec = c.Record(run2, cfg2)
    cfg2["launch_config_ref"] = rec.ref("config.json")
    rec.write(tmp_path)
    assert c.registry_path(tmp_path).read_bytes() == before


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


def test_egg_event_scope_seals_only_grasp_and_release(tmp_path):
    from egg_events_only import empty_events, summarize, write_audit
    version = c.VERSIONS[0]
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


def test_action_origins_match_exact_program_children_and_keep_ambiguity(tmp_path):
    from collection_run import action_origins

    program = tmp_path / "program-runs/ab1234567890/record.json"
    program.parent.mkdir(parents=True)
    c.publish(program, {"calls": [
        {"name": "move_pose", "result": {"action_result": {"action_id": "alpha"}}},
        {"name": "grasp_and_verify", "result": {"stages": [{"action_id": "beta"}]}},
    ]})
    history = {}
    for rnd, entries in [(1, [{"name": "run_program", "result": {
        "program_id": "ab1234567890", "result": {"action_id": "caller-supplied"}}}]),
        (2, [{"name": "move_pose", "result": {"action_result": {"action_id": "beta"}}},
             {"name": "action_query", "result": {"action_result": {"action_id": "alpha"}}},
             {"name": "observe", "result": {"packet": {"action_result": {"action_id": "alpha"}}}}])]:
        p = tmp_path / f"round-{rnd}.json"
        c.publish(p, {"tool_results": entries})
        history[rnd] = p
    origins = action_origins(tmp_path, history)
    assert origins["alpha"] == [(1, 0, 0, "program-runs/ab1234567890/record.json")]
    assert {row[:3] for row in origins["beta"]} == {(1, 0, 1), (2, 0, None)}
    assert "missing" not in origins and "caller-supplied" not in origins


def test_exported_motion_observation_follows_all_issued_feedback(tmp_path, monkeypatch):
    import collection_run as exporter

    run, cfg = fixture(tmp_path, c.VERSIONS[0], "smoke")
    c.start(run, tmp_path, version=c.VERSIONS[0], mode="smoke", commit=cfg["source_commit"], clean=True)
    c.publish(run / "config.json", dict(task="push_T", layout_id=36, eval_seed=0, robot="b601",
              physics_device="cpu", depth_camera=True, policy_model="test"))
    history = run / "public/history/round-0001.json"
    history.parent.mkdir(parents=True)
    c.publish(history, {"tool_results": [{"name": "grasp_and_verify", "result": {
        "stages": [{"action_id": "first"}, {"action_id": "second"}], "observation_id": "post"}}]})
    (run / "receipts").mkdir()
    for n, aid in enumerate(("first", "second")):
        c.publish(run / "receipts" / f"action-{n}.json", {"action_id": aid, "round_index": 0})
    audit = run / "fake-audit"; audit.mkdir(); (audit / "events.jsonl").write_text("")
    monkeypatch.setattr(exporter, "_sessions", lambda rec: {1: [(Path("fake-audit"), "pre", {1: []})]})
    def packets(rec):
        for name in ("pre", "post"):
            rec.observations[name] = rec.event("observation", "published", parents=[rec.start_event])
    monkeypatch.setattr(c.Record, "observations_from_packets", packets)
    def request(rec, rnd, st, number, events, parent):
        inp=rec.event("request_input","sent_to_model",parents=[parent],req="request",refs=c.CAMERAS)
        return rec.event("request_output","host_only",parents=[inp],req="request")
    monkeypatch.setattr(exporter, "_request", request)
    monkeypatch.setattr(c.Record, "write", lambda rec, *args, **kwargs: rec)
    rec=exporter.finish(run,tmp_path)
    parents=rec.events[rec.observations["post"]]["parent_ids"]
    assert {rec.events[p]["action_id"] for p in parents if rec.events[p]["kind"]=="action_feedback"}=={"first","second"}
    imgs=[{"id":camera,"path":f"public/observations/pre/{camera}/rgb.jpg"} for camera in c.CAMERAS]
    assert c.smoke_action_chain({"events":rec.ordered(),"evidence":imgs})


def test_channel_lineage_covers_multistage_and_recover_without_drops(tmp_path):
    from collection_run import action_origins

    program = tmp_path / "program-runs/cd1234567890/record.json"
    program.parent.mkdir(parents=True)
    c.publish(program, {"calls": [
        {"name": "carry_to", "issued_action_ids": ["carry-move", "carry-wait"],
         "result": {"stages": [{"action_id": "carry-move"}, {"action_id": "carry-wait"}]}},
        {"name": "recover_pose", "issued_action_ids": ["detour-1", "rec-win-1", "rec-win-2"],
         "result": {"action_result": {"action_id": "rec-win-2"}}},
    ]})
    c.publish(tmp_path / "private-tool-lineage.json", {
        "1": [{"index": 0, "name": "run_program", "issued_action_ids": [], "program_id": "cd1234567890"},
              {"index": 1, "name": "recover_pose", "issued_action_ids": ["top-detour", "top-win-1", "top-win-2"],
               "program_id": None}]
    })
    round_path = tmp_path / "round-1.json"
    c.publish(round_path, {"tool_results": [
        {"name": "run_program", "result": {"program_id": "cd1234567890"}},
        {"name": "recover_pose", "result": {"action_result": {"action_id": "top-win-2"}}},
    ]})
    origins = action_origins(tmp_path, {1: round_path})
    for aid in ("carry-move", "carry-wait", "detour-1", "rec-win-1", "rec-win-2", "top-detour", "top-win-1", "top-win-2"):
        assert len(origins[aid]) == 1, (aid, origins[aid])
    assert origins["top-detour"][0][3] == "private-tool-lineage.json"
    assert origins["top-win-2"][0][3] == "round-1.json"


def test_clean_mode_gates_profile_calibration_notes(tmp_path):
    import types
    import formal_cli
    import prompt_mode

    pub = tmp_path / "public"
    (pub / "task").mkdir(parents=True)
    (pub / "observations/obs-0/head").mkdir(parents=True)
    c.publish(pub / "task/mission.json", {"task": "Place the block."})
    (pub / "observations/obs-0/head/rgb.jpg").write_bytes(b"jpg")
    publisher = types.SimpleNamespace(
        public=pub,
        current={"observation_id": "obs-0", "cameras": {"head": {"files": {"rgb": {"path": "/observations/obs-0/head/rgb.jpg"}}}}},
    )
    note_text = "Measured characteristics of this simulated B601: test calibration note."

    class DummyProfile(dict):
        def manual(self, name, toolset):
            return prompt_mode.render("Manual header.[[guide]] Plan carefully.[[/guide]]")

    def make_tools(clean):
        cfg = {"clean_prompts": clean, "depth_camera": True, "task": "stack_blocks"}
        session = types.SimpleNamespace(config=cfg, backend=types.SimpleNamespace(budget=lambda: types.SimpleNamespace(ticks_used=0, ticks_allowed=100, ticks_left=100)))
        return types.SimpleNamespace(
            profile=DummyProfile(calibration_notes=[note_text]),
            toolset="composite",
            skill_mode="atomic",
            models_enabled=False,
            session=session,
            definitions=lambda: [],
        )

    old_clean = prompt_mode.CLEAN
    try:
        prompt_mode.configure({"clean_prompts": False})
        sys_default, _, _ = formal_cli.policy_input(tmp_path, publisher, make_tools(False), 0, [], False)
        assert note_text in sys_default

        prompt_mode.configure({"clean_prompts": True})
        sys_clean, _, _ = formal_cli.policy_input(tmp_path, publisher, make_tools(True), 0, [], False)
        assert note_text not in sys_clean
    finally:
        prompt_mode.CLEAN = old_clean


def test_action_channel_track_invocation_isolates_nested_scopes():
    import types
    from formal_execution import ActionChannel

    guarded = []
    backend = types.SimpleNamespace(guard_control=lambda stop: guarded.append(stop))
    session = types.SimpleNamespace(config={"toolset": "composite"}, backend=backend)
    ch = object.__new__(ActionChannel)
    ch._invocation_scopes = []
    with ch.track_invocation() as outer:
        ch._invocation_scopes[-1].append("outer-1")
        with ch.track_invocation() as inner1:
            ch._invocation_scopes[-1].append("sub1-a")
            ch._invocation_scopes[-1].append("sub1-b")
        with ch.track_invocation() as inner2:
            ch._invocation_scopes[-1].append("sub2-a")
        ch._invocation_scopes[-1].append("outer-2")
    assert outer == ["outer-1", "outer-2"]
    assert inner1 == ["sub1-a", "sub1-b"]
    assert inner2 == ["sub2-a"]
