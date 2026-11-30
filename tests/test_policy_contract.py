import io
import json
from dataclasses import replace
from pathlib import Path

import pytest

from zoetic import agent_host
from zoetic.admission import require_qualification
from zoetic.agent_host import LocalHTTPDriver, PolicyDriverError
from zoetic.prompts import REPORT_FIELDS, build_system_prompt
from zoetic.protocol import RunConfig
from zoetic.runner import _run_model_loop
from zoetic.storage import RunDB


class Sensors:
    def budget(self):
        return {"ticks_used": 0}

    def task_instruction(self):
        return "Read the sensors."


class Tools:
    def __init__(self):
        self.finished = False
        self.calls = []

    def ensure_fresh_observation(self):
        return {"obs_id": "fixture"}

    def definitions(self):
        return [{"name": n} for n in ("run_python", "finish_episode")]

    def invoke(self, name, args, *, round_idx):
        self.calls.append(name)
        if name == "run_python":
            return {"ok": False, "error": "program stopped", "action_receipts": [{
                "action_id": "A1", "stop_reason": "stalled", "ticks_executed": 2}]}
        self.finished = True
        return {"declared_finished": True}

    def finish_declared(self):
        return self.finished


def test_smoke_uses_published_program_name():
    prompt = build_system_prompt(RunConfig(task="test", mode="smoke"), "Check the interface.")
    assert "request `observe`, `run_python`" in prompt
    assert "`compute`" not in prompt


def test_missing_or_stale_qualification(tmp_path, monkeypatch):
    import zoetic.admission as admission
    cfg = RunConfig(task="test")
    with pytest.raises(ValueError, match="required"):
        require_qualification(cfg)
    monkeypatch.setattr(admission, "DATA_MOUNT", tmp_path)
    monkeypatch.setattr(admission, "fingerprint", lambda c: {"model": c.model})
    d = tmp_path / "qualification-test"
    d.mkdir()
    f = d / "qualification-proof.json"
    f.write_text(json.dumps({"run_id": d.name, "passed": True, "fingerprint": {"model": "other"}}))
    with pytest.raises(ValueError, match="fingerprint"):
        require_qualification(replace(cfg, qualification_proof=str(f)))


@pytest.mark.parametrize("mode", ["smoke", "formal"])
def test_real_local_driver_two_rounds_and_partial_program(tmp_path, monkeypatch, mode):
    cfg = RunConfig(task="probe", mode=mode, policy_kind="local_http", local_endpoint="http://localhost:9000", max_rounds=2)
    tools = Tools()
    db = RunDB(tmp_path / "run.db")
    requests = []
    class Transport:
        def open(self, request, timeout):
            body = json.loads(request.data)
            packet = json.loads(body["messages"][-1]["content"][0]["text"])
            requests.append(packet)
            call = lambda n: {"name": n, "arguments": "{}"}
            calls = [call("finish_episode")]
            if packet["round"] == 0:
                calls.insert(0, call("run_python"))
            reply = {"report": {k: k+" evidence" for k in REPORT_FIELDS}, "tool_calls": calls}
            resp = io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode())
            resp.code = 200
            return resp
    monkeypatch.setattr(agent_host, "build_opener", lambda *args: Transport())
    try:
        driver = LocalHTTPDriver(cfg, tmp_path, db)
        reason, rounds, _, final = _run_model_loop(cfg, tmp_path, db, Sensors(), tools, driver)
        assert (reason, rounds) == ("model_declared_finished", 2)
        feedback = requests[1]["previous_tool_results"]
        assert feedback[0]["ok"] is False and feedback[0]["action_status"] == "incomplete"
        assert feedback[0]["result"]["action_receipts"][0]["action_id"] == "A1"
        assert feedback[1]["accepted"] is False
        assert tools.calls == ["run_python", "finish_episode"]
        assert final["previous_step_check"] == "previous_step_check evidence"
        assert json.loads(db.conn.execute("SELECT record_json FROM experience_records LIMIT 1").fetchone()[0])["situation"] == "observation evidence"
        assert db.token_summary()["cached_tokens"] is None
    finally:
        db.close()


def test_failed_attempt_records_spent_time(tmp_path):
    cfg = RunConfig(task="probe", max_rounds=2)
    class Driver:
        def has_active_conversation(self):
            return False
        def run_round(self, **kwargs):
            raise PolicyDriverError("cli_rss_limit_exceeded", model_own_s=12.0, reply_wait_s=13.0)
    db = RunDB(tmp_path / "run.db")
    try:
        outcome = _run_model_loop(cfg, tmp_path, db, Sensors(), Tools(), Driver())
        assert outcome[:3] == ("policy_driver_failed", 1, 12.0)
        row = db.conn.execute("SELECT model_own_s,reply_wait_s,report_json FROM rounds").fetchone()
        assert row[:2] == (12.0, 13.0)
        assert json.loads(row[2])["driver_error"] == "cli_rss_limit_exceeded"
        assert db.token_summary()["single_requests"] == 0
    finally:
        db.close()
