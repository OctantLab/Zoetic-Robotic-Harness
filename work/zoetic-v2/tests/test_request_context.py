"""Offline M02 gateway, M04 observation and M13 evidence tests."""
import base64
import json
import zlib

import pytest

from zoetic.agent_host import AuditedGateway, ImageLRUCache
from zoetic.request_context import CameraHistory, encode, image_count, limited, hold_path
from zoetic.storage import RunDB


def observation(history, name, prefix):
    paths, parts = [], [{"type": "input_text", "text": json.dumps({"obs_id": name})}]
    for camera in ("head", "left_wrist", "right_wrist"):
        p = history.public / "observations" / name / camera / "rgb.jpg"
        p.parent.mkdir(parents=True)
        raw = (prefix + camera).encode()
        p.write_bytes(raw)
        paths.append(p)
        parts.append({"type": "input_image", "image_url": "data:image/jpeg;base64," +
                      base64.b64encode(raw).decode()})
    history.register(paths)
    return dict(role="user", content=parts)


def request(*items):
    return encode({"model": "MiniMax-M4", "reasoning": {"effort": "high"}, "input": items})


def test_same_packet_only_once_and_history_recoverable(tmp_path):
    h = CameraHistory(tmp_path / "public")
    a = observation(h, "obs-0001", "a")
    old = dict(type="function_call_output", call_id="u", output="x"*17000)
    recent = dict(old, call_id="v")
    raw = request(a, old, a, recent)
    out = json.loads(h.rewrite(raw, len(raw)))
    assert image_count(out) == 3 and out["input"][0] == a and out["input"][-1] == recent
    ref = json.loads(out["input"][1]["output"])
    assert json.loads((tmp_path / ref["path"][1:]).read_bytes()) == old["output"]
    assert h.rewrite(request(a), 99999) == request(a)
    b = observation(h, "obs-0002", "b")
    out = json.loads(h.rewrite(request(a,a,b), 99999))
    assert image_count(out) == 3 and out["input"][-1] == b
    assert "/public/observations/obs-0001/" in str(out["input"][0])
    assert h.rewrite(request(a,a), 99999) == request(a,a)
    assert CameraHistory(h.public).rewrite(raw, 99999) == raw


def test_summary_and_partial_inputs(tmp_path):
    h = CameraHistory(tmp_path)
    a = observation(h, "obs-0001", "a")
    summary = dict(role="user", content=[dict(type="input_text", text=
                   "The conversation history before this point was compacted into the following summary:")])
    raw = request(summary)
    assert h.rewrite(raw, 9999, compact=True) == raw
    assert h.rewrite(raw, 10) == raw
    restored = h.rewrite(raw, 9999)
    assert image_count(json.loads(restored)) == 3
    assert h.rewrite(restored, 9999) == restored
    partial = request(a, dict(role="user", content=a["content"][:2]))
    assert h.rewrite(partial, 9999) == partial


def gateway(db, send):
    return AuditedGateway(db=db, round_idx=0, provider="minimax", model="MiniMax-M4",
                          gateway_token="test", auth_loader=lambda: ("fake", None),
                          transport=send, image_cache=ImageLRUCache(), prior_encrypted_hashes=frozenset())


def exchange(gw, raw):
    statuses = []
    gw.exchange("POST", "/responses", "Bearer test", raw, lambda status,*_: statuses.append(status),
                lambda chunk: None)
    return statuses


def test_gateway_audits_actual_body_and_repetition(tmp_path):
    db = RunDB(tmp_path / "run.db")
    sent = []
    def send(method, route, body, auth, **kwargs):
        sent.append(body)
        return 200, "text/event-stream", [b'data: {"type":"response.completed","response":{"model":"MiniMax-M4","status":"completed","usage":{"input_tokens":55,"input_tokens_details":{"cached_tokens":30}}}}\n\n'], {}
    gw = gateway(db, send)
    gw.history = CameraHistory(tmp_path / "public")
    a = observation(gw.history, "obs-0001", "a")
    raw = request(a,a)
    for _ in range(2):
        assert exchange(gw, raw) == [200]
    assert image_count(json.loads(sent[0])) == 3
    first,second = db.request_context()
    assert first["images_before"] == 6 and first["images"] == 3
    assert first["repeat_ratio"] == 0 and second["repeat_ratio"] == 1
    assert first["uncached_tokens"] == 25
    original,actual = db.conn.execute("SELECT original_blob,req_blob FROM request_context JOIN model_requests USING(seq)").fetchone()
    assert zlib.decompress(original) == raw and zlib.decompress(actual) == sent[0]
    db.close()


@pytest.mark.parametrize("status", [500, 429, 200])
def test_quota_no_second_upstream_request(tmp_path, status):
    db = RunDB(tmp_path / "run.db")
    sent = []
    def send(*args, **kwargs):
        sent.append(True)
        error = {"error":{"message":"Token Plan usage limit reached: Upgrade (2056)", "code":"server_error"}}
        if status == 200:
            return status, "text/event-stream", [b"data: "+encode({"type":"response.failed","response":error})+b"\n\n"], {}
        return status, "application/json", [encode(error)], {}
    gw = gateway(db, send)
    exchange(gw, request())
    assert gw.quota_exhausted and hold_path(tmp_path).exists()
    assert exchange(gateway(db,send), request()) == [400]
    assert len(sent) == 1
    assert [x["attempted"] for x in db.request_context()] == [True, False]
    assert db.request_context()[0]["uncached_tokens"] is None
    assert db.conn.execute("select http_status from model_requests order by seq").fetchone()[0] == status
    assert not limited({"type":"response.completed","response":{"output":"2056"}})
    assert not limited({"error":{"message":"something else (2056)"}})
    assert limited({"error":{"code":2056}})
    db.close()


def test_missing_or_unrecognized_original_is_not_stripped(tmp_path):
    h = CameraHistory(tmp_path / "public")
    a = observation(h, "obs-0001", "a")
    (h.public / "observations/obs-0001/head/rgb.jpg").unlink()
    b = observation(h, "obs-0002", "b")
    raw = request(a, b)
    assert h.rewrite(raw, 9999) == raw


def test_quota_checked_before_simulation(tmp_path, monkeypatch):
    from zoetic import runner
    from zoetic.protocol import RunConfig
    from types import SimpleNamespace

    cfg = SimpleNamespace(mode="smoke", model="MiniMax-M4")
    monkeypatch.setattr(RunConfig, "validated", lambda self: cfg)
    monkeypatch.setattr(runner, "DATA_MOUNT", tmp_path)
    monkeypatch.setattr(runner, "verify_test_storage", lambda: {})
    marker = hold_path(tmp_path)
    marker.parent.mkdir(parents=True)
    marker.touch()
    with pytest.raises(RuntimeError, match="minimax_quota_2056"):
        runner.execute_run(RunConfig(task="deposit_coin"))
