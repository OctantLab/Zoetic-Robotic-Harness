import json
import ssl
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from zoetic import network_timing as net


def test_overlapping_credits_do_not_remove_prior_success(tmp_path):
    t = net.Timing(tmp_path, 1, lambda: 20)
    t.record("quota", 4, exclude=True)
    t.record("local_slot", 12, exclude=True)
    t.record("body_stream", 0)
    assert t.total() == 16
    assert 20 - t.total() == 4


def test_only_failed_connection_and_its_backoff_free(monkeypatch, tmp_path):
    now = [0.0]

    def advance(s):
        now[0] += s

    clock = net.Timing(tmp_path, 0, lambda: now[0])
    monkeypatch.setattr(net.time, "monotonic", clock.now)
    monkeypatch.setattr(net.time, "sleep", advance)
    calls = []

    def connect(*args):
        calls.append(1)
        if len(calls) == 1:
            advance(12)
            raise TimeoutError()
        advance(0.5)
        return "ok"

    monkeypatch.setattr(net, "_connect", connect)
    with net.bind(SimpleNamespace(timing=clock)):
        assert net.acquire("test") == "ok"
        advance(90)
    assert clock.total() == 13
    assert now[0] - clock.total() == 90.5
    assert len(calls) == 2


def test_cert_failure_is_not_retried(monkeypatch):
    connect = Mock(side_effect=ssl.SSLCertVerificationError())
    monkeypatch.setattr(net, "_connect", connect)
    with pytest.raises(ssl.SSLCertVerificationError):
        net.acquire("test")
    assert connect.call_count == 1


def test_no_credit_or_second_send_when_response_lost(tmp_path):
    conn = Mock()
    clock = net.Timing(tmp_path, 0)
    conn.getresponse.side_effect = ConnectionResetError()
    with net.bind(SimpleNamespace(timing=clock)):
        with pytest.raises(ConnectionResetError):
            net.send(conn, "POST", "/", b"payload", {"Authorization": "hidden"})
        with pytest.raises(RuntimeError, match="delivery_unknown"):
            net.acquire("test")
    assert conn.request.call_count == 1
    assert clock.total() == 0
    assert "hidden" not in clock.path.read_text()
    assert "payload" not in clock.path.read_text()


def test_reuse_only_drained_within_round(tmp_path, monkeypatch):
    conn = Mock(host="test")
    conn.sock.pending.return_value = 0
    monkeypatch.setattr(net.select, "select", lambda *_: ([], [], []))
    resp = Mock(will_close=False)
    resp.isclosed.return_value = True
    clock = net.Timing(tmp_path, 0)
    with net.bind(SimpleNamespace(timing=clock)):
        net.release(conn, resp)
        assert net.acquire("test") is conn
        net.release(conn, resp)
    clock.close()
    conn.close.assert_called_once()


def test_stream_error_keeps_elapsed(tmp_path):
    clock = net.Timing(tmp_path, 0)
    resp = Mock(length=1)
    resp.read1.side_effect = [b"data", b""]
    with (
        net.bind(SimpleNamespace(timing=clock)),
        pytest.raises(net.http.client.IncompleteRead),
    ):
        list(net.stream(resp))
    assert clock.uncertain and clock.total() == 0


def test_minimax_key_and_endpoint(tmp_path, monkeypatch):
    from zoetic import agent_host as host, minimax_setup as mm
    from zoetic.protocol import RunConfig

    key = tmp_path / "key"
    monkeypatch.setattr(mm, "KEY", key)
    key.write_text("fixture")
    key.chmod(0o644)
    with pytest.raises(PermissionError):
        mm.load_key()
    key.chmod(0o600)
    with pytest.raises(ValueError):
        RunConfig("stack_blocks", model=mm.MODEL, speed="fast").validated()
    tx = Mock(return_value=(Mock(status=200, headers={}), []))
    monkeypatch.setattr(net, "transport", tx)
    host._https_upstream_transport(
        mm.HOST, True, "POST", host.UPSTREAM_PREFIX + "/responses", b"{}", mm.load_key()
    )
    assert tx.call_args.args[:3] == ("api.minimax.io", "POST", "/v1/responses")
    assert tx.call_args.args[-1]["Authorization"] == "Bearer fixture"


def test_kimi_quota_exclusion(monkeypatch, tmp_path):
    from zoetic import kimi_quota as gate
    from zoetic.protocol import RunConfig

    RunConfig("stack_blocks", policy_kind="kimi_cli", model="k3.2-flash").validated()
    with pytest.raises(ValueError):
        RunConfig("stack_blocks", policy_kind="kimi_cli", model="other").validated()
    now = [10.0]
    clock = net.Timing(tmp_path, 0, lambda: now[0])
    monkeypatch.setattr(gate.time, "time", clock.now)
    monkeypatch.setattr(gate.time, "monotonic", clock.now)
    monkeypatch.setattr(gate.time, "sleep", lambda dt: now.__setitem__(0, now[0] + dt))
    q = dict(until=49, reason="limit_5h")
    monkeypatch.setattr(gate, "state", lambda: q)
    with net.bind(SimpleNamespace(timing=clock)):
        gate.Gate.pause(SimpleNamespace(runtime=tmp_path), q)
    assert clock.total() == 39
    assert json.loads(clock.path.read_text())["phase"] == "quota"


def test_diagnostics_keep_raw_and_net_distinct():
    db = Mock()
    db.conn.execute.return_value.fetchall.return_value = [(2.0, 982.0), (1.0, 6.0)]
    assert net.summarize(db) == {"reply_wait_s": 988.0, "credited_wait_s": 985.0}


def test_kimi_rejected_then_success(monkeypatch, tmp_path):
    from zoetic import kimi_driver as kd
    import contextlib

    monkeypatch.setattr(kd, "HOME", tmp_path)
    (tmp_path / "device_id").write_text("fixture")
    monkeypatch.setattr(kd, "success", lambda: None)
    now = [0.0]
    clock = net.Timing(tmp_path, 1, lambda: now[0])
    monkeypatch.setattr(net.time, "monotonic", clock.now)
    monkeypatch.setattr(net.time, "sleep", lambda dt: now.__setitem__(0, now[0] + dt))

    def fetch(*args):
        if now[0] == 0:
            now[0] += 2
            return 503, b"", ""
        now[0] += 20
        return 200, b"ok", ""

    drv = SimpleNamespace(
        config=SimpleNamespace(model="k3.2-flash"),
        runtime_dir=tmp_path,
        current="instruction",
        attachments={"instruction": []},
        max_requests=1,
        gate=SimpleNamespace(grant=lambda: contextlib.nullcontext("fixture")),
    )
    gw = kd.Gateway(drv, 1)
    gw.timing = clock
    gw.fetch = fetch
    data = dict(
        model="k3.2-flash",
        thinking=dict(type="enabled", effort="high"),
        stream=True,
        messages=[dict(role="user", content="instruction")],
        tools=[
            dict(function=dict(name="mcp__sandbox__" + x))
            for x in ["shell", "view_image"]
        ],
    )
    with net.bind(gw):
        gw.exchange(
            "POST",
            "/v1/chat/completions",
            "Bearer sandbox",
            json.dumps(data).encode(),
            Mock(),
            Mock(),
        )
    assert clock.total() == 5 and now[0] - clock.total() == 20
