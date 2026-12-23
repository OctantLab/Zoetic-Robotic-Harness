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
