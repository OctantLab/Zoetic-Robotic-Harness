"""Offline tests for Zoetic v2 `agy_cli` driver (`gemini-4-carbon`, `gemini-4-neon`)."""
from __future__ import annotations

import base64
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
from typing import Any, Iterator
import uuid
import zlib

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zoetic import admission
from zoetic.__main__ import _build_parser, _config_from_args
from zoetic.agent_host import (
    DEFAULT_AGY_BINARY,
    AgyCLIDriver,
    AgySubscriptionCLIDriver,
    PolicyDriverError,
    _UpstreamConnectError,
    create_policy_driver,
)
from zoetic.prompts import REPORT_FIELDS, validate_turn_output
from zoetic.protocol import ALLOWED_AGY_MODELS, ALLOWED_AGY_SUBSCRIPTION_MODELS, PairwiseLockViolation, RunConfig, verify_pairwise_suite
from zoetic.storage import RunDB, write_atomic

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def _valid_reply_dict(action_name: str = "observe", args: dict[str, Any] | None = None) -> dict[str, Any]:
    report = {field: f"val_{field}" for field in REPORT_FIELDS}
    calls = [{"name": action_name, "arguments": json.dumps(args or {})}] if action_name else []
    return {"report": report, "tool_calls": calls}


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self.now

    def advance(self, dt: float) -> None:
        with self._lock:
            self.now += dt

    def sleep(self, dt: float) -> None:
        with self._lock:
            self.sleeps.append(dt)
            self.now += dt


class FakeGeminiUpstreamServer:
    """Local threaded HTTP SSE server emulating Gemini `:streamGenerateContent?alt=sse`."""

    def __init__(self, clock: FakeClock | None = None):
        self.clock = clock
        self.requests: list[dict[str, Any]] = []
        self.scripted: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                parsed = json.loads(raw) if raw else {}
                with outer._lock:
                    outer.requests.append({"path": self.path, "headers": dict(self.headers), "body": parsed})
                    spec = outer.scripted.pop(0) if outer.scripted else {"kind": "finish"}

                if outer.clock and spec.get("advance_s"):
                    outer.clock.advance(float(spec["advance_s"]))

                kind = spec.get("kind", "finish")
                if kind == "disconnect_before_headers":
                    self.connection.close()
                    return
                if kind in ("429", "503"):
                    code = int(kind)
                    body = json.dumps({"error": {"code": code, "message": "resource exhausted", "status": "RESOURCE_EXHAUSTED"}}).encode()
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return

                parts = spec.get("parts") or [{"functionCall": {"name": "finish", "args": _valid_reply_dict("observe")}}]
                usage = spec.get("usage", {"promptTokenCount": 500, "cachedContentTokenCount": 120, "candidatesTokenCount": 40, "totalTokenCount": 540})
                ev = {
                    "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}],
                    "usageMetadata": usage,
                    "modelVersion": "gemini-4-neon" if "gemini-4-neon" in self.path else "gemini-4-carbon",
                    "responseId": f"resp_{uuid.uuid4().hex[:8]}",
                }
                payload = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def transport(
        self, method: str, path: str, body: bytes, auth: tuple[str, str | None], headers: dict[str, str] | None = None
    ) -> tuple[int, str, Any, dict[str, str]]:
        token, _ = auth
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, body=body or None, headers={"x-goog-api-key": token, "Content-Type": "application/json"})
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            raise _UpstreamConnectError(str(exc)) from None

        def _chunks() -> Iterator[bytes]:
            got_first = False
            try:
                while True:
                    ch = resp.read1(4096)
                    if not ch:
                        break
                    got_first = True
                    yield ch
            except (OSError, http.client.HTTPException) as exc:
                if not got_first:
                    raise _UpstreamConnectError(str(exc)) from None
                raise
            finally:
                resp.close()
                conn.close()

        return resp.status, resp.getheader("Content-Type", "application/octet-stream"), _chunks(), {}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def test_agy_protocol_factory_and_pairwise_model_switch(tmp_path: Path) -> None:
    assert ALLOWED_AGY_MODELS == ("gemini-4-carbon", "gemini-4-neon")
    c_carbon = RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gemini-4-carbon").validated()
    c_neon = RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gemini-4-neon").validated()
    assert c_carbon.model == "gemini-4-carbon"
    assert c_neon.model == "gemini-4-neon"

    res = verify_pairwise_suite([c_carbon, c_neon], vary_axis="model")
    assert res["cells"] == 1 and res["vary_axis"] == "model"

    with pytest.raises(ValueError, match="Unsupported agy CLI model"):
        RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gpt-6.2-astra").validated()
    with pytest.raises(ValueError, match="speed='standard'"):
        RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gemini-4-carbon", speed="fast").validated()

    db = RunDB(tmp_path / "run.db")
    try:
        drv = create_policy_driver(c_neon, tmp_path / "run_neon", db)
        assert isinstance(drv, AgyCLIDriver)
        drv.close()
    finally:
        db.close()

    if DEFAULT_AGY_BINARY.is_file():
        fp = admission.fingerprint(RunConfig(task="deposit_coin", mode="qualification", robot="arx_x5", policy_kind="agy_cli", model="gemini-4-neon").validated())
        assert fp["policy_kind"] == "agy_cli"
        assert fp["model"] == "gemini-4-neon"
        assert fp["codex_binary_sha256"] is None
        assert fp["agy_binary_sha256"] == fp["cli"] and len(fp["cli"]) == 64


def test_agy_driver_end_to_end_bwrap_memory_switch_and_gateway_security(tmp_path: Path) -> None:
    if not DEFAULT_AGY_BINARY.is_file():
        pytest.skip("agy binary not installed")

    run_dir = tmp_path / "run-carbon"
    run_dir.mkdir()
    db = RunDB(run_dir / "run.db")
    write_atomic(run_dir / "private_eval_secret.json", '{"secret_score": 1.0}')
    img0 = run_dir / "public/observations/head0.png"
    write_atomic(img0, TINY_PNG)

    upstream = FakeGeminiUpstreamServer()
    secret_key = "AIzaFAKE_ZOETIC_V2_NEVER_LEAK_12345"
    try:
        sig0 = base64.b64encode(b"sig-round-0").decode("ascii")
        upstream.scripted.extend([
            # Round 0 step 1: real run_command + read_file on staged image
            {
                "parts": [
                    {"thought": True, "thoughtSignature": sig0, "text": "inspecting"},
                    {
                        "functionCall": {
                            "name": "run_command",
                            "args": {
                                "CommandLine": (
                                    "/usr/bin/python3 -c \"import json, pathlib, socket; "
                                    "res={'home_absent': not pathlib.Path('/home').exists(), "
                                    "'storage_absent': not pathlib.Path('/run/media').exists(), "
                                    "'lo_only': [n for _, n in socket.if_nameindex()]==['lo'], "
                                    "'public_ro': False}; "
                                    "exec('try:\\n open(\\\"/public/hack.txt\\\",\\\"a\\\").close()\\nexcept OSError:\\n res[\\\"public_ro\\\"]=True'); "
                                    "pathlib.Path('/work/probe.json').write_text(json.dumps(res))\""
                                ),
                                "WaitMsBeforeAsync": 5000,
                                "toolSummary": "Check sandbox isolation",
                            },
                        }
                    },
                    {"functionCall": {"name": "read_file", "args": {"Path": "/workspace/image-0.png"}}},
                ],
            },
            # Round 0 step 2: finish with valid 10-field reply
            {"parts": [{"functionCall": {"name": "finish", "args": _valid_reply_dict("observe")}}]},
            # Round 1 (resumed): finish directly
            {"parts": [{"functionCall": {"name": "finish", "args": _valid_reply_dict("wait_ticks", {"ticks": 1})}}]},
        ])

        cfg_carbon = RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gemini-4-carbon", single_run_memory=True).validated()
        drv = AgyCLIDriver(cfg_carbon, run_dir, db, upstream_transport=upstream.transport, auth_loader=lambda: (secret_key, None))
        try:
            r0 = drv.run_round(round_idx=0, system_prompt="System prompt", user_prompt='{"round":0}', image_paths=[img0])
            assert validate_turn_output(r0.output) == (True, None)
            assert r0.conversation_continued is False
            assert r0.thread_id and drv.has_active_conversation() is True
            # omitted thoughtsTokenCount stays None, NEVER 0
            assert r0.usage["input_tokens"] == 1000
            assert r0.usage["cached_tokens"] == 240
            assert r0.usage["output_tokens"] == 80
            assert r0.usage["reasoning_tokens"] is None

            probe = json.loads((run_dir / "public/work/probe.json").read_text(encoding="utf-8"))
            assert probe == {"home_absent": True, "storage_absent": True, "lo_only": True, "public_ro": True}

            r1 = drv.run_round(round_idx=1, system_prompt="System prompt", user_prompt='{"round":1}', image_paths=[])
            assert r1.conversation_continued is True
            assert validate_turn_output(r1.output) == (True, None)
            assert drv.image_cache.misses == 1
            assert drv.image_cache.hits >= 1

            # Verify RunDB hash chain & secret non-leakage
            rows = db.conn.execute(
                "SELECT seq, http_status, input_tokens, cached_tokens, output_tokens, reasoning_tokens, prev_chain_sha256, chain_sha256, req_blob, resp_blob FROM model_requests ORDER BY seq"
            ).fetchall()
            assert len(rows) == 3
            prev_h = "0" * 64
            for _, status, in_t, ca_t, out_t, reas_t, p_sha, c_sha, req_b, resp_b in rows:
                assert status == 200 and in_t == 500 and ca_t == 120 and out_t == 40 and reas_t is None
                assert p_sha == prev_h and len(c_sha) == 64 and c_sha != prev_h
                prev_h = c_sha
                assert secret_key.encode() not in zlib.decompress(req_b)
                assert secret_key.encode() not in zlib.decompress(resp_b)

            # Gateway security checks: forged thoughtSignature & hosted googleSearch tool rejected
            gw = drv._make_gateway(2, "tok")
            forged = json.dumps({
                "contents": [{"role": "user", "parts": [{"thoughtSignature": "Zm9yZ2Vk", "text": "x"}]}],
                "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}},
            }).encode()
            with pytest.raises(Exception, match="opaque_context_not_observed"):
                gw._validate_request("POST", "/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse", forged)

            hosted = json.dumps({
                "contents": [{"role": "user", "parts": [{"text": "x"}]}],
                "tools": [{"googleSearch": {}}],
                "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}},
            }).encode()
            with pytest.raises(Exception, match="hosted_tool_not_allowed"):
                gw._validate_request("POST", "/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse", hosted)
        finally:
            drv.close()

        # Switch to gemini-4-neon
        run_neon = tmp_path / "run-neon"
        run_neon.mkdir()
        db_neon = RunDB(run_neon / "run.db")
        try:
            upstream.scripted.append({"parts": [{"functionCall": {"name": "finish", "args": _valid_reply_dict("observe")}}]})
            cfg_neon = RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gemini-4-neon", single_run_memory=False).validated()
            drv_neon = AgyCLIDriver(cfg_neon, run_neon, db_neon, upstream_transport=upstream.transport, auth_loader=lambda: (secret_key, None))
            try:
                rn = drv_neon.run_round(round_idx=0, system_prompt="Sys", user_prompt='{"round":0}')
                assert validate_turn_output(rn.output) == (True, None)
            finally:
                drv_neon.close()
        finally:
            db_neon.close()

        assert upstream.requests[0]["path"] == "/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse"
        assert upstream.requests[-1]["path"] == "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse"
    finally:
        db.close()
        upstream.close()


def test_agy_driver_capacity_backoff_and_workspace_rollback(tmp_path: Path) -> None:
    if not DEFAULT_AGY_BINARY.is_file():
        pytest.skip("agy binary not installed")

    run_dir = tmp_path / "run-backoff"
    run_dir.mkdir()
    db = RunDB(run_dir / "run.db")
    clock = FakeClock()
    upstream = FakeGeminiUpstreamServer(clock=clock)
    try:
        upstream.scripted.extend([
            {"kind": "429", "advance_s": 0.4},
            {"kind": "503", "advance_s": 0.6},
            {"kind": "finish", "advance_s": 1.5},
        ])
        (run_dir / "public/work").mkdir(parents=True, exist_ok=True)
        (run_dir / "public/work/kept.txt").write_text("clean", encoding="utf-8")
        cfg = RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gemini-4-carbon", single_run_memory=False).validated()
        drv = AgyCLIDriver(
            cfg, run_dir, db, upstream_transport=upstream.transport, auth_loader=lambda: ("tok", None),
            backoff_delays_s=(2.0, 4.0), mono=clock, sleep_fn=clock.sleep,
        )
        try:
            res = drv.run_round(round_idx=0, system_prompt="Sys", user_prompt='{"round":0}')
            assert validate_turn_output(res.output) == (True, None)
            assert clock.sleeps == [2.0, 4.0]
            assert res.credited_wait_s == pytest.approx(0.4 + 2.0 + 0.6 + 4.0, abs=1e-6)
            assert res.model_own_s == pytest.approx(1.5, abs=1e-6)
            assert res.reply_wait_s == pytest.approx(8.5, abs=1e-6)
            assert (run_dir / "public/work/kept.txt").read_text(encoding="utf-8") == "clean"
        finally:
            drv.close()

        # Exhausted capacity raises PolicyDriverError preserving timing
        upstream.scripted.extend([{"kind": "429", "advance_s": 0.2}] * 3)
        drv2 = AgyCLIDriver(
            cfg, run_dir, db, upstream_transport=upstream.transport, auth_loader=lambda: ("tok", None),
            backoff_delays_s=(1.0, 2.0), mono=clock, sleep_fn=clock.sleep,
        )
        try:
            with pytest.raises(PolicyDriverError, match="upstream_transient_exhausted"):
                drv2.run_round(round_idx=1, system_prompt="Sys", user_prompt='{"round":1}')
        finally:
            drv2.close()
    finally:
        db.close()
        upstream.close()


def test_agy_subscription_config_and_boundaries(tmp_path: Path) -> None:
    parser = _build_parser()
    args = parser.parse_args(["run", "--task", "deposit_coin", "--policy-kind", "agy_cli", "--agy-auth", "subscription", "--dry-run"])
    cfg_default = _config_from_args(args)
    assert cfg_default.agy_auth == "subscription"
    assert cfg_default.model == "gemini-4-neon-high"

    args_norm = parser.parse_args(["run", "--task", "deposit_coin", "--policy-kind", "agy_cli", "--agy-auth", "subscription", "--model", "gemini-4-carbon"])
    assert _config_from_args(args_norm).model == "gemini-4-carbon-high"
    assert "claude-opus-5-5-high" in ALLOWED_AGY_SUBSCRIPTION_MODELS

    with pytest.raises(ValueError, match="agy_auth='subscription' requires policy_kind='agy_cli'"):
        RunConfig(task="deposit_coin", policy_kind="codex_cli", model="gpt-6.2-astra", agy_auth="subscription").validated()

    with pytest.raises(ValueError, match="agy_auth='api_key'"):
        RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gemini-4-neon-high", agy_auth="api_key").validated()

    c_api = RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gemini-4-neon", agy_auth="api_key").validated()
    c_sub = RunConfig(task="deposit_coin", policy_kind="agy_cli", model="gemini-4-neon-high", agy_auth="subscription").validated()
    assert admission.boundary_fingerprint(c_api)["boundary_fingerprint_sha256"] != admission.boundary_fingerprint(c_sub)["boundary_fingerprint_sha256"]

    with pytest.raises(PairwiseLockViolation, match="confounding fields"):
        verify_pairwise_suite([c_api, c_sub], vary_axis="model")


def test_agy_subscription_driver_bwrap_memory_and_token_accounting(tmp_path: Path, request) -> None:
    import socket as _socket

    fake_bin = tmp_path / "fake_agy.py"
    fake_bin.write_text(
        """#!/usr/bin/python3
import json, os, pathlib, socket, sys

args = sys.argv[1:]
settings = json.loads(args[args.index('--settings') + 1])
assert 'modelProvider' not in settings
assert 'search_web' in settings['permissions']['deny']
assert 'invoke_subagent' in settings['permissions']['deny']
assert not pathlib.Path('/home').exists()
assert not pathlib.Path('/run/media').exists()
assert pathlib.Path('/public').exists()
bus_addr = os.environ.get('DBUS_SESSION_BUS_ADDRESS', '')
assert bus_addr.startswith('unix:path=')
bus_path = bus_addr.split('path=', 1)[1]
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
    s.connect(bus_path)
    turn = int(s.recv(32).decode().strip())

cid = 'sub-thread-001'
is_resume = '--conversation' in args
if turn == 1:
    pathlib.Path('/work/dirty-from-attempt-1.txt').write_text('should-rollback', encoding='utf-8')
    sys.stderr.write('429 RESOURCE_EXHAUSTED\\n')
    print(json.dumps({'event': 'result', 'result': {'conversation_id': cid, 'status': 'FAILED', 'error': '429 RESOURCE_EXHAUSTED'}}), flush=True)
    raise SystemExit(1)

reply_action = 'observe' if not is_resume else 'finish_episode'
payload = {
    'report': {
        'observation': 'obs', 'judgement': 'j', 'uncertainty': 'u', 'needed_information': 'n',
        'next_action': reply_action, 'verification': 'v', 'previous_result': 'none',
        'target': 't', 'target_state': 's', 'previous_step_check': 'none',
    },
    'tool_calls': [{'name': reply_action, 'arguments': '{}'}],
}

if not is_resume:
    # Two API steps in round 0: tool step + final agent_response step; cumulative result.usage must NOT overwrite step deltas.
    pathlib.Path('/work/probe-sub.txt').write_text('ok', encoding='utf-8')
    print(json.dumps({'event': 'step_update', 'step_update': {'conversation_id': cid, 'step_index': 1, 'state': 'DONE', 'step_type': 'agent_response', 'duration_seconds': 0.5, 'usage': {'input_tokens': 100, 'output_tokens': 20, 'thinking_tokens': 10, 'cache_read_tokens': 40, 'total_tokens': 120}}}), flush=True)
    print(json.dumps({'event': 'step_update', 'step_update': {'conversation_id': cid, 'step_index': 2, 'state': 'DONE', 'step_type': 'agent_response', 'duration_seconds': 0.7, 'usage': {'input_tokens': 50, 'output_tokens': 30, 'thinking_tokens': 15, 'cache_read_tokens': 100, 'total_tokens': 80}}}), flush=True)
    print(json.dumps({'event': 'result', 'result': {'conversation_id': cid, 'status': 'SUCCESS', 'structured_output': payload, 'usage': {'input_tokens': 150, 'output_tokens': 50, 'thinking_tokens': 25, 'cache_read_tokens': 140, 'total_tokens': 200}}}), flush=True)
else:
    # Round 1: result.usage is cumulative across turns, while step_update carries ONLY turn 1's usage.
    print(json.dumps({'event': 'step_update', 'step_update': {'conversation_id': cid, 'step_index': 3, 'state': 'DONE', 'step_type': 'agent_response', 'duration_seconds': 0.4, 'usage': {'input_tokens': 25, 'output_tokens': 12, 'thinking_tokens': 5, 'cache_read_tokens': 200, 'total_tokens': 37}}}), flush=True)
    print(json.dumps({'event': 'result', 'result': {'conversation_id': cid, 'status': 'SUCCESS', 'structured_output': payload, 'usage': {'input_tokens': 175, 'output_tokens': 62, 'thinking_tokens': 30, 'cache_read_tokens': 340, 'total_tokens': 237}}}), flush=True)
""",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    # Keep IPC outside the persistent experiment mount, like the real session bus.
    import os
    import tempfile
    ipc = tempfile.TemporaryDirectory(prefix="agy-test-", dir=f"/run/user/{os.getuid()}")
    request.addfinalizer(ipc.cleanup)
    bus_sock = Path(ipc.name) / "bus"
    srv_sock = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    srv_sock.bind(str(bus_sock))
    srv_sock.listen(8)
    stop_flag = threading.Event()

    def _serve_counter() -> None:
        n = 0
        srv_sock.settimeout(0.05)
        while not stop_flag.is_set():
            try:
                conn, _ = srv_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                n += 1
                conn.sendall(f"{n}\n".encode())

    t_srv = threading.Thread(target=_serve_counter, daemon=True)
    t_srv.start()

    run_dir = tmp_path / "run-sub"
    run_dir.mkdir()
    db = RunDB(run_dir / "run.db")
    clock = FakeClock()
    try:
        cfg = RunConfig(task="deposit_coin", policy_kind="agy_cli", agy_auth="subscription", model="gemini-4-neon-high", single_run_memory=True).validated()
        drv = AgySubscriptionCLIDriver(
            cfg, run_dir, db, agy_binary=fake_bin, bus_path=bus_sock,
            backoff_delays_s=(1.5,), mono=clock, sleep_fn=clock.sleep,
        )
        try:
            r0 = drv.run_round(round_idx=0, system_prompt="Sys", user_prompt='{"round":0}')
            assert r0.output["tool_calls"][0]["name"] == "observe"
            assert not r0.conversation_continued
            assert r0.thread_id == "sub-thread-001"
            assert clock.sleeps == [1.5]
            assert not (run_dir / "public/work/dirty-from-attempt-1.txt").exists()
            assert (run_dir / "public/work/probe-sub.txt").read_text(encoding="utf-8") == "ok"
            # Round 0 total: (100+40)+(50+100)=290 input (140 cached), 50 output, 25 reasoning
            assert r0.usage == {"input_tokens": 290, "cached_tokens": 140, "output_tokens": 50, "reasoning_tokens": 25}

            r1 = drv.run_round(round_idx=1, system_prompt="Sys", user_prompt='{"round":1}')
            assert r1.conversation_continued is True
            assert r1.output["tool_calls"][0]["name"] == "finish_episode"
            # Round 1 uses per-step delta ONLY (25+200=225 input, 200 cached, 12 output, 5 reasoning), NOT cumulative 175+340
            assert r1.usage == {"input_tokens": 225, "cached_tokens": 200, "output_tokens": 12, "reasoning_tokens": 5}

            summary = db.token_summary()
            assert summary["single_requests"] == 3
            assert summary["has_unknown_tokens"] is False
            assert summary["input_tokens"] == 515
            assert summary["cached_tokens"] == 340
            assert summary["output_tokens"] == 62
            assert summary["reasoning_tokens"] == 30
        finally:
            drv.close()
    finally:
        stop_flag.set()
        db.close()
        srv_sock.close()

