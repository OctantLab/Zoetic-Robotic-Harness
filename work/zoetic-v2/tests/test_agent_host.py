"""Comprehensive tests for Zoetic v2 M02/M03 prompts, bwrap sandbox, gateway, rollback, and drivers."""
from __future__ import annotations

import base64
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Any, Iterator
import uuid
import zlib

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zoetic.agent_host import (
    CodexCLIDriver,
    LocalHTTPDriver,
    PolicyDriverError,
    _UpstreamConnectError,
    create_policy_driver,
)
from zoetic.prompts import (
    EXPLORATION_DECLARATION,
    REPORT_FIELDS,
    build_round_inputs,
    build_system_prompt,
    output_schema,
    validate_turn_output,
)
from zoetic.protocol import RunConfig
from zoetic.storage import DATA_MOUNT, RunDB, verify_test_storage, write_atomic

# Minimal valid 1x1 PNG bytes for vision tests
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)
TINY_PNG_2 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)


def _valid_reply_dict(action_name: str = "observe", args: dict[str, Any] | None = None) -> dict[str, Any]:
    report = {field: f"val_{field}" for field in REPORT_FIELDS}
    calls = [{"name": action_name, "arguments": json.dumps(args or {})}] if action_name else []
    return {"report": report, "tool_calls": calls}


class FakeClock:
    """Deterministic monotonic clock + sleep hook for exact timing accounting verification."""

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


@pytest.fixture
def isolated_run_env() -> Iterator[tuple[Path, RunDB]]:
    verify_test_storage()
    base = DATA_MOUNT / "work/zoetic-v2/_unit_test_agent_host" / f"run-{uuid.uuid4().hex[:8]}"
    base.mkdir(parents=True, exist_ok=True)
    db = RunDB(base / "run.db")
    try:
        yield base, db
    finally:
        db.close()
        shutil.rmtree(base, ignore_errors=True)


class FakeUpstreamSSEServer:
    """Local threaded HTTP SSE server emulating ChatGPT Codex `/backend-api/codex/responses`."""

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
                    spec = outer.scripted.pop(0) if outer.scripted else {"kind": "ok"}

                if outer.clock and spec.get("advance_s"):
                    outer.clock.advance(float(spec["advance_s"]))

                kind = spec.get("kind", "ok")
                if kind == "disconnect_before_headers":
                    self.connection.close()
                    return
                if kind in ("429", "503"):
                    code = int(kind)
                    body = json.dumps({"error": {"message": "upstream overloaded", "code": f"http_{code}"}}).encode()
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return
                if kind == "sse_at_capacity":
                    frame = (
                        b'data: {"type":"error","error":{"code":"model_at_capacity",'
                        b'"message":"Selected model is at capacity. Please try again."}}\n\n'
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.flush()
                    return

                reply_text = spec.get("reply_text") or json.dumps(_valid_reply_dict())
                usage = spec.get(
                    "usage",
                    {
                        "input_tokens": 1200,
                        "output_tokens": 80,
                        "input_tokens_details": {"cached_tokens": 900},
                        # Intentionally omit reasoning_tokens unless specified to verify None (never 0)
                    },
                )
                enc_item = spec.get("encrypted_content")
                events: list[bytes] = []
                if enc_item:
                    events.append(
                        f'data: {json.dumps({"type": "response.output_item.done", "item": {"type": "reasoning", "encrypted_content": enc_item}})}\n\n'.encode()
                    )
                completed_ev = {
                    "type": "response.completed",
                    "response": {
                        "id": f"resp_{uuid.uuid4().hex[:8]}",
                        "status": "completed",
                        "output_text": reply_text,
                        "usage": usage,
                    },
                }
                events.append(f"data: {json.dumps(completed_ev)}\n\n".encode())
                events.append(b"data: [DONE]\n\n")

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("x-codex-turn-state", "turn-ok")
                self.send_header("Connection", "close")
                self.end_headers()
                for ev in events:
                    self.wfile.write(ev)
                    self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def transport(
        self, method: str, path: str, body: bytes, auth: tuple[str, str | None], headers: dict[str, str] | None = None
    ) -> tuple[int, str, Any, dict[str, str]]:
        token, account = auth
        hdrs = {
            **(headers or {}),
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        if account:
            hdrs["ChatGPT-Account-ID"] = account
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, body=body or None, headers=hdrs)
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

        ret = {k.lower(): v for k, v in resp.getheaders() if k.lower() == "x-codex-turn-state"}
        return resp.status, resp.getheader("Content-Type", "application/octet-stream"), _chunks(), ret

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _make_mock_codex_binary(dest: Path) -> Path:
    """Create an executable Python mock `codex` CLI that runs INSIDE the real bwrap sandbox."""
    script = '''#!/usr/bin/python3
import base64, http.client, json, os, pathlib, socket, sys, urllib.parse

def parse_args(argv):
    cfg, images, out_last, model, resume_tid = {}, [], None, None, None
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "resume" and i + 1 < len(argv):
            resume_tid = argv[i + 1]; i += 2; continue
        if a == "-c" and i + 1 < len(argv):
            k, v = argv[i + 1].split("=", 1)
            cfg[k] = json.loads(v); i += 2; continue
        if a == "--image" and i + 1 < len(argv):
            images.append(argv[i + 1]); i += 2; continue
        if a == "--output-last-message" and i + 1 < len(argv):
            out_last = argv[i + 1]; i += 2; continue
        if a == "--model" and i + 1 < len(argv):
            model = argv[i + 1]; i += 2; continue
        i += 1
    return cfg, images, out_last, model, resume_tid

def main():
    # 1. Verify strict OS sandbox isolation inside bwrap
    assert not pathlib.Path("/home").exists(), "host home leaked"
    assert not pathlib.Path("/run/media").exists(), "storage mount leaked"
    assert not pathlib.Path("/public/../../run.db").exists()
    assert [n for _, n in socket.if_nameindex()] == ["lo"], "non-loopback net leaked"
    skills_path = pathlib.Path("/lib/skills.py")
    expect_skills = os.environ.get("ZOETIC_EXPECT_SKILLS_LIB")
    if expect_skills == "1":
        assert skills_path.is_file(), "/lib/skills.py missing"
    elif expect_skills == "0":
        assert not skills_path.exists(), "/lib/skills.py unexpectedly mounted"
    # /public and (when mounted) /lib/skills.py must be read-only
    ro_targets = ["/public/hack.txt"] + (["/lib/skills.py"] if skills_path.exists() else [])
    for ro_target in ro_targets:
        try:
            open(ro_target, "a").close()
            raise AssertionError(f"{ro_target} was writable!")
        except OSError:
            pass

    cfg, images, out_last, model, resume_tid = parse_args(sys.argv)
    prompt_raw = sys.stdin.read()
    # Extract JSON packet before attached image lines
    first_line = prompt_raw.splitlines()[0]
    packet = json.loads(first_line)
    mode = packet.get("latest_observation", {}).get("test_directive", "normal")
    codex_home = pathlib.Path(os.environ["CODEX_HOME"])

    tid = resume_tid or "11111111-2222-3333-4444-555555555555"
    print(json.dumps({"type": "thread.started", "thread_id": tid}), flush=True)

    # Persist/read conversation history inside CODEX_HOME to emulate real Codex CLI single-run memory
    hist_file = codex_home / "session_items.json"
    prior_items = json.loads(hist_file.read_text()) if (resume_tid and hist_file.is_file()) else []

    if mode == "write_then_oom" and "NOTICE: previous CLI attempt exceeded" not in prompt_raw:
        pathlib.Path("/work/oom_cheat.txt").write_text("free compute attempt")
        if pathlib.Path("/work/round0_kept.txt").exists():
            pathlib.Path("/work/round0_kept.txt").write_text("corrupted_by_oom")
        pathlib.Path("/memory/oom_leak.md").write_text("leaked note")
        (codex_home / "oom_corrupt.jsonl").write_text("partial session")
        # Allocate ~96 MiB and hold so host RSS guard catches and kills process group
        _hog = bytearray(96 * 1024 * 1024)
        for k in range(0, len(_hog), 4096):
            _hog[k] = 1
        import time
        time.sleep(5.0)
        return 0

    if mode == "write_on_round0":
        pathlib.Path("/work/round0_kept.txt").write_text("clean_round0_artifact")
        pathlib.Path("/memory/round0_note.md").write_text("clean_round0_memory")

    if mode == "write_before_upstream":
        pathlib.Path("/work/transient_dirty.txt").write_text("should roll back if upstream 429s")
        pathlib.Path("/memory/transient_dirty.md").write_text("should roll back if upstream 429s")

    base_url = cfg["model_providers.audited.base_url"]
    u = urllib.parse.urlsplit(base_url)
    token = os.environ[cfg["model_providers.audited.env_key"]]

    cur_images = []
    for img_path in images:
        b = pathlib.Path(img_path).read_bytes()
        mime = "image/png" if img_path.endswith(".png") else "image/jpeg"
        cur_images.append({"type": "input_image", "image_url": f"data:{mime};base64,{base64.b64encode(b).decode()}"})

    n_calls = int(packet.get("latest_observation", {}).get("num_requests", 1))
    last_text = ""
    observed_enc = None
    for step in range(n_calls):
        inp = [*prior_items, {"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"step-{step}"}, *cur_images]}]
        if mode == "forge_encrypted":
            inp.append({"type": "reasoning", "encrypted_content": "unobserved_forged_cipher"})
        body = json.dumps({
            "model": model,
            "instructions": cfg["developer_instructions"],
            "input": inp,
            "store": False,
            "stream": True,
            "reasoning": {"effort": cfg["model_reasoning_effort"]},
            **({"service_tier": "priority"} if cfg.get("service_tier") == "fast" else {}),
        }).encode()
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=10)
        conn.request("POST", u.path + "/responses", body=body, headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "session-id": tid,
        })
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        if resp.status != 200:
            sys.stderr.write(raw.decode("utf-8", "replace"))
            return 2
        for frame in raw.replace(b"\\r\\n", b"\\n").split(b"\\n\\n"):
            dlines = [ln[5:].strip() for ln in frame.splitlines() if ln.startswith(b"data:")]
            if not dlines or dlines == [b"[DONE]"]:
                continue
            ev = json.loads(b"\\n".join(dlines))
            if ev.get("type") == "error":
                return 3
            if ev.get("type") == "response.output_item.done":
                ec = (ev.get("item") or {}).get("encrypted_content")
                if ec:
                    observed_enc = ec
            if ev.get("type") == "response.completed":
                last_text = ev["response"].get("output_text", "")

    saved = [*prior_items, {"type": "message", "role": "user", "content": cur_images}]
    if observed_enc:
        saved.append({"type": "reasoning", "encrypted_content": observed_enc})
    hist_file.write_text(json.dumps(saved))

    if mode == "write_after_success":
        pathlib.Path("/work/success_artifact.txt").write_text("persisted_after_retry")

    pathlib.Path(out_last).write_text(last_text)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''
    write_atomic(dest, script, mode=0o755)
    dest.chmod(0o755)
    return dest


# ---------------------------------------------------------------------------
# 1. Prompt Builder & Zero-Leakage Tests
# ---------------------------------------------------------------------------


def test_prompts_10_field_schema_and_zero_scoring_or_time_leakage(isolated_run_env: tuple[Path, RunDB]) -> None:
    run_dir, _ = isolated_run_env
    schema = output_schema()
    assert schema["required"] == ["report", "tool_calls"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]["report"]["required"]) == set(REPORT_FIELDS)
    assert len(REPORT_FIELDS) == 10

    ok, err = validate_turn_output(_valid_reply_dict("move_pose", {"arm": "left"}))
    assert ok is True and err is None

    bad_missing = _valid_reply_dict()
    del bad_missing["report"]["previous_step_check"]
    ok2, err2 = validate_turn_output(bad_missing)
    assert ok2 is False and "report" in (err2 or "")

    bad_args = {"report": {f: "x" for f in REPORT_FIELDS}, "tool_calls": [{"name": "observe", "arguments": {}}]}
    ok3, err3 = validate_turn_output(bad_args)
    assert ok3 is False and "arguments" in (err3 or "")

    exp_dir = run_dir / "exp_cards"
    exp_dir.mkdir(parents=True)
    write_atomic(exp_dir / "grasp.md", "seen 3 times")
    write_atomic(exp_dir / "grasp.other-ways.md", "seen 1 time")

    forbidden_Leak_patterns = re.compile(
        r"\b(policy_time|policy_seconds|3600|1800|all_robot_back_to_origin|back to origin|arms? to home|"
        r"reward|scor(?:e|ing)|benchmark|privileged|truth|oracle)\b|真值|回原位|评分",
        re.IGNORECASE,
    )

    for info_mode in ("sensor_only", "spatial_open"):
        for clean in (True, False):
            cfg = RunConfig(
                task="deposit_coin",
                info_mode=info_mode,  # type: ignore[arg-type]
                clean_mode=clean,
                experience_cards_dir=str(exp_dir),
                policy_time_limit_s=3600,
            ).validated()
            tools = [
                {"name": "observe", "description": "Read sensors"},
                {"name": "mark_point", "description": "3D point from depth"},
                *([{"name": "scene_read", "description": "Read object poses"}] if info_mode == "spatial_open" else []),
            ]
            sys_p, usr_p, _ = build_round_inputs(
                cfg,
                task_instruction="Put the coin into the piggy bank.",
                round_idx=2,
                latest_observation={"obs_id": "obs_0002"},
                previous_tool_results=[],
                available_tools=tools,
                ticks_used=50,
                ticks_allowed=None,
                conversation_continued=False,
            )
            assert not forbidden_Leak_patterns.search(sys_p), f"Forbidden leak in system prompt ({info_mode}, clean={clean}): {sys_p}"
            assert not forbidden_Leak_patterns.search(usr_p), f"Forbidden leak in user prompt ({info_mode}, clean={clean}): {usr_p}"
            assert "/lib/skills.py" not in sys_p
            assert EXPLORATION_DECLARATION in sys_p
            assert "/experience/grasp.md" in sys_p and "/experience/grasp.other-ways.md" in sys_p
            if clean:
                assert "Verify physical object motion" not in sys_p

            packet = json.loads(usr_p)
            rs = packet["run_status"]
            assert rs["round"] == 2
            assert rs["rounds_allowed"] == 40
            assert rs["rounds_left_after_this"] == 37
            assert rs["native_control_ticks_used"] == 50
            assert rs["native_control_ticks_allowed"] is None
            assert "policy_seconds_used" not in rs and "policy_seconds_allowed" not in rs

    cfg_skills = RunConfig(task="deposit_coin", include_skills_lib=True).validated()
    sys_skills = build_system_prompt(cfg_skills, "Put the coin into the piggy bank.")
    assert "/lib/skills.py" in sys_skills


def test_prompts_spatial_guidance_and_single_run_memory_prefix_stability() -> None:
    # No-depth sensor_only with pointer guidance omits depth.npz and scene_read
    cfg_no_depth = RunConfig(
        task="stack_blocks", info_mode="sensor_only", depth_enabled=False, spatial_guidance="pointer"
    ).validated()
    s_nd = build_system_prompt(cfg_no_depth, "Stack blocks.", offered_tool_names=("observe", "mark_point"))
    assert "Where spatial information is." in s_nd
    assert "depth.npz" not in s_nd
    assert "scene_read" not in s_nd

    # Single-run memory: round 0 includes available_tools; round 1+ omits available_tools & keeps identical system_prompt
    cfg_mem = RunConfig(task="stack_blocks", single_run_memory=True).validated()
    tools = [{"name": "observe", "parameters": {"type": "object"}}]
    sys0, usr0, _ = build_round_inputs(
        cfg_mem, task_instruction="Stack blocks.", round_idx=0, latest_observation={"id": 0},
        previous_tool_results=[], available_tools=tools, ticks_used=0, conversation_continued=False,
    )
    sys1, usr1, _ = build_round_inputs(
        cfg_mem, task_instruction="Stack blocks.", round_idx=1, latest_observation={"id": 1},
        previous_tool_results=[{"name": "observe", "ok": True}], available_tools=tools, ticks_used=10,
        conversation_continued=True,
    )
    assert sys0 == sys1  # 100% deterministic prefix
    assert "available_tools" in json.loads(usr0)
    p1 = json.loads(usr1)
    assert "available_tools" not in p1
    assert "earlier_rounds" not in p1
    assert "unchanged" in p1

    # Restarted conversation re-sends available_tools + earlier_rounds
    _, usr_restart, _ = build_round_inputs(
        cfg_mem, task_instruction="Stack blocks.", round_idx=2, latest_observation={"id": 2},
        previous_tool_results=[], available_tools=tools, ticks_used=20,
        earlier_rounds=[{"round": 0}, {"round": 1}], conversation_continued=False, conversation_restarted=True,
    )
    pr = json.loads(usr_restart)
    assert "available_tools" in pr and "earlier_rounds" in pr and "conversation_restarted" in pr


# ---------------------------------------------------------------------------
# 2. Gateway Streaming, Image SHA-256 LRU Cache, Encrypted Chain & RunDB Audit
# ---------------------------------------------------------------------------


def test_codex_cli_gateway_streaming_lru_cache_and_rundb_hash_chain(isolated_run_env: tuple[Path, RunDB]) -> None:
    run_dir, db = isolated_run_env
    # Plant a host-private evaluation file in run_dir to verify bwrap cannot see it
    write_atomic(run_dir / "private_eval_secret.json", '{"secret_score": 1.0}')

    img0 = run_dir / "public/observations/head0.png"
    img1 = run_dir / "public/observations/head1.png"
    write_atomic(img0, TINY_PNG)
    write_atomic(img1, TINY_PNG_2)

    mock_bin = _make_mock_codex_binary(run_dir / "runtime/mock_codex")
    upstream = FakeUpstreamSSEServer()
    try:
        upstream.scripted.extend([
            {"kind": "ok", "encrypted_content": "enc_round0_step0"},
            {"kind": "ok", "encrypted_content": "enc_round0_step1"},
            {"kind": "ok", "encrypted_content": "enc_round1_step0"},
        ])
        cfg = RunConfig(task="deposit_coin", model="gpt-6.2-astra", speed="fast", single_run_memory=True).validated()
        driver = CodexCLIDriver(
            cfg, run_dir, db, codex_binary=mock_bin,
            upstream_transport=upstream.transport, auth_loader=lambda: ("fake-secret-token", "acct-123"),
        )
        try:
            # Round 0: 2 single HTTP requests inside one CLI turn with img0
            r0 = driver.run_round(
                round_idx=0,
                system_prompt="System instructions",
                user_prompt=json.dumps({"round": 0, "latest_observation": {"num_requests": 2, "test_directive": "write_on_round0"}}),
                image_paths=[img0],
            )
            assert validate_turn_output(r0.output) == (True, None)
            assert r0.conversation_continued is False
            assert r0.thread_id == "11111111-2222-3333-4444-555555555555"
            assert driver.has_active_conversation() is True
            # Missing reasoning_tokens must stay None, NEVER 0
            assert r0.usage["input_tokens"] == 2400
            assert r0.usage["cached_tokens"] == 1800
            assert r0.usage["output_tokens"] == 160
            assert r0.usage["reasoning_tokens"] is None

            # Round 1: resumes conversation, re-sends img0 (from CODEX_HOME history) + observed encrypted_content + img1
            r1 = driver.run_round(
                round_idx=1,
                system_prompt="System instructions",
                user_prompt=json.dumps({"round": 1, "latest_observation": {"num_requests": 1}}),
                image_paths=[img1],
            )
            assert r1.conversation_continued is True
            assert validate_turn_output(r1.output) == (True, None)

            # Image SHA-256 LRU cache: only 2 unique images decoded across all 3 requests!
            assert driver.image_cache.misses == 2
            assert driver.image_cache.hits >= 2

            # Verify RunDB single-transaction hash chain & token preservation
            rows = db.conn.execute(
                "SELECT seq, round_idx, http_status, input_tokens, cached_tokens, output_tokens, reasoning_tokens, "
                "prev_chain_sha256, chain_sha256, req_blob, resp_blob FROM model_requests ORDER BY seq"
            ).fetchall()
            assert len(rows) == 3
            prev_h = "0" * 64
            for row in rows:
                seq, r_idx, status, in_t, ca_t, out_t, reas_t, p_sha, c_sha, req_b, resp_b = row
                assert status == 200
                assert in_t == 1200 and ca_t == 900 and out_t == 80 and reas_t is None
                assert p_sha == prev_h and len(c_sha) == 64 and c_sha != prev_h
                prev_h = c_sha
                # Real credentials never stored in audited request bytes
                assert b"fake-secret-token" not in zlib.decompress(req_b)
                assert b"response.completed" in zlib.decompress(resp_b)

            # Verify forged encrypted_content is rejected by gateway
            with pytest.raises(PolicyDriverError):
                driver.run_round(
                    round_idx=2,
                    system_prompt="System instructions",
                    user_prompt=json.dumps({"round": 2, "latest_observation": {"test_directive": "forge_encrypted"}}),
                )
        finally:
            driver.close()
    finally:
        upstream.close()


# ---------------------------------------------------------------------------
# 3. Synchronized Atomic Rollback on 8 GiB Process-Tree RSS Guard OOM
# ---------------------------------------------------------------------------


def test_atomic_workspace_and_session_rollback_on_rss_guard_oom(isolated_run_env: tuple[Path, RunDB]) -> None:
    run_dir, db = isolated_run_env
    mock_bin = _make_mock_codex_binary(run_dir / "runtime/mock_codex")
    upstream = FakeUpstreamSSEServer()
    try:
        cfg = RunConfig(task="deposit_coin", model="gpt-6.2-astra", single_run_memory=True).validated()
        # Use 48 MiB RSS cap in test so the 96 MiB allocation triggers the exact RSS guard quickly
        driver = CodexCLIDriver(
            cfg, run_dir, db, codex_binary=mock_bin,
            upstream_transport=upstream.transport, auth_loader=lambda: ("tok", None),
            rss_limit_bytes=48 * 1024 * 1024,
        )
        try:
            # Round 0 establishes legitimate /work, /memory, and session state
            driver.run_round(
                round_idx=0,
                system_prompt="Sys",
                user_prompt=json.dumps({"round": 0, "latest_observation": {"test_directive": "write_on_round0"}}),
            )
            assert (run_dir / "public/work/round0_kept.txt").read_text() == "clean_round0_artifact"
            assert (run_dir / "public/memory/round0_note.md").read_text() == "clean_round0_memory"

            # Round 1 Attempt 1 writes `/work/oom_cheat.txt`, corrupts `round0_kept.txt`, writes `/memory/oom_leak.md`,
            # writes `oom_corrupt.jsonl` into `private-cli-home`, and triggers RSS guard OOM!
            # Attempt 2 sees NOTICE, skips OOM, and succeeds cleanly.
            res1 = driver.run_round(
                round_idx=1,
                system_prompt="Sys",
                user_prompt=json.dumps({"round": 1, "latest_observation": {"test_directive": "write_then_oom"}}),
            )
            assert validate_turn_output(res1.output) == (True, None)
            # OOM attempt MUST NOT get free time credit!
            assert res1.credited_wait_s == 0.0
            assert res1.model_own_s == pytest.approx(res1.reply_wait_s, abs=1e-6)
            assert res1.model_own_s > 0.04

            # Verify /work, /memory, and private-cli-home were ALL rolled back before Attempt 2!
            assert not (run_dir / "public/work/oom_cheat.txt").exists()
            assert (run_dir / "public/work/round0_kept.txt").read_text() == "clean_round0_artifact"
            assert not (run_dir / "public/memory/oom_leak.md").exists()
            assert (run_dir / "public/memory/round0_note.md").read_text() == "clean_round0_memory"
            assert not (run_dir / "private-cli-home/oom_corrupt.jsonl").exists()
        finally:
            driver.close()
    finally:
        upstream.close()


# ---------------------------------------------------------------------------
# 4. Monotonic Timing: Capacity 429/503/Disconnect Backoff vs Model-Own Errors
# ---------------------------------------------------------------------------


def test_monotonic_accounting_capacity_exempt_vs_model_own_errors(isolated_run_env: tuple[Path, RunDB]) -> None:
    run_dir, db = isolated_run_env
    clock = FakeClock()
    mock_bin = _make_mock_codex_binary(run_dir / "runtime/mock_codex")
    upstream = FakeUpstreamSSEServer(clock=clock)
    try:
        # Attempt 1: HTTP 429 (takes 0.4s + backoff 2.0s -> 2.4s credited, /work rolled back)
        # Attempt 2: SSE "at capacity" (takes 0.6s + backoff 4.0s -> 4.6s credited, /work rolled back)
        # Attempt 3: Pre-first-byte disconnect (takes 0.2s + backoff 8.0s -> 8.2s credited, /work rolled back)
        # Attempt 4: Succeeds (takes 1.5s -> charged to model_own_s!)
        upstream.scripted.extend([
            {"kind": "429", "advance_s": 0.4},
            {"kind": "sse_at_capacity", "advance_s": 0.6},
            {"kind": "disconnect_before_headers", "advance_s": 0.2},
            {"kind": "ok", "advance_s": 1.5},
        ])
        cfg = RunConfig(task="deposit_coin", model="gpt-6.2-astra", single_run_memory=False).validated()
        driver = CodexCLIDriver(
            cfg, run_dir, db, codex_binary=mock_bin,
            upstream_transport=upstream.transport, auth_loader=lambda: ("tok", None),
            backoff_delays_s=(2.0, 4.0, 8.0, 16.0), max_requests_per_round=2,
            mono=clock, sleep_fn=clock.sleep,
        )
        try:
            r0 = driver.run_round(
                round_idx=0,
                system_prompt="Sys",
                user_prompt=json.dumps({"round": 0, "latest_observation": {"test_directive": "write_before_upstream"}}),
            )
            assert validate_turn_output(r0.output) == (True, None)
            assert clock.sleeps == [2.0, 4.0, 8.0]
            assert r0.credited_wait_s == pytest.approx(0.4 + 2.0 + 0.6 + 4.0 + 0.2 + 8.0, abs=1e-6)
            assert r0.model_own_s == pytest.approx(1.5, abs=1e-6)
            assert r0.reply_wait_s == pytest.approx(16.7, abs=1e-6)

            # Next: Model thinks for 3.2s and returns malformed JSON -> 0.0 credited, 3.2s charged to model_own_s!
            upstream.scripted.append({"kind": "ok", "advance_s": 3.2, "reply_text": "not valid json at all"})
            r_bad_json = driver.run_round(
                round_idx=1,
                system_prompt="Sys",
                user_prompt=json.dumps({"round": 1, "latest_observation": {}}),
            )
            assert r_bad_json.output.get("error") == "reply_not_valid_json"
            assert r_bad_json.credited_wait_s == 0.0
            assert r_bad_json.model_own_s == pytest.approx(3.2, abs=1e-6)

            # Next: Model exceeds max_requests_per_round=2 (requests 3 steps, spending 1.1s + 1.3s = 2.4s)
            # -> workspace rolled back, NO backoff sleep, 0.0 credited, full 2.4s charged to model_own_s!
            shutil.rmtree(run_dir / "public/work", ignore_errors=True)
            (run_dir / "public/work").mkdir(parents=True)
            upstream.scripted.extend([
                {"kind": "ok", "advance_s": 1.1},
                {"kind": "ok", "advance_s": 1.3},
            ])
            r_exhausted = driver.run_round(
                round_idx=2,
                system_prompt="Sys",
                user_prompt=json.dumps({"round": 2, "latest_observation": {"num_requests": 3, "test_directive": "write_before_upstream"}}),
            )
            assert r_exhausted.output.get("error") == "session_budget_exhausted"
            assert r_exhausted.credited_wait_s == 0.0
            assert r_exhausted.model_own_s == pytest.approx(2.4, abs=1e-6)
            assert not (run_dir / "public/work/transient_dirty.txt").exists()
        finally:
            driver.close()
    finally:
        upstream.close()


# ---------------------------------------------------------------------------
# 5. LocalHTTPDriver End-to-End Closed Loop & Factory Verification
# ---------------------------------------------------------------------------


def test_local_http_driver_end_to_end_and_factory(isolated_run_env: tuple[Path, RunDB]) -> None:
    run_dir, db = isolated_run_env

    # Non-loopback URL must be rejected
    bad_cfg = RunConfig(task="deposit_coin", policy_kind="local_http", model="qwen-27b-local", local_endpoint="https://example.com/v1")
    with pytest.raises(ValueError, match="loopback"):
        create_policy_driver(bad_cfg, run_dir, db)

    clock = FakeClock()
    captured_reqs: list[dict[str, Any]] = []
    call_idx = {"n": 0}

    class LocalVLMHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", "0"))
            req_json = json.loads(self.rfile.read(size))
            captured_reqs.append(req_json)
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                clock.advance(0.5)
                err = b'{"error":{"message":"local queue full"}}'
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            clock.advance(1.2)
            body = json.dumps({
                "id": "chatcmpl-local",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(_valid_reply_dict("observe"))}}],
                "usage": {"prompt_tokens": 512, "completion_tokens": 64},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), LocalVLMHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        img_a = run_dir / "cam_head.png"
        img_b = run_dir / "cam_wrist.png"
        write_atomic(img_a, TINY_PNG)
        write_atomic(img_b, TINY_PNG_2)

        cfg = RunConfig(
            task="deposit_coin",
            policy_kind="local_http",
            model="qwen2.5-vl-27b",
            local_endpoint=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            single_run_memory=True,
        ).validated()

        via_factory = create_policy_driver(cfg, run_dir, db)
        assert isinstance(via_factory, LocalHTTPDriver)
        via_factory.close()

        driver = LocalHTTPDriver(cfg, run_dir, db, backoff_delays_s=(3.0,), mono=clock, sleep_fn=clock.sleep)
        try:
            r0 = driver.run_round(
                round_idx=0,
                system_prompt="Local VLM system",
                user_prompt='{"round":0}',
                image_paths=[img_a, img_b],
            )
            assert validate_turn_output(r0.output) == (True, None)
            assert r0.credited_wait_s == pytest.approx(0.5 + 3.0, abs=1e-6)
            assert r0.model_own_s == pytest.approx(1.2, abs=1e-6)
            assert r0.usage == {"input_tokens": 512, "cached_tokens": None, "output_tokens": 64, "reasoning_tokens": None}
            assert driver.has_active_conversation() is True

            # Check response_format JSON Schema and multi-image base64 in request
            sent = captured_reqs[-1]
            assert sent["response_format"]["type"] == "json_schema"
            assert sent["response_format"]["json_schema"]["strict"] is True
            user_parts = sent["messages"][1]["content"]
            img_urls = [p["image_url"]["url"] for p in user_parts if p["type"] == "image_url"]
            assert len(img_urls) == 2 and all(u.startswith("data:image/png;base64,") for u in img_urls)

            # Round 1 continues conversation memory
            r1 = driver.run_round(round_idx=1, system_prompt="Local VLM system", user_prompt='{"round":1}')
            assert r1.conversation_continued is True
            assert len(captured_reqs[-1]["messages"]) == 4  # system, user0, assistant0, user1

            summary = db.token_summary()
            assert summary["single_requests"] == 3  # one 429 + two 200s
            assert summary["input_tokens"] == 1024
            assert summary["cached_tokens"] is None
            assert summary["output_tokens"] == 128
        finally:
            driver.close()
    finally:
        srv.shutdown()
        srv.server_close()
