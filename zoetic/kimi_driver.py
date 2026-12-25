"""M02 Kimi Code native client. Its only tools run in a second, credential-free public_sandbox."""

import base64, http.client, json, os, subprocess, threading, time, socketserver, hashlib, shutil
from pathlib import Path
from . import agent_host as h
from .observation_reads import ObservationReadTrace
from .sandbox import public_sandbox
from .storage import write_atomic
from .kimi_quota import BIN, Gate, D, HOME, log, check, success, state
from . import network_timing as network


class Native(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            m = json.loads(self.rfile.readline(2000000))
            a = m["arguments"]
            cmd, path, py = public_sandbox(self.server.driver.public_dir)
            cmd += [
                "--bind",
                str(self.server.tmp),
                "/tmp",
                "--bind",
                str(self.server.workspace),
                "/workspace",
            ]
            cmd += [
                "--clearenv",
                "--setenv",
                "HOME",
                "/tmp",
                "--setenv",
                "PATH",
                path,
                "--setenv",
                "PYTHONPATH",
                py,
                "--setenv",
                "LANG",
                "C.UTF-8",
                "--setenv",
                "OPENBLAS_NUM_THREADS",
                "1",
                "--chdir",
                "/workspace",
                "--",
            ]
            if m["name"] == "shell":
                cmd += ["/bin/bash", "-c", a["command"]]
            elif m["name"] == "view_image":
                cmd += ["/usr/bin/head", "-c", "5000000", "--", a["path"]]
            else:
                raise ValueError("unknown tool")
            t = ObservationReadTrace(
                self.server.driver.run_dir,
                self.server.idx,
                "native_cli_strace",
                public_prefix="/public/observations",
            )
            try:
                with h.tempfile.TemporaryFile(
                    dir=self.server.driver.runtime_dir
                ) as buffer:
                    with subprocess.Popen(
                        t.wrap(cmd),
                        stdin=subprocess.DEVNULL,
                        stdout=buffer,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    ) as p:
                        start = time.monotonic()
                        while p.poll() is None:
                            if (
                                time.monotonic() - start > 120
                                or h.process_tree_rss_bytes(p.pid)
                                > h.DEFAULT_RSS_LIMIT_BYTES
                                or os.fstat(buffer.fileno()).st_size > 16 * 2**20
                            ):
                                os.killpg(p.pid, 9)
                                p.wait()
                                break
                            time.sleep(0.1)
                    buffer.seek(0)
                    out = buffer.read(5000000)
            finally:
                t.finish()
            if m["name"] == "view_image" and out.startswith(
                (b"\xff\xd8\xff", b"\x89PNG")
            ):
                result = dict(
                    type="image",
                    data=base64.b64encode(out).decode(),
                    mimeType="image/png" if out.startswith(b"\x89") else "image/jpeg",
                )
            else:
                result = dict(
                    type="text",
                    text=f"Exit {p.returncode}\n"
                    + out[:70000].decode(errors="replace"),
                )
            resp = dict(content=[result], isError=p.returncode != 0)
        except Exception as e:
            resp = dict(
                content=[dict(type="text", text=type(e).__name__)], isError=True
            )
        self.wfile.write(json.dumps(resp).encode() + b"\n")


class Gateway:
    request_headers = (
        "user-agent",
        "x-stainless-lang",
        "x-stainless-package-version",
        "x-stainless-os",
        "x-stainless-arch",
        "x-stainless-runtime",
        "x-stainless-runtime-version",
        "x-stainless-retry-count",
        "x-stainless-timeout",
    )
    completed_generation_count = 0

    def __init__(self, driver, idx):
        self.driver = driver
        self.idx = idx
        self.usages = []
        self.request_count = 0
        self.budget_exhausted = False
        self.last_response_completed = False
        self.upstream_transient_failure = None
        self.observed_encrypted_hashes = set()

    def exchange(
        self, method, path, auth_header, body, emit_status, emit_chunk, req_headers=None
    ):
        def deny(reason):
            emit_status(400, "application/json", {})
            emit_chunk(json.dumps({"error": {"message": reason}}).encode())

        if (
            method != "POST"
            or path != "/v1/chat/completions"
            or len(body) > h.MAX_INPUT_BYTES
        ):
            return deny("blocked endpoint")
        data = json.loads(body)
        model = self.driver.config.model
        tools = [t.get("function", {}).get("name") for t in data.get("tools", [])]
        ok = (
            data.get("model") == model == "k3.2-flash"
            and data.get("thinking", {}).get("effort") == "high"
            and data["thinking"]["type"] == "enabled"
            and set(tools) == {"mcp__sandbox__shell", "mcp__sandbox__view_image"}
            and data.get("stream")
            and auth_header == "Bearer sandbox"
        )
        found = False
        images = 0
        for msg in data["messages"]:
            c = msg.get("content")
            if (
                msg["role"] == "user"
                and isinstance(c, str)
                and c in self.driver.attachments
            ):
                found |= c == self.driver.current
                if self.driver.attachments[c]:
                    msg["content"] = [
                        dict(type="text", text=c)
                    ] + self.driver.attachments[c]
            if isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if part["type"] == "image_url":
                        if not part["image_url"]["url"].startswith(
                            ("data:image/png;base64,", "data:image/jpeg;base64,")
                        ):
                            ok = False
                        images += 1
                    elif part["type"] != "text":
                        ok = False
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        ok = ok and found and len(body) <= h.MAX_INPUT_BYTES
        audit = self.driver.runtime_dir / "kimi-wire.jsonl"
        log(
            audit,
            round=self.idx,
            model=model,
            effort=data["thinking"]["effort"],
            tools=tools,
            images=images,
            found=found,
            allowed=ok,
        )
        if not ok:
            return deny("Kimi Flash high and sandbox only")
        if self.request_count >= self.driver.max_requests:
            self.budget_exhausted = True
            return deny("request limit")
        heads = {
            k: v
            for k, v in (req_headers or {}).items()
            if k.lower().startswith(("x-stainless-", "x-msh-"))
            or k.lower() == "user-agent"
        }
        heads.update(
            {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Accept-Encoding": "identity",
                "X-Msh-Device-Id": (HOME / "device_id").read_text().strip(),
            }
        )
        self.last_response_completed = False
        emit_status(200, "text/event-stream", {})
        end = threading.Event()

        def alive():
            while not end.wait(12):
                emit_chunk(b": keep-alive\n\n")

        th = threading.Thread(target=alive, daemon=True)
        th.start()
        try:
            self.request_count += 1
            n = 0
            while True:
                with self.driver.gate.grant() as token:
                    heads["Authorization"] = token
                    start = time.monotonic()
                    code, raw, retry = self.fetch(heads, body)
                    if code == 200:
                        success()
                        break
                    if code in (429, 402, 403):
                        network.credit("subscription_rejection", start)
                        try:
                            q = check(token, raw.decode(errors="replace"), retry)
                        except Exception:
                            from .kimi_quota import (
                                deadline,
                                lock,
                                STATE,
                                write_json_atomic,
                            )

                            with lock("state"):
                                q = state()
                                u, s = deadline(
                                    q.get("usage", {}),
                                    raw.decode(errors="replace"),
                                    retry,
                                )
                                if u:
                                    q.update(until=u, reason=s, probe=True)
                                    write_json_atomic(STATE, q)
                        if q["until"] > time.time():
                            continue
                    if code == 429:
                        write_atomic(D / "parallel", "1")
                    if code not in (429, 503) or n >= 4:
                        raise RuntimeError("subscription request failed")
                network.credit("capacity_rejection", start)
                t = time.monotonic()
                time.sleep(3 * 2**n)
                network.credit("capacity_backoff", t)
                n += 1
        except Exception as e:
            log(
                self.driver.runtime_dir / "issues.jsonl",
                kind=type(e).__name__,
                reason=str(e)[:100]
                if isinstance(e, (RuntimeError, ValueError))
                else "",
            )
            raise
        finally:
            end.set()
            th.join()
        emit_chunk(raw)

    def fetch(self, heads, body):
        db = self.driver.db
        model = self.driver.config.model
        start = time.monotonic()
        rid = db.begin_request(self.idx, "kimi_cli", model, body)
        req = res = None
        status = None
        raw = b""
        usage = h._empty_usage()
        retry = ""
        try:
            req = network.acquire("api.kimi.ai", ipv4=True)
            res = network.send(req, "POST", "/coding/v1/chat/completions", body, heads)
            status = res.status
            retry = res.getheader("retry-after", "")
            buf = bytearray()
            for chunk in network.stream(res):
                buf.extend(chunk)
                if len(buf) > h.MAX_OUTPUT_BYTES:
                    raise ValueError("oversized Kimi response")
            raw = bytes(buf)
            if status != 200:
                return status, raw, retry
            models = set()
            u = {}
            content = []
            complete = False
            for line in raw.splitlines():
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    complete = True
                    break
                ev = json.loads(line[5:])
                if ev.get("model"):
                    models.add(ev["model"])
                if ev.get("usage"):
                    u = ev["usage"]
                for choice in ev.get("choices", []):
                    content.append((choice.get("delta") or {}).get("content") or "")
            log(
                self.driver.runtime_dir / "responses.jsonl",
                round=self.idx,
                models=sorted(models),
                usage=u,
                complete=complete,
            )
            if models != {model}:
                self.model_mismatch = True
            if not complete:
                network.uncertain(start)
            if models != {model} or not complete:
                raise ValueError("response incomplete or model mismatch")
            usage.update(
                input_tokens=u.get("prompt_tokens"),
                cached_tokens=u.get(
                    "cached_tokens",
                    (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                ),
                output_tokens=u.get("completion_tokens"),
                reasoning_tokens=(u.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens"
                ),
            )
            self.usages.append(usage)
            self.last_response_completed = True
            self.completed_generation_count += 1
            write_atomic(self.driver.ws / "final.txt", "".join(content))
            return status, raw, retry
        except (OSError, http.client.HTTPException):
            if req is not None:
                network.uncertain(start)
            raise
        finally:
            if req is not None:
                network.release(req, res)
            db.record_model_request(
                round_idx=self.idx,
                provider="kimi_cli",
                model=model,
                http_status=status,
                duration_s=time.monotonic() - start,
                usage=usage,
                req_bytes=body,
                resp_bytes=raw,
                pending_id=rid,
            )


class Driver(h._SandboxedCLIDriverBase):
    _cli_label = "kimi_cli"

    def __init__(self, config, run_dir, db):
        self._init_sandbox_state(
            config,
            run_dir,
            db,
            cli_binary=BIN,
            rss_limit_bytes=h.DEFAULT_RSS_LIMIT_BYTES,
            backoff_delays_s=h.DEFAULT_BACKOFF_DELAYS_S,
            max_requests=60,
            mono=time.monotonic,
            sleep_fn=time.sleep,
        )
        if (
            hashlib.sha256(BIN.read_bytes()).hexdigest()
            != "2eff4b558cf7dea968f4e86ccb16101bd109d97b93943f90173ff8d2ea2312c4"
        ):
            raise RuntimeError("Kimi CLI changed")
        self.gate = Gate(self.runtime_dir)
        self.attachments = {}
        self._runner_file = self.runtime_dir / "kimi-runner.py"
        write_atomic(
            self._runner_file,
            h._SANDBOX_RUNNER_SOURCE.split("def main():")[0]
            + Path(__file__).with_name("kimi_client.py").read_text(),
        )
        self.command = self.ipc_dir / "command.sock"
        self.server = socketserver.UnixStreamServer(str(self.command), Native)
        self.server.driver = self
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        super().close()

    def _make_gateway(self, round_idx, token):
        self.server.idx = round_idx
        return Gateway(self, round_idx)

    def _build_bwrap_cmd(self, call_ws, sock_path, token):
        self.ws = call_ws
        job = json.loads((call_ws / "job.json").read_text())
        self.current = job["user_prompt"]
        self.attachments[self.current] = [
            dict(
                type="image_url",
                image_url=dict(
                    url="data:image/"
                    + ("png" if name.endswith(".png") else "jpeg")
                    + ";base64,"
                    + base64.b64encode((call_ws / name).read_bytes()).decode()
                ),
            )
            for name in job["image_names"]
        ]
        self.server.tmp = call_ws / "shelltmp"
        self.server.tmp.mkdir()
        self.server.workspace = call_ws / "shell"
        self.server.workspace.mkdir()
        for image in call_ws.glob("image-*"):
            shutil.copyfile(image, self.server.workspace / image.name)
        cmd, path, py = public_sandbox(self.public_dir)
        cmd = cmd[: cmd.index(str(self.public_dir)) - 1]
        return cmd + [
            "--bind",
            str(self.cli_home),
            "/session",
            "--bind",
            str(call_ws),
            "/workspace",
            "--ro-bind",
            str(sock_path),
            "/gateway.sock",
            "--ro-bind",
            str(self.command),
            "/command.sock",
            "--ro-bind",
            str(self._runner_file),
            "/_sandbox_runner.py",
            "--ro-bind",
            str(BIN),
            "/native-kimi",
            "--clearenv",
            "--setenv",
            "HOME",
            "/session",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--chdir",
            "/workspace",
            "--",
            "/usr/bin/python3",
            "-B",
            "/_sandbox_runner.py",
        ]

    @staticmethod
    def _extract_thread_id(events_path):
        if not events_path.is_file():
            return None
        for line in events_path.read_bytes().splitlines():
            ev = json.loads(line)
            if ev.get("type") == "session":
                return ev["session_id"]
