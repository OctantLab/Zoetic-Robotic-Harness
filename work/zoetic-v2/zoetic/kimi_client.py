# Appended to the sandbox relay source by kimi_driver.
import sys, os, pathlib, subprocess, threading, resource, socket, json
from http.server import HTTPServer


def mcp():
    for line in sys.stdin:
        msg = json.loads(line)
        if "id" not in msg:
            continue
        method = msg["method"]
        body = {}
        if method == "initialize":
            body = dict(
                protocolVersion=msg["params"]["protocolVersion"],
                capabilities={"tools": {}},
                serverInfo=dict(name="sandbox", version="1"),
            )
        elif method == "tools/list":
            body = {
                "tools": [
                    dict(
                        name=n,
                        description=des,
                        inputSchema={
                            "type": "object",
                            "properties": {k: {"type": "string"}},
                            "required": [k],
                            "additionalProperties": False,
                        },
                    )
                    for n, k, des in [
                        (
                            "shell",
                            "command",
                            "Execute a shell command in the isolated public workspace. Python is available.",
                        ),
                        (
                            "view_image",
                            "path",
                            "View a PNG or JPEG from the isolated public workspace.",
                        ),
                    ]
                ]
            }
        elif method == "tools/call":
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.connect("/command.sock")
                s.sendall(json.dumps(msg["params"]).encode() + b"\n")
                body = json.loads(s.makefile("rb").readline())
        print(json.dumps(dict(jsonrpc="2.0", id=msg["id"], result=body)), flush=True)


def main():
    if sys.argv[1:] == ["mcp"]:
        return mcp()
    assert not pathlib.Path("/home").exists() and all(
        name == "lo" for _, name in socket.if_nameindex()
    )
    resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024**2, 512 * 1024**2))
    job = json.loads(pathlib.Path("job.json").read_text())
    srv = HTTPServer(("127.0.0.1", 0), Relay)  # noqa: F821 - supplied by the isolated relay
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    home = pathlib.Path("/session/isolated-kimi")
    (home / "agents").mkdir(parents=True, exist_ok=True)
    (home / "empty").mkdir(exist_ok=True)
    os.environ.update(KIMI_CODE_HOME=str(home), KIMI_CODE_WATCH="false")
    if (home / "config.toml").exists():
        (home / "config.toml").unlink()
    (home / "config.toml").write_text(f"""default_model="kimi-code/k3.2-flash"
telemetry=false
[providers.zrh]
type="kimi"
base_url="http://127.0.0.1:{srv.server_address[1]}/v1"
api_key="sandbox"
[models."kimi-code/k3.2-flash"]
provider="zrh"
model="k3.2-flash"
max_context_size=1048576
capabilities=["thinking","always_thinking","image_in","tool_use"]
support_efforts=["low","high","max"]
default_effort="high"
[thinking]
enabled=true
effort="high"
[loop_control]
max_attempts_per_step=1
[mcp]
startup_wait_ms=5000
tool_timeout_ms=130000
""")
    (home / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "sandbox": {
                        "command": "/usr/bin/python3",
                        "args": ["-B", "/_sandbox_runner.py", "mcp"],
                        "deferred": False,
                    }
                }
            }
        )
    )
    profile = home / "agents/zoetic.md"
    if not job["resume_thread_id"]:
        profile.write_text(
            '---\nname: zoetic\ndescription: Robotics interface\ntools: ["mcp__sandbox__shell","mcp__sandbox__view_image"]\nsubagents: []\n---\n'
            + job["system_prompt"]
            + "\nJSON output schema:\n"
            + pathlib.Path("output-schema.json").read_text()
        )
    args = [
        "/native-kimi",
        "--skills-dir",
        str(home / "empty"),
        "-m",
        "kimi-code/k3.2-flash",
        "--output-format",
        "stream-json",
    ]
    args += (
        ["-S", job["resume_thread_id"]]
        if job["resume_thread_id"]
        else ["--agent", "zoetic"]
    )
    args += ["-p", job["user_prompt"]]
    with open("cli-events.jsonl", "wb") as out, open("cli-stderr.txt", "wb") as err:
        p = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
    if not p.returncode:
        data = json.loads(
            subprocess.check_output(
                ["/native-kimi", "session", "list", "--limit", "1", "--json"]
            )
        )
        if isinstance(data, dict):
            data = data["sessions"]
        with open("cli-events.jsonl", "a") as f:
            print(
                json.dumps(
                    dict(
                        session_id=data[0].get("id") or data[0].get("sessionId"),
                        type="session",
                    )
                ),
                file=f,
            )
    srv.shutdown()
    srv.server_close()
    return p.returncode


if __name__ == "__main__":
    raise SystemExit(main())
