"""M02. Host-only credential setup and one-request Codex CLI smoke test."""

import argparse
import getpass
import json
import os
from pathlib import Path
import stat
import sys
import tempfile

HOST = "api.minimax.io"
MODEL = "MiniMax-M4"
KEY = Path.home() / ".config/zrh/minimax.key"


def _validate(value):
    if (
        not value
        or len(value) > 4096
        or not value.isascii()
        or not value.isprintable()
        or any(c.isspace() for c in value)
    ):
        raise ValueError("Invalid key format")
    return value


def save_key():
    if not sys.stdin.isatty():
        raise SystemExit("请在本机交互终端输入密钥。")
    KEY.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = KEY.parent.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise SystemExit("密钥目录权限异常。")
    key = _validate(getpass.getpass("MiniMax international API key (hidden): ").strip())
    with tempfile.NamedTemporaryFile(mode="w", dir=KEY.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(key + "\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp, KEY)
        finally:
            temp.unlink(missing_ok=True)
    print("已保存本机密钥，权限 0600。")


def load_key():
    fd = os.open(KEY, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.getuid()
            or st.st_mode & 0o077
            or st.st_size > 4097
        ):
            raise PermissionError("unsafe MiniMax key file")
        return _validate(f.read(4098).decode("ascii").strip()), None


def _fixture(method, path, body, auth, headers=None):
    payload = json.loads(body)
    assert (
        method == "POST" and path.endswith("/responses") and payload["model"] == MODEL
    )
    assert payload["reasoning"]["effort"] == "high" and payload["stream"]
    text = '{"ok":true}'
    msg = dict(
        id="msg_smoke",
        type="message",
        role="assistant",
        status="completed",
        content=[dict(type="output_text", text=text, annotations=[])],
    )
    base = dict(id="resp_smoke", object="response", model=MODEL, created_at=1)
    events = [
        (
            "response.created",
            dict(response=dict(base, status="in_progress", output=[])),
        ),
        (
            "response.output_item.added",
            dict(output_index=0, item=dict(msg, status="in_progress", content=[])),
        ),
        (
            "response.output_text.delta",
            dict(output_index=0, item_id=msg["id"], content_index=0, delta=text),
        ),
        ("response.output_item.done", dict(output_index=0, item=msg)),
        (
            "response.completed",
            dict(
                response=dict(
                    base,
                    status="completed",
                    output=[msg],
                    usage=dict(input_tokens=10, output_tokens=4, total_tokens=14),
                )
            ),
        ),
    ]
    chunks = [
        (
            "event: "
            + name
            + "\ndata: "
            + json.dumps(dict(data, type=name, sequence_number=i))
            + "\n\n"
        ).encode()
        for i, (name, data) in enumerate(events)
    ]
    return 200, "text/event-stream", chunks, {}


def smoke(offline, loader=load_key):
    from .agent_host import CodexCLIDriver
    from .protocol import RunConfig
    from .storage import allocate_run_dir, RunDB

    if not offline:
        loader()
    cfg = RunConfig(
        "stack_blocks", mode="smoke", model=MODEL, single_run_memory=False
    ).validated()
    _, root = allocate_run_dir("minimax_m4", "offline" if offline else "smoke")
    print("M13", root, flush=True)
    db = RunDB(root / "run.db")
    driver = None
    try:
        driver = CodexCLIDriver(
            cfg,
            root,
            db,
            max_requests_per_round=1,
            backoff_delays_s=(),
            auth_loader=(lambda: ("offline", None)) if offline else loader,
            upstream_transport=_fixture if offline else None,
        )
        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        result = driver.run_round(
            round_idx=0,
            system_prompt="No tool calls. Respond with JSON only.",
            user_prompt='Reply exactly {"ok":true}',
            output_schema=schema,
        )
        if json.loads(result.raw_text) != {"ok": True}:
            raise RuntimeError("unexpected result")
        from .storage import write_json_atomic

        write_json_atomic(
            root / "smoke.json",
            {
                "mode": "fixture" if offline else "live",
                "model": MODEL,
                "provider": "minimax",
                "effort": "high",
                "ok": True,
                "model_own_s": result.model_own_s,
                "reply_wait_s": result.reply_wait_s,
                "credited_wait_s": result.credited_wait_s,
                "usage": result.usage,
            },
        )
        print(
            "OFFLINE fixture" if offline else "LIVE",
            MODEL,
            "high OK",
            result.usage if hasattr(result, "usage") else "",
        )
    finally:
        if driver:
            driver.close()
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save international key via secure terminal input",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--test", action="store_true", help="Send one short live Responses request"
    )
    group.add_argument(
        "--offline",
        action="store_true",
        help="Run native Codex against an offline fixture",
    )
    args = parser.parse_args()
    if args.save:
        save_key()
    if args.test or args.offline:
        smoke(args.offline)
    elif not args.save:
        parser.print_help()


if __name__ == "__main__":
    main()
