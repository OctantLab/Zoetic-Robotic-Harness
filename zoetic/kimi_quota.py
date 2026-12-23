"""Shared subscription gate. Only a pending request is ever used to probe recovery."""

import json, fcntl, contextlib, datetime, time, subprocess
from pathlib import Path
from .storage import write_json_atomic, DATA_MOUNT, verify_test_storage
from . import network_timing as network

D = DATA_MOUNT / "work/zrh-kimi-subscription"
BIN = Path.home() / ".kimi-code/bin/kimi"
HOME = BIN.parents[1]
STATE = D / "quota.json"


@contextlib.contextmanager
def lock(name):
    with (D / (name + ".lock")).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else dict(until=0)


def log(path, **data):
    with path.open("a") as f:
        f.write(
            json.dumps(
                dict(
                    time=time.time(),
                    iso=datetime.datetime.now().astimezone().isoformat(),
                    **data,
                )
            )
            + "\n"
        )


def auth():
    paths = list((HOME / "credentials").glob("kimi-code-env-*.json"))
    if len(paths) != 1:
        raise RuntimeError("single_kimi_subscription_required")
    AUTH = paths[0]
    c = json.loads(AUTH.read_text())
    if c["expires_at"] < time.time() + 120:
        # Official CLI manages its own OAuth rotation. Do not copy/store credentials.
        msg = b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1,"clientCapabilities":{}}}\n'
        with subprocess.Popen(
            [BIN, "acp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=D,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(HOME.parent),
                "LANG": "C.UTF-8",
                "KIMI_CODE_HOME": str(HOME),
            },
        ) as p:
            p.stdin.write(msg)
            p.stdin.flush()
            try:
                import select

                if select.select([p.stdout], [], [], 30)[0]:
                    p.stdout.readline()
                time.sleep(1)
                p.stdin.close()
                p.wait(8)
            except Exception:
                p.kill()
                p.wait()
        c = json.loads(AUTH.read_text())
    if c["expires_at"] < time.time() + 10:
        raise RuntimeError("subscription_refresh_required")
    return "Bearer " + c["access_token"]


def limits(token):
    con = network.acquire("api.kimi.ai", ipv4=True)
    con.sock.settimeout(20)
    try:
        con.request("GET", "/coding/v1/usages", headers={"Authorization": token})
        res = con.getresponse()
        if res.status != 200:
            raise RuntimeError("usage_http_" + str(res.status))
        d = json.loads(res.read())
    finally:
        con.close()
    wallet = d.get("booster_wallet", d.get("boosterWallet")) or {}
    if wallet.get("status") != "STATUS_DISABLED":
        raise RuntimeError("check_extra_usage")
    return {
        k: dict(used_ratio=float(v["used_ratio"]), reset_time=v.get("reset_time"))
        for k, v in d["usages"].items()
        if v and "used_ratio" in v
    }


def reset(row):
    try:
        return datetime.datetime.fromisoformat(
            row["reset_time"].replace("Z", "+00:00")
        ).timestamp()
    except Exception:
        return 0


def deadline(rows, body="", retry="", now=None):
    now = time.time() if now is None else now
    s = body.lower()
    hit = {k: v for k, v in rows.items() if v["used_ratio"] >= 1 and reset(v) > now}
    if hit:
        return max(reset(v) for v in hit.values()) + 20, ",".join(hit)
    if not body:
        return 0, ""
    if "concurrent" in s or "concurrency" in s or "requests per" in s:
        return 0, ""
    if "month" in s or "月" in s:
        k = "limit_month"
    elif "week" in s or "7d" in s or "周" in s:
        k = "limit_7d"
    elif any(
        w in s
        for w in [
            "quota",
            "usage limit",
            "5h",
            "5-hour",
            "5 hour",
            "小时",
            "额度",
            "usage_limit",
            "insufficient balance",
        ]
    ):
        k = "limit_5h"
    else:
        return 0, ""
    at = max([reset(v) for key, v in rows.items() if key.startswith(k)] + [0])
    if str(retry).isdigit():
        at = max(at, now + int(retry))
    return (at if at > now else now + 18000) + 20, k


def check(token, body="", retry=""):
    with lock("state"):
        q = state()
        if not body and time.time() - q.get("checked", 0) < 60 and not q.get("probe"):
            return q
        rows = limits(token)
        until, reason = deadline(rows, body, retry)
        if q["until"] > until and q["until"] > time.time():
            return q
        q = dict(
            until=until,
            reason=reason,
            checked=time.time(),
            probe=bool(until) or bool(q.get("probe")),
            tight=any(v["used_ratio"] > 0.92 for v in rows.values()),
            usage=rows,
        )
        write_json_atomic(STATE, q)
        log(D / "subscription.jsonl", **q)
        return q


def success():
    with lock("state"):
        q = state()
        if q.get("probe") and q["until"] <= time.time():
            q.update(probe=False, until=0)
            write_json_atomic(STATE, q)


@contextlib.contextmanager
def slot():
    while True:
        q = state()
        if q["until"] > time.time():
            yield False
            return
        limit = (
            1
            if q.get("probe") or q.get("tight")
            else min(4, max(1, int((D / "parallel").read_text())))
        )
        for idx in range(limit):
            with (D / f"inflight-{idx}.lock").open("a") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield True
                return
        t = time.monotonic()
        time.sleep(0.15)
        network.credit("local_slot", t)


class Gate:
    def __init__(self, runtime):
        self.runtime = runtime
        verify_test_storage()
        D.mkdir(exist_ok=True, parents=True)
        with lock("state"):
            if not (D / "parallel").exists():
                (D / "parallel").write_text("3")

    def pause(self, q):
        if q["until"] <= time.time():
            return
        t = time.monotonic()
        a = time.time()
        log(
            self.runtime / "quota-wait.jsonl",
            event="begin",
            start=a,
            reason=q["reason"],
            until=q["until"],
        )
        while q["until"] > time.time():
            time.sleep(max(0.01, min(15, q["until"] - time.time())))
            q = state()
        dur = time.monotonic() - t
        network.credit("quota", t)
        log(self.runtime / "quota-wait.jsonl", event="end", start=a, duration=dur)

    @contextlib.contextmanager
    def grant(self):
        failures = 0
        while True:
            self.pause(state())
            with slot() as ok:
                if not ok or state()["until"] > time.time():
                    continue
                try:
                    with lock("oauth"):
                        token = auth()
                    if check(token)["until"] > time.time():
                        continue
                except Exception as e:
                    log(
                        D / "subscription.jsonl",
                        error=str(e)[:100]
                        if isinstance(e, RuntimeError)
                        else type(e).__name__,
                    )
                    failures += 1
                    if failures >= 3 or isinstance(e, RuntimeError):
                        raise
                else:
                    yield token
                    return
            t = time.monotonic()
            time.sleep(5)
            network.credit("subscription_backoff", t)
