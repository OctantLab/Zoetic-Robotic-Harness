"""M14 host-only review of atomically published M11 egg audit findings."""
import argparse
import io
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
from zipfile import BadZipFile, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zoetic-v2"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robodojo_generic"))
from zoetic.agent_host import CodexCLIDriver, RunConfig
from zoetic.storage import DATA_MOUNT, IPC_ROOT, RunDB, verify_test_storage, write_json_atomic

MODEL = "gpt-6.2-astra"
ROOT = DATA_MOUNT / "work/egg-anomaly-reviews"
TOKEN = re.compile(r"[\w:.+-]{1,128}")
LABELS = {"id", "kind", "egg", "action_id", "actor", "source", "channel"}
MEASURES = {"step", "source_step", "delivery_step", "first_step", "peak_step", "last_step",
            "distance_m", "separation_m", "penetration_m", "peak_force_N", "normal_force_N", "impulse_Ns",
            "duration_s", "speed_m_s", "position_m", "displacement_m", "stable", "stable_steps"}
GROUPS = {"geometry", "first", "peak", "stability"}
MAX_FILE = 16 * 1024 * 1024
MAX_PACKET = 20 * 1024
MAX_BATCH = 24


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def minimal(row):
    if not isinstance(row, dict):
        raise ValueError("finding must be an object")
    out = {}
    for key in LABELS & row.keys():
        val = row[key]
        if val is None or (type(val) is int and abs(val) < 2**63):
            out[key] = val
        elif isinstance(val, str) and TOKEN.fullmatch(val):
            out[key] = val
        else:
            raise ValueError(f"invalid {key}")
    for key in MEASURES & row.keys():
        val = row[key]
        seq = val if isinstance(val, list) else [val]
        if len(seq) > 4 or not all(x is None or (isinstance(x, (int, float)) and math.isfinite(x)) for x in seq):
            raise ValueError(f"invalid measurement {key}")
        out[key] = val
    for key in GROUPS & row.keys():
        val = row[key]
        if isinstance(val, dict):
            out[key] = minimal({k: v for k, v in val.items() if k in LABELS | MEASURES})
    if "trace" in row:
        trace = row["trace"]
        step = out.get("source_step")
        if type(step) is not int or not isinstance(trace, list) or len(trace) > 7:
            raise ValueError("invalid native impulse window")
        values = []
        for sample in trace:
            if not isinstance(sample, dict) or type(sample.get("source_step")) is not int or abs(sample["source_step"] - step) > 3:
                raise ValueError("trace outside seven-step window")
            value = {"source_step": sample["source_step"]}
            for field in ("impulse_Ns", "separation_m"):
                n = sample.get(field)
                if n is not None and (type(n) not in (float, int) or not math.isfinite(n)):
                    raise ValueError("invalid trace measurement")
                value[field] = n
            values.append(value)
        if len({v["source_step"] for v in values}) != len(values):
            raise ValueError("repeated trace source step")
        out["trace"] = sorted(values, key=lambda v: v["source_step"])
    return out


def read_findings(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("audit exceeds 16 MiB")
    rows = json.loads(raw)["findings"]
    if not isinstance(rows, list):
        raise ValueError("findings must be an array")
    by_id = {}
    for raw_row in rows:
        row = minimal(raw_row)
        if not all(isinstance(row.get(k), str) and row[k] for k in ("id", "kind")):
            raise ValueError("id and kind must be nonempty strings")
        if row["id"] in by_id and row != by_id[row["id"]]:
            raise ValueError("conflicting finding ID in publication")
        by_id[row["id"]] = row
    return by_id


def schema(ids):
    return {"type": "object", "additionalProperties": False, "required": ["reviews"],
            "properties": {"reviews": {"type": "array", "items": {"type": "object",
              "additionalProperties": False, "required": ["id", "opinion"],
              "properties": {"id": {"type": "string", "enum": ids}, "opinion": {"type": "string"}}}}}}


def validate(output, ids):
    reviews = output["reviews"]
    if not isinstance(reviews, list) or len(reviews) != len(ids) or {r["id"] for r in reviews} != set(ids):
        raise ValueError("review IDs do not match the input exactly")
    for review in reviews:
        if set(review) != {"id", "opinion"} or not isinstance(review["opinion"], str) or not re.search(r"[一-鿿]", review["opinion"]) or len(review["opinion"]) > 1600:
            raise ValueError("expected a bounded Chinese review")
    return reviews


def _reference_image(run, key, row):
    from PIL import Image
    from motion_chunks import open_frame
    rel = Path(row["paths"][key])
    path = run / rel
    if rel.is_absolute() or not rel.parts or rel.parts[0] != "motion-frames" or path.resolve() != path or ".." in rel.parts:
        raise ValueError("untrusted frame reference")
    if path.parent.suffix == ".zip":
        with ZipFile(path.parent) as z:
            size = z.getinfo(path.name).file_size
    else:
        size = path.stat().st_size
    if size > 4 * 1024 * 1024:
        raise ValueError("source image exceeds size limit")
    expected = row.get("frame_hashes", {}).get(key)
    rgb_hash = row.get("rgb_sha256", {}).get(key)
    if not expected and not rgb_hash:
        raise ValueError("image digest unavailable")
    with open_frame(path, expected) as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) != size or (expected and hashlib.sha256(raw).hexdigest() != expected):
        raise ValueError("encoded image digest or size mismatch")
    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > 2048 * 1536:
            raise ValueError("image pixel limit exceeded")
        rgb = image.convert("RGB")
    dimensions = row.get("sizes", {}).get(key)
    if dimensions is not None:
        w, h = dimensions
        if rgb.size == (w, h + 56):
            # motion_chunks hashes the source sensor plane before adding the time bar.
            rgb = rgb.crop((0, 0, w, h))
        elif rgb.size != (w, h):
            raise ValueError("sensor dimensions do not match the frame")
    if rgb_hash and hashlib.sha256(rgb.tobytes()).hexdigest() != rgb_hash:
        raise ValueError("decoded image digest mismatch")
    rgb.thumbnail((310, 228))
    return rgb


def attach_references(run, directory, packet):
    from PIL import Image, ImageDraw
    source = run / "motion-timeline.jsonl"
    wanted = [(r, next((r[k] for k in ("source_step", "last_step", "step", "delivery_step")
                         if type(r.get(k)) is int), None)) for r in packet]
    best = {}
    reason = "motion timeline unavailable"
    if source.is_file() and source.resolve() == source and source.stat().st_size <= 32 * 1024 * 1024:
        reason = "no confirmed frame within 0.5 simulation seconds"
        with source.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n") or len(line) > 65536:
                    continue
                try:
                    frame = json.loads(line)
                    t = float(frame["simulation_seconds"])
                    if not math.isfinite(t):
                        continue
                    for item, step in wanted:
                        if step is None or (item.get("action_id") and item["action_id"] != frame.get("action_id")):
                            continue
                        offset = t - step * .004
                        previous = best.get(item["id"])
                        if abs(offset) <= .5 and (previous is None or abs(offset) < abs(previous[0])):
                            best[item["id"]] = offset, frame
                except (TypeError, ValueError, KeyError):
                    continue
    elif source.exists():
        reason = "timeline exceeds size limit or is not a regular published path"
    panels, index = [], {}
    for item, _ in wanted:
        refs = []
        item["visual_reference"] = refs
        if item["id"] not in best:
            refs.append({"missing_reason": reason})
            continue
        offset, frame = best[item["id"]]
        actor = str(item.get("actor") or "")
        if actor.startswith("robot0."):
            cameras = ("head", "left_wrist")
        elif actor.startswith("robot1."):
            cameras = ("head", "right_wrist")
        else:
            cameras = ("head",)
        for camera in cameras:
            t = float(frame["simulation_seconds"])
            ref = {"camera": camera, "simulation_seconds": t,
                   "frame_step_estimate": round(t / .004),
                   "delta_simulation_seconds": round(offset, 8)}
            key = str(frame.get("paths", {}).get(camera)), camera
            if key in index:
                ref["panel"] = index[key]
            elif len(panels) >= 6:
                ref["missing_reason"] = "six-panel attachment limit"
            else:
                try:
                    image = _reference_image(run, camera, frame)
                    ref["panel"] = index[key] = len(panels) + 1
                    panels.append((image, camera, float(frame["simulation_seconds"])))
                except (OSError, TypeError, ValueError, KeyError, BadZipFile):
                    ref["missing_reason"] = "frame missing, oversized, or digest invalid"
            refs.append(ref)
    if not panels:
        return []
    cols = min(3, len(panels))
    sheet = Image.new("RGB", (320 * cols, 255 * math.ceil(len(panels) / cols)), "#ffffff")
    draw = ImageDraw.Draw(sheet)
    for i, (im, camera, t) in enumerate(panels):
        x, y = (i % cols) * 320, (i // cols) * 255
        sheet.paste(im, (x + 5, y + 4))
        draw.text((x + 5, y + 234), f"{i+1}. {camera}   sim {t:.3f} s", fill="#171717")
    dest = directory / "reference.jpg"
    sheet.save(dest, quality=75)
    if dest.stat().st_size > 256 * 1024:
        sheet.thumbnail((640, 360))
        sheet.save(dest, quality=65)
    return [dest]


def native_review(run, directory, packet):
    db = RunDB(directory / "requests.sqlite")
    driver = None
    try:
        driver = CodexCLIDriver(RunConfig(task="egg_anomaly_review", single_run_memory=False,
                                         model=MODEL), directory, db)
        package_path = driver.public_dir / "task/findings.json"
        evidence = [dict(row) for row in packet]
        image_paths = attach_references(run, directory, evidence)
        if len(encoded(evidence)) > 32 * 1024:
            raise ValueError("enriched review packet exceeds 32 KiB")
        write_json_atomic(package_path, evidence)
        # Exercise this driver's mount command before opening a gateway or calling the CLI.
        sentinel = directory / "private-probe"
        sentinel.touch(mode=0o600)
        cmd = driver._build_bwrap_cmd(driver.work_dir, sentinel, "preflight")
        split = cmd.index("--")
        script = ("import json,os,sys;"
                  "assert all(not os.path.exists(p) for p in sys.argv[1:]);"
                  "assert sorted(os.listdir('/task'))==['findings.json'];"
                  "assert not os.listdir('/observations') and not os.listdir('/robot');"
                  "assert all(not os.listdir(p) for p in ('/work','/memory','/codexhome'));"
                  "print('verified')")
        probe = subprocess.run(cmd[:split + 1] + ["/usr/bin/python3", "-c", script, str(run),
                               str(sentinel), str(Path.home() / ".codex"), "/actions", "/score"],
                               capture_output=True, text=True, check=True)
        write_json_atomic(directory / "isolation.json", {"probe": probe.stdout.strip(), "packet_sha256": digest(evidence),
                          "model": MODEL, "effort": "high", "single_run_memory": False,
                          "source_run_mounted": False, "controls_mounted": False,
                          "private_home": str(driver.cli_home), "binary": str(driver.codex_binary)})
        turn = driver.run_round(round_idx=0,
            system_prompt="你是宿主侧鸡蛋接触异常复核员。仅依据给出的观测数据，用中文简评证据、缺测和不确定性。每条只引用其自身 ID。没有动作权限。",
            user_prompt="请用原生 shell 工具执行 cat /task/findings.json 读取证据包。normal_force_N 是独立 GPU 张量未经阈值校准的法向载荷读数。trace 为同一物理来源通道的逐步冲量，null 表示缺测。附图如有，仅作视觉参考；参考与异常步有时间差，不能据图确认同一步测量。为每个 ID 写一条简短中文意见。",
            image_paths=image_paths, output_schema=schema([row["id"] for row in packet]))
        reviews = validate(json.loads(turn.raw_text), [r["id"] for r in packet])
        write_json_atomic(directory / "review.json", {"reviews": reviews, "usage": turn.usage,
                          "attachments": [{"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in image_paths],
                          "trace_samples": {r["id"]: len(r.get("trace", ())) for r in evidence},
                          "elapsed_s": turn.reply_wait_s, "model": MODEL, "reasoning_effort": "high"})
    finally:
        if driver:
            driver.close()
        db.close()


def consume(run, root, audit, reviewer=native_review):
    findings = read_findings(audit)
    if not findings:
        return 0
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    IPC_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = IPC_ROOT / ("egg-" + digest(str(root))[:24] + ".lock")
    ledger = root / "ledger.json"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        seen = json.loads(ledger.read_text()) if ledger.exists() else {}
        for key in seen.keys() & findings.keys():
            if seen[key]["sha256"] != digest(findings[key]):
                raise ValueError(f"changed payload for published ID {key}")
            if seen[key]["state"] != "complete":
                result = root / seen[key]["attempt"] / "review.json"
                if not result.is_file():
                    raise RuntimeError(f"unresolved prior attempt for {key}: {seen[key]['attempt']}")
                group = [k for k, v in seen.items() if v["attempt"] == seen[key]["attempt"]]
                validate(json.loads(result.read_text()), group)
                for k in group:
                    seen[k]["state"] = "complete"
                write_json_atomic(ledger, seen)
        fresh = [row for key, row in findings.items() if key not in seen]
        count = len(fresh)
        while fresh:
            n = min(len(fresh), MAX_BATCH)
            while len(encoded(fresh[:n])) > MAX_PACKET:
                n -= 1
                if not n:
                    raise ValueError("finding exceeds packet byte limit")
            packet, fresh = fresh[:n], fresh[n:]
            directory = root / ("review-" + uuid.uuid4().hex)
            directory.mkdir(mode=0o700)
            for row in packet:
                seen[row["id"]] = {"sha256": digest(row), "state": "claimed", "attempt": directory.name}
            write_json_atomic(ledger, seen)
            reviewer(run, directory, packet)
            for row in packet:
                seen[row["id"]]["state"] = "complete"
            write_json_atomic(ledger, seen)
        return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--parent", type=int, help="owner pid for live review")
    parser.add_argument("--interval", type=float, default=3)
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive")
    verify_test_storage()
    run = args.run.resolve(strict=True)
    if not run.is_relative_to(DATA_MOUNT) or run == DATA_MOUNT or ROOT.is_relative_to(run) or run.is_relative_to(ROOT):
        parser.error("expected a distinct source run inside Test")
    root = ROOT / digest(str(run))[:32]
    published = run / "private-egg-audit"
    stamps = {}
    while True:
        batches = sorted((published / "batches").glob("*.json"))
        paths = batches if batches or (published / "checkpoint.json").exists() else [published / "audit.json"]
        final = None
        status_path = published / "status.json"
        if status_path.is_file():
            status = json.loads(status_path.read_text())
            if status.get("final") is True:
                if not status.get("ok"):
                    raise RuntimeError(f"final detector publication failed: {status.get('error')}")
                batch = status["batch"]
                if not isinstance(batch, str) or not TOKEN.fullmatch(batch):
                    raise ValueError("invalid final batch ID")
                final = published / "batches" / (batch + ".json")
                if final not in paths:
                    paths.append(final)
        for path in paths:
            if not path.is_file():
                continue
            if path.resolve() != path:
                raise ValueError("published audit must not be a symlink")
            stat = path.stat()
            stamp = stat.st_ino, stat.st_mtime_ns, stat.st_size
            if stamps.get(path) != stamp:
                consume(run, root, path)
                stamps[path] = stamp
        if not args.watch or (final is not None and final in stamps):
            if not stamps:
                parser.error("no published audit")
            print(root)
            return
        if args.parent and not Path(f"/proc/{args.parent}").exists():
            # The parent can finish while the independent model reviews an
            # earlier batch. Drain the final publication before terminating.
            latest = json.loads(status_path.read_text()) if status_path.exists() else {}
            if latest.get("final") and final is None:
                continue
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
