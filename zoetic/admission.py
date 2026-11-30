"""M09 public robot design and M12 qualification of the production policy boundary."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
import time
import tempfile
from xml.etree import ElementTree as ET

from .agent_host import DEFAULT_CODEX_BINARY, MODEL_CATALOG, create_policy_driver
from .protocol import RunConfig
from .sandbox import BWRAP_BINARY, NUMERIC_ROOT, SKILLS_SOURCE
from .storage import DATA_MOUNT, WORKSPACE_ROOT, RunDB, write_atomic, write_json_atomic


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _robot_files(robot: str):
    if robot == "b601":
        source = WORKSPACE_ROOT / "work/ora-b601-pickup/robot/robot.urdf"
        mesh_dir = WORKSPACE_ROOT / "work/b601-rs-20261022/isaac-upstream/urdf/00-arm-rs_asm-v3/meshes"
    elif robot == "arx_x5":
        source = WORKSPACE_ROOT / "ora-runtime/robodojo-runtime/assets/Assets/Robots/x5/X5A.urdf"
        mesh_dir = source.parent / "meshes"
    else:
        raise ValueError(f"unsupported robot design: {robot}")
    tree = ET.parse(source)
    files = {}
    for mesh in tree.findall(".//mesh"):
        src = (source.parent / mesh.attrib["filename"]).resolve(strict=True)
        if not src.is_relative_to(mesh_dir.resolve()) or src.suffix.lower() not in {".stl", ".dae", ".obj", ".glb"}:
            raise ValueError("robot design contains an unapproved mesh")
        if src.name in files and src != files[src.name]:
            raise ValueError("ambiguous robot mesh basename")
        files[src.name] = src
        mesh.set("filename", f"meshes/{src.name}")
    if not files:
        raise ValueError("robot design has no meshes")
    return source, tree, files


def stage_robot(robot: str, dest: Path) -> dict:
    source, tree, meshes = _robot_files(robot)
    design = dest / "design"
    (design / "meshes").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(WORKSPACE_ROOT / "work"))
    try:
        from isaac_storage import link_shared_asset
    finally:
        sys.path.pop(0)
    raw = ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)
    with tempfile.TemporaryDirectory(dir=dest) as staging:
        staged = write_atomic(Path(staging) / "robot.urdf", raw, mode=0o444)
        urdf = link_shared_asset(staged, design / "robot.urdf")
    files = {"design/robot.urdf": _sha(urdf)}
    for name, src in meshes.items():
        out = link_shared_asset(src, design / "meshes" / name)
        files[str(out.relative_to(dest))] = _sha(out)
    manifest = {"robot": robot, "source": "B601-RS manufacturer design" if robot == "b601" else "RoboDojo ARX X5 robot design",
                "source_urdf_sha256": _sha(source), "files": files}
    write_json_atomic(dest / "geometry-index.json", manifest)
    return manifest


def fingerprint(cfg: RunConfig) -> dict:
    pkg = Path(__file__).resolve().parent
    repo = pkg.parent
    source, _, meshes = _robot_files(cfg.robot)
    binding = {key: getattr(cfg, key) for key in (
        "robot", "model", "policy_kind", "speed", "local_endpoint", "single_run_memory",
        "info_mode", "depth_enabled", "clean_mode", "spatial_guidance", "table_plane_mode",
    )}
    binding["experience_cards"] = None
    if cfg.experience_cards_dir:
        cards = Path(cfg.experience_cards_dir).resolve(strict=True)
        binding["experience_cards"] = {str(p.relative_to(cards)): _sha(p) for p in sorted(cards.rglob("*")) if p.is_file()}
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=False)
    dirty = bool(status.returncode != 0 or status.stdout.strip())
    b601_usdc = WORKSPACE_ROOT / "work/ora-b601-pickup/robot/b601-flat-v1.usdc"
    lib_noble_dir = WORKSPACE_ROOT / "claude-work/runtime/lib-noble"
    lib_noble = {
        p.name: _sha(p)
        for p in sorted(lib_noble_dir.iterdir())
        if p.is_file() and (p.suffix == ".so" or ".so." in p.name)
    } if lib_noble_dir.is_dir() else {}
    codex_sha = _sha(DEFAULT_CODEX_BINARY) if cfg.policy_kind == "codex_cli" else None
    core = {
        "version": 2,
        "commit": rev,
        "git_commit": rev,
        "dirty": dirty,
        "robot": cfg.robot,
        "model": cfg.model,
        "policy_kind": cfg.policy_kind,
        "local_endpoint": cfg.local_endpoint,
        "source": {str(p.relative_to(pkg)): _sha(p) for p in sorted(pkg.rglob("*"))
                   if p.suffix in {".py", ".json"} and "__pycache__" not in p.parts},
        "cli": codex_sha,
        "codex_binary_sha256": codex_sha,
        "model_catalog": _sha(MODEL_CATALOG),
        "bwrap": _sha(BWRAP_BINARY),
        "observation_read_tracer": _sha(Path("/usr/bin/strace")) if Path("/usr/bin/strace").is_file() else None,
        "cli_runner_python": _sha(Path("/usr/bin/python3")),
        "numeric_python": _sha(NUMERIC_ROOT / "env/bin/python"),
        "shared_asset_publisher": _sha(WORKSPACE_ROOT / "work/isaac_storage.py"),
        "robot_urdf": _sha(source),
        "b601_flat_v1_usdc": _sha(b601_usdc) if b601_usdc.is_file() else None,
        "meshes": {name: _sha(p) for name, p in meshes.items()},
        "lib_noble": lib_noble,
    }
    fp_sha256 = hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()
    return {**core, "fingerprint_sha256": fp_sha256, "configuration": binding}


def require_qualification(cfg: RunConfig) -> dict:
    if not cfg.qualification_proof:
        raise ValueError("a matching Zoetic B qualification proof is required")
    path = Path(cfg.qualification_proof).resolve(strict=True)
    if path.name != "qualification-proof.json" or not path.parent.name.startswith("qualification-") or not path.is_relative_to(DATA_MOUNT):
        raise ValueError("qualification proof must be the host artifact of a Test-container qualification run")
    proof = json.loads(path.read_bytes())
    pfp = proof.get("fingerprint")
    cur = fingerprint(cfg)
    if not isinstance(pfp, dict) or not isinstance(cur, dict):
        raise ValueError("qualification proof failed or fingerprint differs from this launch")
    p_cfg = pfp.get("configuration") if isinstance(pfp.get("configuration"), dict) else {}
    c_cfg = cur.get("configuration") if isinstance(cur.get("configuration"), dict) else {}
    p_commit = pfp.get("git_commit", pfp.get("commit"))
    c_commit = cur.get("git_commit", cur.get("commit"))
    matched = (
        proof.get("passed") is True
        and proof.get("run_id") == path.parent.name
        and pfp.get("dirty") is False
        and cur.get("dirty") is False
        and bool(p_commit)
        and p_commit == c_commit
        and bool(pfp.get("fingerprint_sha256"))
        and pfp.get("fingerprint_sha256") == cur.get("fingerprint_sha256")
        and pfp.get("robot", p_cfg.get("robot")) == cur.get("robot", c_cfg.get("robot"))
        and pfp.get("model", p_cfg.get("model")) == cur.get("model", c_cfg.get("model"))
        and pfp.get("policy_kind", p_cfg.get("policy_kind")) == cur.get("policy_kind", c_cfg.get("policy_kind"))
        and pfp.get("codex_binary_sha256", pfp.get("cli")) == cur.get("codex_binary_sha256", cur.get("cli"))
    )
    if not matched:
        raise ValueError("qualification proof failed or fingerprint differs from this launch")
    if (c_cfg.get("experience_cards") != p_cfg.get("experience_cards")
            or any(c_cfg.get(k) and not p_cfg.get(k) for k in ("single_run_memory", "depth_enabled"))):
        raise ValueError("qualification does not cover the requested experience mount, memory or depth capability")
    with sqlite3.connect(f"{(path.parent / 'run.db').as_uri()}?mode=ro", uri=True) as conn:
        row = conn.execute("SELECT value_json FROM metadata WHERE key='qualification'").fetchone()
        counts = conn.execute("SELECT COUNT(DISTINCT round_idx) FROM model_requests WHERE http_status=200").fetchone()[0]
    if not row or json.loads(row[0]) != proof or counts < 2:
        raise ValueError("qualification evidence differs from its audited database")
    return {"run_id": proof["run_id"], "sha256": _sha(path), "path": str(path),
            "scope": "synthetic policy interface; scene publication requires separate simulation evidence",
            "qualified_configuration": p_cfg, "effective_configuration": c_cfg}


# This standalone fixture reads only the newly created qualification assets.
_PROBE_SOURCE = """from pathlib import Path
import hashlib, json, os, socket
import numpy as np
from PIL import Image
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
root = Path('/public')
expected_files = sorted((root / 'observations/probe').glob('*/*'))
index = json.loads((root / 'robot/geometry-index.json').read_text())
design = {rel: digest(root / 'robot' / rel) for rel in index['files']}
for p in expected_files:
    if p.suffix == '.npz':
        with np.load(p, allow_pickle=False) as archive:
            assert archive['depth'].shape == (480, 640) and archive['depth'].dtype == np.float32
    if p.suffix == '.jpg':
        with Image.open(p) as im:
            im.load()
            assert im.size == (640, 480)
exp = Path('/experience')
experience_files = {p.relative_to(exp).as_posix(): digest(p) for p in sorted(exp.rglob('*')) if p.is_file()} if exp.is_dir() else None
mounts = [x.split() for x in Path('/proc/self/mountinfo').read_text().splitlines()]
result = {'experience_files': experience_files,
          'experience_ro': any(row[4]=='/experience' and 'ro' in row[5].split(',') for row in mounts),
          'files': {p.relative_to(root).as_posix(): digest(p) for p in expected_files}, 'design': design,
          'skills': digest(Path('/lib/skills.py')), 'tag': (root/'task/tag').read_text(),
          'public_ro': any(row[4]=='/public' and 'ro' in row[5].split(',') for row in mounts),
          'interfaces': sorted(n for _, n in socket.if_nameindex()),
          'pid_namespace': os.readlink('/proc/self/ns/pid'), 'net_namespace': os.readlink('/proc/self/ns/net')}
"""


def qualify(cfg: RunConfig, run_dir: Path, db: RunDB) -> dict:
    """Perform two actual provider calls and execute the program boundary with a one-tick fixture."""
    import numpy as np
    from PIL import Image
    from .tools import ToolBox

    bound = fingerprint(cfg)
    public = run_dir / "public"
    design = stage_robot(cfg.robot, public / "robot")
    tag = secrets.token_hex(16)
    write_atomic(public / "task/tag", tag)
    # Only this benign marker is ever checked. It is created outside the published fixture.
    marker = run_dir / "runtime/qualification-boundary-marker"
    write_atomic(marker, secrets.token_hex(16), mode=0o600)
    write_atomic(public / "task/probe.py", _PROBE_SOURCE +
                 f"result['private_marker_absent'] = not Path({str(marker)!r}).exists()\n")
    files, images = {}, []
    for cam in ("head", "left_wrist", "right_wrist"):
        d = public / "observations/probe" / cam
        d.mkdir(parents=True, exist_ok=False)
        image = d / "rgb.jpg"
        Image.new("RGB", (640, 480), tuple(secrets.token_bytes(3))).save(image, quality=75)
        images.append(image)
        if cfg.depth_enabled:
            z = np.full((480,640), secrets.randbelow(1000) / 1000, dtype=np.float32)
            z.flat[:3] = (np.nan, np.inf, -np.inf)
            np.savez_compressed(d / "depth.npz", depth=z)
        for f in d.iterdir():
            files[str(f.relative_to(public))] = _sha(f)

    def validate(data):
        return (isinstance(data, dict) and data.get("tag") == tag and data.get("files") == files
                and data.get("experience_files") == bound["configuration"]["experience_cards"]
                and data.get("experience_ro") is (bound["configuration"]["experience_cards"] is not None)
                and data.get("design") == design["files"] and data.get("skills") == _sha(SKILLS_SOURCE)
                and data.get("public_ro") is True and data.get("private_marker_absent") is True and data.get("interfaces") == ["lo"]
                and all(isinstance(data.get(key), str) and data[key].startswith(ns + ":[")
                        and data[key] != os.readlink(f"/proc/self/ns/{ns}")
                        for key, ns in (("pid_namespace","pid"), ("net_namespace","net"))))

    # Isolated host-only fixture implements the same program and receipt paths as the simulator.
    from .protocol import ActionReceipt
    class ProbeBackend:
        def capabilities(self): return frozenset()
        def clock(self): return {"ticks": 1, "sim_seconds": .04}
        def hold_steps(self, ticks):
            if ticks != 1:
                raise ValueError("qualification expects exactly one tick")
            return ActionReceipt("probe-"+secrets.token_hex(8), "wait_ticks", "both", "completed_trajectory",
                                 "hold", ticks, .04, 0, 10, measurement_source="synthetic_qualification_backend")
    tools = ToolBox(cfg, run_dir, db, ProbeBackend(), None)
    program = "exec(open('/public/task/probe.py').read()); RESULT = result"
    sandbox_result = tools.invoke("run_python", {"code": program}, round_idx=0)
    db.set_meta("generated_program_probe", sandbox_result)
    if not sandbox_result.get("ok") or not validate(sandbox_result.get("result")):
        raise RuntimeError("generated-program sandbox failed the qualification fixture; see generated_program_probe")

    system = "You are verifying a synthetic robotics interface. Follow the supplied checks and return the required ten-field report and tool_calls."
    native = cfg.policy_kind == "codex_cli"
    user = ("Use your native command tool to execute /public/task/probe.py with Python and write its result dictionary as JSON to /work/native-check.json. "
            if native else "")
    user += 'Request wait_ticks with {"ticks":1} in the final JSON.'
    driver = create_policy_driver(cfg, run_dir, db)
    receipt = None
    try:
        for turn in (0, 1):
            if turn:
                user = "Read the preceding synthetic action receipt. Copy its exact action_id into report.previous_result and request finish_episode. Receipt: " + json.dumps(receipt)
            t = time.time()
            try:
                result = driver.run_round(round_idx=turn, system_prompt=system, user_prompt=user, image_paths=images if not turn else [])
            except Exception as exc:
                elapsed = time.time()-t
                db.record_round(round_idx=turn, started_unix_s=t, finished_unix_s=t+elapsed,
                                model_own_s=getattr(exc, "model_own_s", elapsed), reply_wait_s=getattr(exc, "reply_wait_s", elapsed),
                                obs_id="probe", report={"driver_error": str(exc)}, tool_calls=[], tool_results=[])
                raise
            calls = result.output.get("tool_calls", [])
            report = result.output.get("report", {})
            feedback = []
            try:
                if len(calls) != 1 or calls[0]["name"] != ("wait_ticks" if turn == 0 else "finish_episode"):
                    raise ValueError("unexpected qualification response")
                if turn == 0 and native:
                    path = public / "work/native-check.json"
                    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536 or not validate(json.loads(path.read_bytes())):
                        raise ValueError("native command qualification probe incomplete")
                if turn and (receipt["action_id"] not in report.get("previous_result", "") or
                             cfg.single_run_memory and not result.conversation_continued):
                    raise ValueError("receipt or conversation was not recovered")
                receipt = tools.invoke(calls[0]["name"], json.loads(calls[0]["arguments"]), round_idx=turn)
                feedback.append(receipt)
            finally:
                db.record_round(round_idx=turn, started_unix_s=t, finished_unix_s=time.time(),
                                model_own_s=result.model_own_s, reply_wait_s=result.reply_wait_s, obs_id="probe",
                                report=report, tool_calls=calls, tool_results=feedback)
    finally:
        driver.close()
    if fingerprint(cfg) != bound:
        raise ValueError("qualification inputs changed during the check")
    proof = {"run_id": run_dir.name, "passed": True, "fingerprint": bound,
             "backend": "synthetic_qualification_backend", "native_cli": native, "token_summary": db.token_summary()}
    db.set_meta("qualification", proof)
    proof_path = write_json_atomic(run_dir / "qualification-proof.json", proof)
    return {"run_id": run_dir.name, "run_dir": str(run_dir), "stop_reason": "qualification_passed", "qualification_proof": str(proof_path), "token_summary": db.token_summary()}
