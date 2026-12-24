"""Test-container storage guard, atomic file writer (fuse2fs O_TRUNC safe), and single-file SQLite RunDB."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time
import uuid
import zlib
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
STORAGE_MOUNT = Path(os.environ.get("ZRH_STORAGE_MOUNT", f"/run/media/{Path.home().name}/STORAGE"))
STORAGE_UUID = os.environ.get("ZRH_STORAGE_UUID", "").strip()
CONTAINER_IMAGE = STORAGE_MOUNT / "Issac Sim Storage/Test/_linux-data.ext4"
DATA_MOUNT = WORKSPACE_ROOT / ".isaac-test-data"
ZOETIC_V2_DATA_ROOT = DATA_MOUNT / "work/zoetic-v2"
IPC_ROOT = Path(f"/run/user/{os.getuid()}/zoetic-v2")
DEFAULT_FREE_FLOOR_GIB = 3.3


class StorageError(RuntimeError):
    """Raised when the Test container is unmounted, wrong UUID, read-only, or out of space."""


def verify_test_storage(min_free_gib: float | None = None) -> dict[str, Any]:
    """Verify UUID ZRH_STORAGE_UUID, container backing file, writability, and free space."""
    floor_gib = float(os.environ.get("ISAAC_TEST_FREE_FLOOR_GIB", min_free_gib or DEFAULT_FREE_FLOOR_GIB))
    if not STORAGE_UUID or "/" in STORAGE_UUID or not STORAGE_MOUNT.is_absolute():
        raise StorageError("Set ZRH_STORAGE_UUID and an absolute ZRH_STORAGE_MOUNT before using storage")
    if not STORAGE_MOUNT.is_dir() or not CONTAINER_IMAGE.is_file():
        raise StorageError(f"Missing backing container {CONTAINER_IMAGE}")

    uuid_link = Path(f"/dev/disk/by-uuid/{STORAGE_UUID}")
    if not uuid_link.exists():
        raise StorageError(f"STORAGE UUID {STORAGE_UUID} is not present in /dev/disk/by-uuid")

    if not os.path.ismount(DATA_MOUNT):
        raise StorageError(f"{DATA_MOUNT} is not mounted; run python3 work/isaac_storage.py first")

    def mount_at(path):
        info = subprocess.run(["findmnt", "-J", "-o", "TARGET,SOURCE,UUID,FSTYPE,OPTIONS",
                               "-T", str(path)], capture_output=True, text=True, check=True)
        return json.loads(info.stdout)["filesystems"][0]
    outer = mount_at(STORAGE_MOUNT)
    inner = mount_at(DATA_MOUNT)
    if outer["uuid"] != STORAGE_UUID or "rw" not in outer["options"].split(","):
        raise StorageError("Wrong or read-only outer STORAGE mount")
    if (inner["target"] != str(DATA_MOUNT) or inner["source"] != str(CONTAINER_IMAGE)
            or inner["fstype"] not in {"fuse.ext4", "fuse2fs", "ext4"} or "rw" not in inner["options"].split(",")):
        raise StorageError("Data mount must be the expected writable ext4 image")
    if floor_gib < 2:
        raise StorageError("Retain at least 2 GiB in the Test container")
    stat = os.statvfs(DATA_MOUNT)
    free_bytes = stat.f_bavail * stat.f_frsize
    total_bytes = stat.f_blocks * stat.f_frsize
    free_gib = free_bytes / (1024 ** 3)
    if free_gib < floor_gib:
        raise StorageError(f"Insufficient free space in {DATA_MOUNT}: {free_gib:.2f} GiB < {floor_gib:.2f} GiB")

    probe = DATA_MOUNT / f".zoetic-v2-write-probe-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        raise StorageError(f"{DATA_MOUNT} is not writable: {exc}") from exc

    return {
        "storage_uuid": STORAGE_UUID,
        "backing_image": str(CONTAINER_IMAGE),
        "mount_point": str(DATA_MOUNT),
        "total_gib": round(total_bytes / (1024 ** 3), 3),
        "free_gib": round(free_gib, 3),
        "free_floor_gib": floor_gib,
    }


def write_atomic(path: Path, content: bytes | str, *, mode: int = 0o644) -> Path:
    """Write via a sibling temporary file + os.replace so fuse2fs O_TRUNC bugs never corrupt tails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = content.encode("utf-8") if isinstance(content, str) else content
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
        os.chmod(tmp, mode)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    return path


def write_json_atomic(path: Path, payload: Any) -> Path:
    return write_atomic(path, json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def allocate_run_dir(task: str, mode: str, *, base_root: Path | None = None) -> tuple[str, Path]:
    """Allocate a fresh, isolated run directory under .isaac-test-data/work/zoetic-v2/<task>/<run_id>."""
    if base_root is None:
        verify_test_storage()
        base_root = ZOETIC_V2_DATA_ROOT
    ts = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    run_id = f"{mode}-{ts}-{uuid.uuid4().hex[:8]}"
    run_dir = Path(base_root) / task / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    for sub in ("public/observations", "public/robot", "public/task", "public/work", "public/memory", "videos", "runtime"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def allocate_ipc_dir(run_id: str) -> Path:
    """Allocate ephemeral tmpfs IPC/socket directory under /run/user/<uid>/zoetic-v2/<run_id>."""
    d = IPC_ROOT / run_id
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    d.chmod(0o700)
    return d


SHARED_CACHE_DIRS = (
    "cache/ov",
    "cache/cuda",
    "cache/optix",
    "cache/gl",
    "cache/curobo",
    "cache/xdg/warp",
    "kit/cache",
    "data/ov/exts",
    "kit/data/Kit/Isaac-Sim/5.1/exts/3",
)


def _shared_cache_key() -> str:
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"],
            text=True,
            timeout=15,
        )
        driver, gpu = [x.strip() for x in q.splitlines()[0].split(",", 1)]
    except Exception:
        driver, gpu = "unknown", "unknown"
    return "driver-" + driver + "-" + "".join(c if c.isalnum() else "-" for c in gpu).strip("-")


def bind_shared_caches(runtime_dir: Path, *, shared_root: Path | None = None) -> dict[str, str]:
    """Symlink reproducible Kit/RTX/CUDA/OptiX/Warp/extension caches into shared-cache/ (zero 1.4GiB per-run duplication)."""
    runtime_dir = Path(runtime_dir)
    if shared_root is None:
        shared_root = DATA_MOUNT / "shared-cache" / _shared_cache_key()
    shared_root.mkdir(parents=True, exist_ok=True)

    for rel in SHARED_CACHE_DIRS:
        target = shared_root / rel
        target.mkdir(parents=True, exist_ok=True)
        link = runtime_dir / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists() and not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)

    env_map: dict[str, str] = {
        "CUDA_CACHE_PATH": str(runtime_dir / "cache/cuda"),
        "__GL_SHADER_DISK_CACHE_PATH": str(runtime_dir / "cache/gl"),
        "OPTIX_CACHE_PATH": str(runtime_dir / "cache/optix"),
        "TORCHINDUCTOR_CACHE_DIR": str(shared_root / "torchinductor"),
        "TRITON_CACHE_DIR": str(shared_root / "triton"),
    }
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        Path(env_map[key]).mkdir(parents=True, exist_ok=True)

    local_bindings = {
        "XDG_CACHE_HOME": runtime_dir / "cache/xdg",
        "XDG_DATA_HOME": runtime_dir / "data/xdg",
        "XDG_CONFIG_HOME": runtime_dir / "config/xdg",
        "TMPDIR": runtime_dir / "tmp",
        "PYTHONPYCACHEPREFIX": runtime_dir / "cache/pycache",
    }
    for key, target in local_bindings.items():
        target.mkdir(parents=True, exist_ok=True)
        env_map[key] = str(target)
    return env_map


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rounds (
    round_idx INTEGER PRIMARY KEY,
    started_unix_s REAL NOT NULL,
    finished_unix_s REAL NOT NULL,
    model_own_s REAL NOT NULL,
    reply_wait_s REAL NOT NULL,
    obs_id TEXT,
    report_json TEXT NOT NULL,
    tool_calls_json TEXT NOT NULL,
    tool_results_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_model_requests (
    id INTEGER PRIMARY KEY, round_idx INTEGER NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
    started_unix_s REAL NOT NULL, req_blob BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS request_context (
    seq INTEGER PRIMARY KEY, metrics_json TEXT NOT NULL, original_blob BLOB
);
CREATE TABLE IF NOT EXISTS model_requests (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    round_idx INTEGER NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    http_status INTEGER,
    duration_s REAL NOT NULL,
    started_unix_s REAL,
    finished_unix_s REAL,
    input_tokens INTEGER,
    cached_tokens INTEGER,
    output_tokens INTEGER,
    reasoning_tokens INTEGER,
    req_sha256 TEXT NOT NULL,
    resp_sha256 TEXT NOT NULL,
    prev_chain_sha256 TEXT NOT NULL,
    chain_sha256 TEXT NOT NULL,
    req_blob BLOB,
    resp_blob BLOB
);

CREATE TABLE IF NOT EXISTS actions (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    round_idx INTEGER,
    action_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    arm TEXT NOT NULL,
    stop_reason TEXT NOT NULL,
    ticks_executed INTEGER NOT NULL,
    sim_seconds REAL NOT NULL,
    receipt_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS physics_chunks (
    chunk_idx INTEGER PRIMARY KEY AUTOINCREMENT,
    step_start INTEGER NOT NULL,
    step_end INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    columns_json TEXT NOT NULL,
    zlib_f32_blob BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS experience_records (
    round_idx INTEGER PRIMARY KEY,
    record_json TEXT NOT NULL
);
"""


class RunDB:
    """Single-file SQLite WAL store keeping one persistent descriptor for an entire episode."""

    def __init__(self, db_path: Path, *, read_only: bool = False):
        self._input_items: set[str] = set()
        self.path = Path(db_path)
        self.read_only = read_only
        if read_only:
            uri = self.path.resolve(strict=True).as_uri() + "?mode=ro"
            wal = self.path.with_name(self.path.name + "-wal")
            if not wal.exists() or wal.stat().st_size == 0:
                uri += "&immutable=1"
            self.conn = sqlite3.connect(uri, uri=True)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA_SQL)
        existing = {row[1] for row in self.conn.execute("PRAGMA table_info(model_requests)")}
        for column in ("started_unix_s", "finished_unix_s"):
            if column not in existing:
                self.conn.execute(f"ALTER TABLE model_requests ADD COLUMN {column} REAL")
        self.conn.commit()
        self._chain_prev = self._load_last_chain_hash()

    def _load_last_chain_hash(self) -> str:
        row = self.conn.execute("SELECT chain_sha256 FROM model_requests ORDER BY seq DESC LIMIT 1").fetchone()
        return row[0] if row else ("0" * 64)

    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO metadata(key, value_json) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
            (key, json.dumps(value, ensure_ascii=False, sort_keys=True)),
        )
        self.conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value_json FROM metadata WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def all_meta(self) -> dict[str, Any]:
        rows = self.conn.execute("SELECT key, value_json FROM metadata").fetchall()
        return {k: json.loads(v) for k, v in rows}

    def begin_request(self, round_idx: int, provider: str, model: str, body: bytes) -> int:
        """Persist the outgoing body before transmission. A crashed attempt remains inspectable."""
        cursor = self.conn.execute(
            "INSERT INTO pending_model_requests(round_idx,provider,model,started_unix_s,req_blob) VALUES(?,?,?,?,?)",
            (round_idx, provider, model, time.time(), zlib.compress(body, level=1)),
        )
        self.conn.commit()
        return cursor.lastrowid

    def record_model_request(
        self,
        *,
        round_idx: int,
        provider: str,
        model: str,
        http_status: int | None,
        duration_s: float,
        usage: dict[str, int | None],
        req_bytes: bytes,
        resp_bytes: bytes,
        pending_id: int | None = None,
        original: bytes | None = None,
        compact: bool = False,
    ) -> str:
        """Append one audited single request with in-memory SHA-256 hash chain and zlib-compressed payload."""
        req_sha = hashlib.sha256(req_bytes).hexdigest()
        resp_sha = hashlib.sha256(resp_bytes).hexdigest()
        envelope = json.dumps(
            {
                "prev": self._chain_prev,
                "round_idx": round_idx,
                "provider": provider,
                "model": model,
                "http_status": http_status,
                "req_sha256": req_sha,
                "resp_sha256": resp_sha,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        chain_sha = hashlib.sha256(envelope).hexdigest()
        started = self.conn.execute("SELECT started_unix_s FROM pending_model_requests WHERE id=?",
                                    (pending_id,)).fetchone()
        cursor = self.conn.execute(
            """INSERT INTO model_requests(
                round_idx, provider, model, http_status, duration_s,
                input_tokens, cached_tokens, output_tokens, reasoning_tokens,
                req_sha256, resp_sha256, prev_chain_sha256, chain_sha256, req_blob, resp_blob, started_unix_s, finished_unix_s
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                round_idx,
                provider,
                model,
                http_status,
                float(duration_s),
                usage.get("input_tokens"),
                usage.get("cached_tokens"),
                usage.get("output_tokens"),
                usage.get("reasoning_tokens"),
                req_sha,
                resp_sha,
                self._chain_prev,
                chain_sha,
                zlib.compress(req_bytes, level=1),
                zlib.compress(resp_bytes, level=1),
                started[0] if started else None, time.time(),
            ),
        )
        from .request_context import audit
        original = req_bytes if original is None else original
        stats = audit(req_bytes, original, usage, self._input_items, compact, started is not None)
        self.conn.execute(
            "INSERT INTO request_context(seq,metrics_json,original_blob) VALUES(?,?,?)",
            (cursor.lastrowid, json.dumps(stats), zlib.compress(original, 1) if original != req_bytes else None),
        )
        if pending_id is not None:
            self.conn.execute("DELETE FROM pending_model_requests WHERE id=?", (pending_id,))
        self.conn.commit()
        self._chain_prev = chain_sha
        return chain_sha

    def record_action(self, round_idx: int | None, receipt_dict: dict[str, Any]) -> None:
        self.conn.execute(
            """INSERT INTO actions(
                round_idx, action_id, tool, arm, stop_reason, ticks_executed, sim_seconds, receipt_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                round_idx,
                receipt_dict["action_id"],
                receipt_dict["tool"],
                receipt_dict["arm"],
                receipt_dict["stop_reason"],
                int(receipt_dict["ticks_executed"]),
                float(receipt_dict["sim_seconds"]),
                json.dumps(receipt_dict, ensure_ascii=False, sort_keys=True),
            ),
        )
        self.conn.commit()

    def record_round(
        self,
        *,
        round_idx: int,
        started_unix_s: float,
        finished_unix_s: float,
        model_own_s: float,
        reply_wait_s: float,
        obs_id: str | None,
        report: dict[str, Any],
        tool_calls: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
    ) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO rounds(
                round_idx, started_unix_s, finished_unix_s, model_own_s, reply_wait_s,
                obs_id, report_json, tool_calls_json, tool_results_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                round_idx,
                started_unix_s,
                finished_unix_s,
                model_own_s,
                reply_wait_s,
                obs_id,
                json.dumps(report, ensure_ascii=False),
                json.dumps(tool_calls, ensure_ascii=False),
                json.dumps(tool_results, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def append_physics_chunk(
        self,
        *,
        step_start: int,
        step_end: int,
        row_count: int,
        columns: list[str],
        raw_float32_bytes: bytes,
    ) -> None:
        self.conn.execute(
            """INSERT INTO physics_chunks(step_start, step_end, row_count, columns_json, zlib_f32_blob)
               VALUES (?, ?, ?, ?, ?)""",
            (step_start, step_end, row_count, json.dumps(columns), zlib.compress(raw_float32_bytes, level=1)),
        )
        self.conn.commit()

    def record_experience(self, round_idx: int, record: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO experience_records(round_idx, record_json) VALUES (?, ?)",
            (round_idx, json.dumps(record, ensure_ascii=False, sort_keys=True)),
        )
        self.conn.commit()

    def request_context(self) -> list[dict[str, Any]]:
        if not self.conn.execute("SELECT 1 FROM sqlite_master WHERE name='request_context'").fetchone():
            return []
        return [{"seq": seq, **json.loads(stats)} for seq, stats in self.conn.execute(
            "SELECT seq,metrics_json FROM request_context ORDER BY seq")]

    def token_summary(self) -> dict[str, Any]:
        """Aggregate token usage across all single requests; preserve None as unknown, never fake 0."""
        rows = self.conn.execute(
            "SELECT input_tokens, cached_tokens, output_tokens, reasoning_tokens, duration_s FROM model_requests"
        ).fetchall()
        has_unknown = any(r[0] is None or r[2] is None for r in rows)
        known_in = [r[0] for r in rows if r[0] is not None]
        known_cache = [r[1] for r in rows if r[1] is not None]
        known_out = [r[2] for r in rows if r[2] is not None]
        known_reas = [r[3] for r in rows if r[3] is not None]
        return {
            "single_requests": len(rows),
            "pending_requests": self.conn.execute("SELECT COUNT(*) FROM pending_model_requests").fetchone()[0],
            "has_unknown_tokens": has_unknown,
            "usage_coverage": {key: {"known_requests": sum(row[idx] is not None for row in rows),
                                     "requests": len(rows)}
                               for idx, key in enumerate(("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens"))},
            "input_tokens": sum(known_in) if known_in else (None if rows else 0),
            "cached_tokens": sum(known_cache) if known_cache else (None if rows else 0),
            "output_tokens": sum(known_out) if known_out else (None if rows else 0),
            "reasoning_tokens": sum(known_reas) if known_reas else (None if rows else 0),
            "http_duration_s": round(sum(r[4] for r in rows), 3),
        }

    def close(self) -> None:
        if self.read_only:
            self.conn.close()
            return
        try:
            self.conn.commit()
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:
            pass
        self.conn.close()
