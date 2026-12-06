"""M01 host helper: L3-cache / CCD CPU affinity discovery and seat pinning.

On dual-CCD processors (e.g. AMD Ryzen 9 9950X3D: CCD0 = 0-7,16-23; CCD1 = 8-15,24-31),
pinning each concurrent Isaac Sim worker to a single L3 cache domain avoids cross-CCD
Infinity Fabric cache-line bouncing while supporting 2-4 adaptive VRAM seats (seat % num_ccds).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence


def parse_cpu_list(spec: str) -> list[int]:
    cpus: set[int] = set()
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"invalid CPU range: {part!r}")
            cpus.update(range(lo, hi + 1))
        else:
            cpus.add(int(part))
    return sorted(cpus)


def discover_l3_domains(
    *,
    sysfs_root: Path = Path("/sys/devices/system/cpu"),
    allowed_cpus: set[int] | None = None,
) -> list[list[int]]:
    """Return sorted L3 cache domains intersected with ``allowed_cpus`` (or ``sched_getaffinity(0)``)."""
    if allowed_cpus is None:
        try:
            allowed_cpus = set(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            allowed_cpus = set(range(os.cpu_count() or 1))
    seen: set[tuple[int, ...]] = set()
    domains: list[list[int]] = []
    if sysfs_root.is_dir():
        for entry in sorted(sysfs_root.glob("cpu[0-9]*/cache/index3/shared_cpu_list")):
            try:
                raw = parse_cpu_list(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            filtered = tuple(c for c in raw if c in allowed_cpus)
            if filtered and filtered not in seen:
                seen.add(filtered)
                domains.append(list(filtered))
    domains.sort(key=lambda d: d[0])
    if not domains and allowed_cpus:
        domains.append(sorted(allowed_cpus))
    return domains


def select_domain_cpus(
    domains: Sequence[Sequence[int]],
    *,
    ccd_index: int | None = None,
    seat_index: int | None = None,
) -> tuple[int | None, list[int]]:
    """Select one L3/CCD CPU list by explicit ``ccd_index`` or modulo ``seat_index`` (supports 2-4+ seats)."""
    if not domains:
        return None, []
    idx: int | None = None
    if ccd_index is not None:
        idx = int(ccd_index) % len(domains)
    elif seat_index is not None:
        idx = int(seat_index) % len(domains)
    if idx is None:
        return None, sorted({c for d in domains for c in d})
    return idx, list(domains[idx])


def apply_from_env(
    environ: Mapping[str, str] | None = None,
    *,
    pid: int = 0,
    sysfs_root: Path = Path("/sys/devices/system/cpu"),
) -> dict[str, object]:
    """Apply L3/CCD pinning when ``ZRH_CPU_CCD`` or ``ZRH_SEAT_INDEX`` is set in ``environ``."""
    env = os.environ if environ is None else environ
    domains = discover_l3_domains(sysfs_root=sysfs_root)
    raw_ccd = (env.get("ZRH_CPU_CCD") or "").strip().lower()
    raw_seat = (env.get("ZRH_SEAT_INDEX") or "").strip().lower()
    ccd_idx = None if raw_ccd in ("", "off", "none", "all") else int(raw_ccd)
    seat_idx = None if raw_seat in ("", "off", "none") else int(raw_seat)
    chosen_idx, cpus = select_domain_cpus(domains, ccd_index=ccd_idx, seat_index=seat_idx)
    applied = False
    error = None
    if chosen_idx is not None and cpus:
        try:
            os.sched_setaffinity(pid, set(cpus))
            applied = True
        except (AttributeError, OSError) as exc:
            error = repr(exc)
    return {
        "applied": applied,
        "selected_domain": chosen_idx,
        "ccd_env": raw_ccd or None,
        "seat_env": raw_seat or None,
        "pinned_cpus": cpus if applied else None,
        "l3_domains": domains,
        "error": error,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect or apply L3/CCD CPU affinity for ZRH workers")
    ap.add_argument("--ccd", type=int, default=None, help="Explicit L3/CCD domain index (0, 1, ...)")
    ap.add_argument("--seat", type=int, default=None, help="Adaptive scheduler seat index (0..3 -> seat %% num_ccds)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Optional command after '--' to exec under pinned affinity")
    args = ap.parse_args(argv)
    domains = discover_l3_domains()
    idx, cpus = select_domain_cpus(domains, ccd_index=args.ccd, seat_index=args.seat)
    if idx is not None and cpus:
        os.sched_setaffinity(0, set(cpus))
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if cmd:
        os.execvp(cmd[0], cmd)
    print(json.dumps({"selected_domain": idx, "cpus": cpus, "l3_domains": domains}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
