"""Host-only, device- and mesh-scoped load/no-load calibration of named fingers."""

import hashlib
import json
import math
from pathlib import Path

from .storage import DATA_MOUNT


def _receipt_file(path):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(DATA_MOUNT.resolve()) or any(
        p.startswith("private-cli-home") for p in path.parts
    ):
        raise ValueError("calibration must be a host diagnostic inside the Test container")
    return path


def ceilings(receipt, scope):
    if not receipt:
        return {}, "no matched unloaded and loaded fixture"
    try:
        spec = json.loads(_receipt_file(receipt).read_bytes())
        if spec["scope"] != scope:
            raise ValueError("calibration scope differs")
        phases, ids = {}, set()
        for phase in ("loaded", "unloaded"):
            evidence = spec[phase]
            raw = _receipt_file(evidence["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != evidence["sha256"]:
                raise ValueError("fixture hash mismatch")
            trial = json.loads(raw)
            if trial["phase"] != phase or trial["scope"] != scope or trial["fixture_verified"] is not True:
                raise ValueError("fixture conditions differ")
            ids.add(trial["run_id"])
            data = trial["net_impulse_Ns_by_finger"]
            if not data or not all(
                v and all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in v)
                for v in data.values()
            ):
                raise ValueError("invalid calibration samples")
            phases[phase] = data
        if len(ids) != 2:
            raise ValueError("fixture run IDs must differ")
        limits = {
            key: max(samples)
            for key, samples in phases["unloaded"].items()
            if key in phases["loaded"] and min(phases["loaded"][key]) > max(samples)
        }
        if not limits:
            raise ValueError("positive and unloaded fixtures not distinguishable")
        return limits, None
    except (ValueError, TypeError, KeyError, OSError) as exc:
        return {}, str(exc)
