"""M11 host-only adapter for B's native archive and measured physics rows."""
import json

from .egg_events_only import ARMS, EGGS, add_pair, collect_geometry, empty_events, evaluate, write_audit
from .raw_contacts import iter_records


def prepare(run, stage, records):
    from .egg_geometry import visible_mesh, _fixed_basket
    root = run / "private-egg-events"
    root.mkdir(mode=0o700, exist_ok=True)
    meta = collect_geometry(stage, records, visible_mesh, _fixed_basket)
    (root / "geometry.json").write_text(json.dumps(meta))


def frames(rows, cols):
    col = {name: i for i, name in enumerate(cols)}
    for row in rows:
        if row[col["action_phase"]] != 1:
            continue
        poses = {egg: [row[col[f"{egg}__{c}"]] for c in "xyz"] for egg in EGGS}
        hands = {arm: [*(row[col[f"{arm}_tcp_{c}"]] for c in "xyz"), row[col[arm+"_mean_opening"]]] for arm in ARMS}
        yield int(row[col["step_idx"]]), poses, hands


def finish(run, ring, raw):
    try:
        raw.flush()
        meta = json.loads((run / "private-egg-events/geometry.json").read_text())
        native = {}
        for report in iter_records(run / "private-native-contacts"):
            if report.get("channel") != "direct":
                continue
            s = report.get("read_step")
            ok = report.get("available") and s == report.get("source_step")
            if s in native or not ok:
                native[s] = None
                continue
            loads = {}
            for header in report["headers"]:
                paths = header["paths"]
                add_pair(loads, meta["paths"], paths["actor0"], paths["actor1"], header["contacts"])
            native[s] = loads
        rows, cols = ring.recorded()
        return write_audit(run, evaluate(frames(rows, cols), native, meta))
    except (OSError, KeyError, TypeError, ValueError, EOFError) as exc:
        return write_audit(run, empty_events(), repr(exc))
