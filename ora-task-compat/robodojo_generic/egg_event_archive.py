"""M11 host-only adapter for the closed native A archives."""
import gzip
import json

from egg_events_only import ARMS, EGGS, add_pair, collect_geometry, empty_events, evaluate, write_audit


def prepare(run, session):
    import omni.usd
    from egg_pose_audit import _fixed_basket
    from tube_evaluation import visible_mesh
    root = run / "private-egg-events"
    root.mkdir(mode=0o700, exist_ok=True)
    groups = session.environment.scene_manager.layout_manager.object_records_by_type
    records = [row for group in groups.values() for row in group.layout_records_by_env[0]]
    meta = collect_geometry(omni.usd.get_context().get_stage(), records, visible_mesh, _fixed_basket)
    (root / "geometry.json").write_text(json.dumps(meta))


def frames(run):
    with gzip.open(run / "private-physics.jsonl.gz", "rt") as reader:
        for line in reader:
            row = json.loads(line)
            poses = {obj["label"]: obj["position_m"] for obj in row["blocks"] if obj.get("label") in EGGS}
            hands = {}
            for arm in ARMS:
                hand = row["robot"].get("end_effectors", {}).get(arm, {})
                if hand.get("pose_xyz_xyzw") and hand.get("gripper") is not None:
                    hands[arm] = [*hand["pose_xyz_xyzw"][:3], hand["gripper"]]
            yield row["step"], poses, hands


def finish(run, cfg):
    try:
        meta = json.loads((run / "private-egg-events/geometry.json").read_text())
        native, loads = {}, {}
        with gzip.open(run / "private-drive-diagnostics/source-contacts.jsonl.gz", "rt") as reader:
            for line in reader:
                row = json.loads(line)
                if row["kind"] == "source_sample":
                    s = row["physics_step"]
                    ok = row["available"] and row.get("previous_step") == s - 1
                    if str(cfg.get("physics_device")).startswith("cuda") and not row.get("native_header_count"):
                        ok = False
                    native[s] = bool(ok and s not in native)
                elif row["kind"] == "contact":
                    s = row.get("contact_event_physics_step")
                    if type(s) is int and s == row.get("buffer_read_physics_clock"):
                        add_pair(loads.setdefault(s, {}), meta["paths"], row["actor0"], row["actor1"], row["contacts"])
        contacts = {s: loads.get(s, {}) for s in native if native[s]}
        return write_audit(run, evaluate(frames(run), contacts, meta))
    except (OSError, KeyError, TypeError, ValueError, EOFError) as exc:
        return write_audit(run, empty_events(), repr(exc))
