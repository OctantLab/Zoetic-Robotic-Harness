import gzip
import json
import numpy as np
from common_task_archive import load_inputs, evaluate_run
from common_task_physics import SCHEMA


def test_archive_uses_native_source_steps_static_pose_and_all_contact_points(tmp_path):
    p = tmp_path
    dest = p / "private-common-physics"
    dest.mkdir()
    diag = p / "private-drive-diagnostics"
    diag.mkdir()
    (p / "config.json").write_text(
        json.dumps({"task": "push_T", "physics_device": "cpu"})
    )
    root = "/World/envs/env_0/rigid/T/object"
    goal = "/World/envs/env_0/geometry/T/goal"
    meta = {
        "schema": SCHEMA,
        "task": "push_T",
        "actors": {"t": root, "target_t": goal},
        "static_poses": {"target_t": [0.02, 0, 0, 1, 0, 0, 0]},
        "meshes": {},
        "missing": {},
    }
    (dest / "metadata.json").write_text(json.dumps(meta))
    with gzip.open(p / "private-physics.jsonl.gz", "wt") as f:
        for i in (8, 9):
            f.write(
                json.dumps(
                    {
                        "step": i,
                        "blocks": [
                            {
                                "label": "t",
                                "position_m": [0.02, 0, 0.01],
                                "orientation_wxyz": [1, 0, 0, 0],
                            }
                        ],
                        "robot": {
                            "end_effectors": {
                                a: {
                                    "pose_xyz_xyzw": [0.2, 0, 0.1, 0, 0, 0, 1],
                                    "gripper": 0.95,
                                }
                                for a in ("left", "right")
                            }
                        },
                    }
                )
                + "\n"
            )
    with gzip.open(diag / "source-contacts.jsonl.gz", "wt") as f:
        for row in (
            {
                "kind": "contact",
                "actor0": "/World/env_0/Table/collider",
                "actor1": root + "/sub",
                "contact_event_physics_step": 8,
                "contacts": [{"impulse": [0, 0, -0.003]}, {"impulse": [0, 0, -0.004]}],
            },
            {
                "kind": "source_sample",
                "physics_step": 8,
                "previous_step": 7,
                "available": True,
                "native_header_count": 7,
            },
            {
                "kind": "source_sample",
                "physics_step": 9,
                "previous_step": 8,
                "available": False,
                "native_header_count": 0,
            },
        ):
            f.write(json.dumps(row) + "\n")
    _, d, _ = load_inputs(p)
    assert d["available"].tolist() == [True, False]
    assert np.allclose(d["loads"]["t"]["table"][0], [0.007, 0.007])
    assert np.isnan(d["loads"]["t"]["table"][1]).all()
    assert d["poses"]["target_t"][:, 0].tolist() == [0.02, 0.02]
    out = evaluate_run(p)
    assert (
        out["geometry"] is True
        and out["passed"] is None
        and out["direct_native_steps"] == 1
    )
