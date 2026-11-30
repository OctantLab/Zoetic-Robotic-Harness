"""Same-source-step physical pass/fail/unknown controls for both versions."""

import numpy as np
import trimesh
from common_task_physics import ARMS, TASKS, TARGETS, evaluate


def data_for(task, n=640):
    names = TASKS[task]
    partners = set(names) | {
        "table",
        "left_arm",
        "right_arm",
        "left_finger",
        "right_finger",
        "other",
    }
    poses = {
        name: np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (n, 1)) for name in names
    }
    return {
        "steps": np.arange(n),
        "available": np.ones(n, dtype=bool),
        "poses": poses,
        "tcp": {arm: np.tile([0.2, 0.0, 0.04], (n, 1)) for arm in ARMS},
        "opening": {arm: np.ones(n) for arm in ARMS},
        "loads": {
            obj: {k: np.zeros((n, 2)) for k in partners if k != obj}
            for obj in TARGETS[task]
        },
    }


def test_stack_geometry_release_and_support_are_independent():
    d = data_for("stack_blocks")
    names = TASKS["stack_blocks"]
    box = trimesh.creation.box(extents=[0.04] * 3)
    meshes = {name: {"vertices": box.vertices, "faces": box.faces} for name in names}
    for i, name in enumerate(names):
        d["poses"][name][:, 2] = 0.02 + 0.04 * i
        partner = "table" if i == 0 else names[i - 1]
        d["loads"][name][partner][:] = (0.012, 0.012)
        if i:
            d["loads"][partner][name][:] = (-0.012, 0.012)
    d["opening"]["left"][:65] = 0.45
    d["loads"][names[-1]]["left_finger"][20:64, 1] = 0.01
    d["tcp"]["left"][:65] = [0, 0, 0.1]
    positive = evaluate("stack_blocks", d, meshes)
    assert positive["passed"] is True and all(
        item["upward_steps"] == 500 for item in positive["support_links"]
    )
    d["poses"][names[-1]][-1, 0] = 0.1
    shifted = evaluate("stack_blocks", d, meshes)
    assert shifted["geometry"] is False and shifted["passed"] is False
    d["poses"][names[-1]][-1, 0] = 0.0
    d["available"][-1] = False
    unknown = evaluate("stack_blocks", d, meshes)
    assert unknown["state_passed"] is None and unknown["support"] is None


def test_push_requires_change_during_actual_robot_contact():
    d = data_for("push_T")
    p = d["poses"]["t"]
    p[:, 2] = 0.01
    p[:51, 0] = np.linspace(-0.04, 0.0, 51)
    d["loads"]["t"]["table"][:] = (0.012, 0.012)
    d["loads"]["t"]["left_finger"][:51, 1] = 0.02
    d["tcp"]["left"][:51] = [0.0, 0.0, 0.01]
    positive = evaluate("push_T", d, {})
    assert (
        positive["passed"] is True
        and positive["action_evidence"]["observed_push"] is True
    )
    d["poses"]["target_t"][-1, 0] = 0.02
    assert evaluate("push_T", d, {})["passed"] is False
    d["poses"]["target_t"][-1, 0] = 0.0
    d["loads"]["t"]["other"][-1, 1] = 0.003
    assert evaluate("push_T", d, {})["independent"] is False
    d["loads"]["t"]["other"][-1, 1] = 0.0
    d["loads"]["t"]["left_finger"][:] = 0.0
    passive = evaluate("push_T", d, {})
    assert passive["state_passed"] is True and passive["passed"] is None
