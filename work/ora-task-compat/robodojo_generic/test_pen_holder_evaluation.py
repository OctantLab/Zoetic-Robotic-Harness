import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

import pen_holder_evaluation as pens
from task_visible_solids import Mesh, Placed


@pytest.fixture
def fixture():
    shell = trimesh.creation.annulus(r_min=25, r_max=30, height=90)
    shell.apply_translation([0, 0, 45])
    holder = Placed(Mesh(shell.triangles), Rotation.identity(), np.zeros(3))
    shaft = Mesh(
        trimesh.creation.cylinder(radius=2.7, height=110, sections=24).triangles
    )
    four = {
        name: Placed(shaft, Rotation.identity(), [x, y, 65])
        for name, (x, y) in zip(pens.LABELS, [(-8, -8), (8, -8), (8, 8), (-8, 8)])
    }
    return holder, four


def test_pen_must_enter_real_opening_and_clear_wall(fixture):
    holder, four = fixture
    r = pens.inspect(holder, four)
    assert (
        r["passed"]
        and r["inside_mouth_count"] == 4
        and not r["physical_support_assessed"]
    )
    p = four["target0"]
    four["target0"] = Placed(p.mesh, p.rotation, [25, 0, 65])
    r = pens.inspect(holder, four)
    assert r["passed"] is False
    assert r["pens"]["target0"]["pen_holder_surfaces"] == "intersecting"
    assert r["pens"]["target0"]["aperture_margin_mm"] < 0


def test_entirely_below_and_unresolved_fully_submerged(fixture):
    holder, four = fixture
    p = four["target0"]
    four["target0"] = Placed(p.mesh, p.rotation, [-8, -8, -57])
    assert (
        pens.inspect(holder, four)["pens"]["target0"]["status"]
        == "entirely_below_holder"
    )
    short = Mesh(trimesh.creation.cylinder(radius=2, height=20, sections=24).triangles)
    four["target0"] = Placed(short, p.rotation, [-8, -8, 32])
    r = pens.inspect(holder, four)
    assert (
        r["passed"] is None and r["pens"]["target0"]["status"] == "submerged_unresolved"
    )


def test_pens_cannot_occupy_same_solid(fixture):
    holder, four = fixture
    four["target1"] = four["target0"]
    r = pens.inspect(holder, four)
    assert r["pen_pairs"]["target0/target1"] == "intersecting" and r["passed"] is False


def test_missing_scene_returns_unknown(monkeypatch):
    def missing(*args):
        raise KeyError("target1")

    monkeypatch.setattr(pens, "read_scene", missing)
    assert pens.evaluate(None)["passed"] is None
