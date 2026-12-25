import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

import stacking_toy_evaluation as toy
from task_visible_solids import Mesh, Placed


@pytest.fixture
def fixture():
    peg_x = [-90, -30, 30, 90]
    rack = trimesh.creation.box([230, 32, 2])
    supports = {}
    pieces = {}
    shape = Mesh(trimesh.creation.annulus(r_min=5, r_max=10, height=6).triangles)
    peg_shapes = [rack.triangles]
    for i, group in enumerate(toy.GROUPS):
        height = [40, 32, 24, 16][i]
        peg = trimesh.creation.cylinder(radius=3.7, height=height, sections=32)
        peg.apply_translation([peg_x[i], 0, height / 2 + 1])
        peg_shapes.append(peg.triangles)
        supports[f"pole/{i}"] = {"center": [[peg_x[i] / 1000, 0, 0]]}
        for level, label in enumerate(group):
            pieces[label] = Placed(
                shape, Rotation.identity(), [peg_x[i], 0, 4.5 + 6.2 * level]
            )
    base = Placed(Mesh(np.concatenate(peg_shapes)), Rotation.identity(), np.zeros(3))
    return base, pieces, supports


def test_visible_ring_requires_assigned_peg_and_disjoint_pieces(fixture):
    rack, pieces, supports = fixture
    clear = toy.inspect(rack, pieces, supports)
    assert clear["passed"] and clear["geometry_threaded_count"] == 10
    assert clear["physical_support_assessed"] is False
    actual = pieces["block9"]
    pieces["block9"] = Placed(
        actual.mesh, actual.rotation, actual.position + [0, 0, 30]
    )
    lifted = toy.inspect(rack, pieces, supports)
    assert lifted["passed"] is False
    assert lifted["pieces"]["block9"]["bottom_above_peg_tip_mm"] > 10


def test_exactly_coincident_rings_detect_filled_sections(fixture):
    base, pieces, supports = fixture
    pieces["block1"] = pieces["block0"]
    readout = toy.inspect(base, pieces, supports)
    assert readout["piece_pairs"]["block0/block1"] == "intersecting"
    assert readout["passed"] is False


def test_nominal_partial_height_is_unresolved(fixture):
    base, pieces, supports = fixture
    piece = pieces["block9"]
    pieces["block9"] = Placed(piece.mesh, piece.rotation, [90, 0, 18.4])
    readout = toy.inspect(base, pieces, supports)
    assert readout["pieces"]["block9"]["threading_status"] == "partial_height_overlap"
    assert readout["passed"] is None


def test_missing_stage_is_unavailable(monkeypatch):
    def missing(*args):
        raise ValueError("absent visible rack")

    monkeypatch.setattr(toy, "read_scene", missing)
    assert toy.evaluate(None)["available"] is False
