"""Host-only same-peg and ring interference check for RoboDojo's four-peg stacking toy."""

from itertools import combinations

import numpy as np
from shapely.geometry import Point

from task_visible_solids import (
    EPS_MM,
    contours,
    openings,
    read_scene,
    relation,
    unavailable,
)

METHOD = "stacking_toy_visible_threading_v1"
GROUPS = (
    ("block0", "block1", "block2", "block3"),
    ("block4", "block5", "block6"),
    ("block7", "block8"),
    ("block9",),
)
LABELS = tuple(label for group in GROUPS for label in group)


def inspect(base, pieces, supports):
    # Tags identify the four intended rods. The actual visible mesh supplies each
    # tip and each horizontal cross section, including the taper near the tip.
    markers = (
        np.asarray(
            [supports[f"pole/{i}"]["center"][0][:2] for i in range(len(GROUPS))],
            dtype=float,
        )
        * 1000.0
    )
    separation = np.linalg.norm(markers[:, None] - markers[None, :], axis=2)
    if (
        not np.isfinite(markers).all()
        or np.min(separation + np.eye(len(markers)) * 1e6) < 1
    ):
        raise ValueError("ambiguous peg markers")
    peg_tops, rows = [], {}
    for index, group in enumerate(GROUPS):
        marker = markers[index]
        radius = min(np.delete(separation[index], index)) / 3
        near = np.linalg.norm(base.vertices[:, :2] - marker, axis=1) < radius
        if not near.any():
            raise ValueError(f"no surface in pole/{index} region")
        top = float(base.vertices[near, 2].max())
        peg_tops.append(top)
        for label in group:
            obj = pieces[label]
            low, high = float(obj.low[2]), float(obj.high[2])
            mid = (low + high) / 2
            record = dict(
                assigned_peg=index,
                bottom_z_mm=low,
                top_z_mm=high,
                peg_tip_z_mm=top,
                bottom_above_peg_tip_mm=low - top,
                section_z_mm=None,
                peg_in_piece_hole=False,
                peg_axis_in_hole=None,
                section_outside_area_mm2=None,
            )
            if low >= top - EPS_MM:
                status = "above_peg"
            elif high <= base.low[2] + EPS_MM:
                status = "below_base"
            elif mid >= top - EPS_MM:
                status = "partial_height_overlap"
            else:
                polys = contours(base.triangles, mid)
                peg = [
                    p
                    for p in polys
                    if p.covers(Point(marker)) and p.area < np.pi * radius**2
                ]
                holes = openings(obj.triangles, mid)
                record["section_z_mm"] = mid
                if len(peg) != 1:
                    status = "no_separate_peg_at_section"
                elif not holes:
                    status = "aperture_unresolved"
                else:
                    hole = max(holes, key=lambda h: h.intersection(peg[0]).area)
                    peg_inside = hole.covers(peg[0])
                    record["peg_axis_in_hole"] = hole.covers(peg[0].centroid)
                    record["section_outside_area_mm2"] = float(
                        peg[0].difference(hole).area
                    )
                    record["peg_in_piece_hole"] = peg_inside
                    status = "threaded" if peg_inside else "peg_outside_piece_hole"
            record["threading_status"] = status
            record["piece_base_surfaces"] = relation(obj, base)
            rows[label] = record

    pairs = {
        f"{a}/{b}": relation(pieces[a], pieces[b], solid_slices=True)
        for a, b in combinations(LABELS, 2)
    }
    fail = {"above_peg", "below_base", "peg_outside_piece_hole"}
    confirmed_failure = any(
        r["threading_status"] in fail or r["piece_base_surfaces"] == "intersecting"
        for r in rows.values()
    )
    confirmed_failure |= "intersecting" in pairs.values()
    uncertain = any(
        r["threading_status"] != "threaded"
        or r["piece_base_surfaces"] == "unresolved_contact"
        for r in rows.values()
    )
    uncertain |= "unresolved_contact" in pairs.values()
    passed = False if confirmed_failure else (None if uncertain else True)
    return dict(
        method=METHOD,
        available=True,
        status="uncertain" if passed is None else "measured",
        passed=passed,
        shown_to_model=False,
        physical_support_assessed=False,
        scope="final_visible_geometry_only",
        geometry_threaded_count=sum(r["peg_in_piece_hole"] for r in rows.values()),
        peg_top_z_mm=peg_tops,
        pieces=rows,
        piece_pairs=pairs,
        crossing_pair_z_overlap_upper_bounds_mm={
            name: float(
                min(pieces[a].high[2], pieces[b].high[2])
                - max(pieces[a].low[2], pieces[b].low[2])
            )
            for a, b in combinations(LABELS, 2)
            if pairs[name := f"{a}/{b}"] == "intersecting"
        },
    )


def evaluate(session):
    try:
        base, pieces, metadata = read_scene(session, "stack_base", LABELS)
        return inspect(base, pieces, metadata["passive"]["support"])
    except (
        AttributeError,
        ImportError,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
        IndexError,
    ) as exc:
        return unavailable(METHOD, exc)
