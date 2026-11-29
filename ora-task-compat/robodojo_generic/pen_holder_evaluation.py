"""Host-only reading of actual rim passage, depth, visible wall and pen-to-pen interference."""

from itertools import combinations

import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon

from task_visible_solids import EPS_MM, openings, read_scene, relation, unavailable
from tube_evaluation import _segments

METHOD = "pen_holder_visible_cavity_v1"
LABELS = ("target0", "target1", "target2", "target3")


def mouth(holder):
    heights = np.unique(np.round(holder.vertices[:, 2], 5))
    if len(heights) < 2:
        raise ValueError("holder has no usable vertical range")
    rim_top = float(heights[-1])
    # Tiny displacement beneath the highest surface avoids coincident triangles.
    probe = rim_top - min(0.01, (rim_top - heights[-2]) / 2)
    central = [
        p for p in openings(holder.triangles, probe) if p.contains(Point(0.0, 0.0))
    ]
    if not central:
        raise ValueError(
            "cannot establish a closed central cavity below the visible rim"
        )
    opening = min(central, key=lambda p: p.area)
    if opening.convex_hull.area - opening.area > max(EPS_MM**2, opening.area * 1e-7):
        raise ValueError("nonconvex mouth requires per-component section containment")
    return rim_top, probe, opening


def inspect(holder, pens):
    rim, probe, opening = mouth(holder)
    items = {}
    for label in LABELS:
        pen = pens[label]
        low, high = float(pen.low[2]), float(pen.high[2])
        wall = relation(pen, holder)
        points = _segments(pen.triangles, probe).reshape(-1, 2)
        margin = None
        if high < holder.low[2] - EPS_MM:
            status = "entirely_below_holder"
        elif low < holder.low[2] - EPS_MM:
            status = "crosses_below_holder_base"
        elif low >= probe - EPS_MM:
            status = "above_mouth"
        elif high <= probe + EPS_MM:
            status = "submerged_unresolved"
        elif len(points) < 3:
            status = "section_unresolved"
        else:
            footprint = MultiPoint(points).convex_hull
            if not isinstance(footprint, Polygon) or footprint.is_empty:
                status = "section_unresolved"
            elif not opening.covers(footprint):
                extent = max(
                    Point(point).distance(opening)
                    for point in footprint.exterior.coords
                )
                margin = -float(extent)
                status = (
                    "section_outside_mouth" if extent > EPS_MM else "on_mouth_boundary"
                )
            else:
                margin = float(footprint.exterior.distance(opening.exterior))
                status = "inside_mouth" if margin > EPS_MM else "on_mouth_boundary"
        items[label] = dict(
            status=status,
            low_z_mm=low,
            high_z_mm=high,
            depth_below_rim_mm=rim - low,
            aperture_margin_mm=margin,
            pen_holder_surfaces=wall,
        )
    pairs = {
        f"{a}/{b}": relation(pens[a], pens[b], solid_slices=True)
        for a, b in combinations(LABELS, 2)
    }
    fail = {
        "entirely_below_holder",
        "crosses_below_holder_base",
        "above_mouth",
        "section_outside_mouth",
    }
    bad = any(
        r["status"] in fail or r["pen_holder_surfaces"] == "intersecting"
        for r in items.values()
    )
    bad |= "intersecting" in pairs.values()
    uncertain = any(
        r["status"] != "inside_mouth"
        or r["pen_holder_surfaces"] == "unresolved_contact"
        for r in items.values()
    )
    uncertain |= "unresolved_contact" in pairs.values()
    passed = False if bad else (None if uncertain else True)
    return dict(
        method=METHOD,
        available=True,
        status="uncertain" if passed is None else "measured",
        passed=passed,
        shown_to_model=False,
        physical_support_assessed=False,
        scope="final_visible_geometry_only",
        rim_z_mm=rim,
        section_z_mm=probe,
        opening_area_mm2=float(opening.area),
        pens=items,
        pen_pairs=pairs,
        inside_mouth_count=sum(r["status"] == "inside_mouth" for r in items.values()),
    )


def evaluate(session):
    try:
        holder, pens, _ = read_scene(session, "pen_holder", LABELS)
        return inspect(holder, pens)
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
