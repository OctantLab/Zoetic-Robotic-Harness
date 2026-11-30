"""Host-only final geometry for classify_objects. Lengths in mm in each basket frame."""
from itertools import permutations

import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import Point, Polygon
from shapely import contains_xy

from liquid_evaluation import holes_at_height
from task_visible_solids import _transverse
from tube_evaluation import Surface, pose, visible_mesh


# Smaller than the smallest measured whole-pen exclusion (0.223 mm).
GEOMETRY_EPS_MM = 0.05
# A small mesh gap permits a physical contact offset. Never asserts a measured load.
NEAR_SURFACE_MM = 1.5
BASKETS = ('basket0', 'basket1', 'basket2')


def outline(points):
    return Polygon(points[ConvexHull(points).vertices])


class Basket:
    def __init__(self, triangles):
        self.surface = Surface(triangles)
        points = self.surface.vertices
        self.outline = outline(points[:, :2])
        self.bottom = float(points[:, 2].min())
        self.rim = float(points[:, 2].max())
        # This basket has a single large inner cavity at mid-height. On another
        # topology ambiguity is surfaced to the host instead of guessing an inner wall.
        midplane = (self.rim + self.bottom) / 2 + 0.013
        rings = holes_at_height(triangles, midplane)
        cavities = [ring for ring in rings if ring.area > self.outline.area * 0.35]
        if len(cavities) != 1:
            raise ValueError('Single basket cavity could not be resolved from the middle section')
        self.cavity = cavities[0]


def mesh_gap(item, basket, orientation, position):
    import hppfcl
    transform = hppfcl.Transform3f(orientation.as_matrix(), position)
    a = hppfcl.CollisionObject(item.bvh, transform)
    b = hppfcl.CollisionObject(basket.surface.bvh)
    req = hppfcl.CollisionRequest()
    req.enable_contact = True
    req.num_max_contacts = 256
    res = hppfcl.CollisionResult()
    hit = hppfcl.collide(a, b, req, res)
    if hit:
        item_tris = (orientation.apply(item.vertices) + position)[item.faces]
        basket_tris = basket.surface.vertices[basket.surface.faces]
        crossed = any(
            c.b1 >= 0 and c.b2 >= 0 and _transverse(item_tris[c.b1], basket_tris[c.b2])
            for c in res.getContacts()
        )
        return 0.0, crossed
    gap = hppfcl.distance(a, b, hppfcl.DistanceRequest(), hppfcl.DistanceResult())
    if not np.isfinite(gap) or gap < 0:
        raise ValueError('Unresolved triangle-surface distance')
    return float(gap), False


def inspect_item(item, item_pose, basket, basket_pose):
    basket_r, basket_p = basket_pose
    item_r, item_p = item_pose
    orient = basket_r.inv() * item_r
    pos = basket_r.inv().apply(item_p - basket_p)
    points = orient.apply(item.vertices) + pos
    footprint = outline(points[:, :2])
    separation = float(basket.outline.distance(footprint))
    lower, upper = points[:, 2].min(), points[:, 2].max()
    above = float(lower - basket.rim)
    below = float(basket.bottom - upper)
    row = dict(horizontal_separation_lower_bound_mm=separation,
               lowest_above_rim_mm=above, highest_below_basket_mm=below,
               highest_above_rim_mm=float(upper - basket.rim))
    if separation > GEOMETRY_EPS_MM:
        return dict(row, status='outside', reason='wholly_outside_horizontal_outline')
    if above > GEOMETRY_EPS_MM:
        return dict(row, status='outside', reason='wholly_above_rim')
    if below > GEOMETRY_EPS_MM:
        return dict(row, status='outside', reason='wholly_below_basket')

    core = basket.cavity
    # A point inside the XY projection alone could be on a handle or outside
    # a wall. Require a majority of footprint, its center, and visible material
    # below the rim inside the cavity. A long protruding extremity is allowed.
    fraction = float(footprint.intersection(core).area / footprint.area)
    inset_points = points[(points[:, 2] < basket.rim - GEOMETRY_EPS_MM) &
                          (points[:, 2] > basket.bottom + GEOMETRY_EPS_MM)]
    enters = bool(len(inset_points) and np.any(contains_xy(core, inset_points[:, 0], inset_points[:, 1])))
    gap, crossed = mesh_gap(item, basket, orient, pos)
    row.update(cavity_footprint_fraction=fraction,
               material_inside_cavity_depth=enters,
               nearest_basket_shell_mm=gap, visible_shell_intersection=crossed)
    if (not crossed and enters and core.contains(footprint.centroid) and fraction > 0.5
            and lower >= basket.bottom - GEOMETRY_EPS_MM and gap <= NEAR_SURFACE_MM):
        return dict(row, status='consistent', reason='cavity_occupancy_and_near_basket_shell')
    return dict(row, status='uncertain', reason='partial_occupancy_or_support_unresolved')


def inspect(baskets, items, groups, poses):
    if len(groups) != 3 or not all(groups):
        raise ValueError('Expected three nonempty object categories')
    labels = [label for group in groups for label in group]
    if len(set(labels)) != len(labels) or set(labels) != set(items):
        raise ValueError('Object categories contain duplicates or missing objects')
    comparisons = {label: {b: inspect_item(items[label], poses[label], baskets[b], poses[b])
                           for b in BASKETS} for label in labels}
    possible, confirmed = [], []
    for assignment in permutations(BASKETS):
        states = [comparisons[label][b]['status']
                  for group, b in zip(groups, assignment) for label in group]
        if 'outside' not in states:
            possible.append(assignment)
        if all(state == 'consistent' for state in states):
            confirmed.append(assignment)
    classification = 'uncertain'
    if len(confirmed) == 1 and len(possible) == 1:
        classification = 'consistent'
    elif not possible:
        classification = 'inconsistent'
    return dict(available=True, classification=classification,
                category_basket_assignment=list(possible[0]) if len(possible) == 1 else None,
                possible_assignments=[list(p) for p in possible], categories=groups,
                per_item=comparisons, geometry_epsilon_mm=GEOMETRY_EPS_MM,
                near_shell_threshold_mm=NEAR_SURFACE_MM,
                physical_support_and_dynamic_stability='unverified_from_final_pose')


def evaluate(session):
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    manager = session.environment.scene_manager.layout_manager
    records = {row['label']: row['prim_path'] for group in manager.object_records_by_type.values()
               for row in group.layout_records_by_env[0] if row.get('label')}
    groups = [list(manager.get_labels_by_prefix(0, f'cat{i}_')) for i in range(3)]
    labels = [label for group in groups for label in group]
    baskets = {b: Basket(visible_mesh(stage, records[b])) for b in BASKETS}
    items = {label: Surface(visible_mesh(stage, records[label])) for label in labels}
    # Keep the same environment-local frame for both static geometry and rigid bodies.
    poses = {label: pose(*manager.get_instance_pose(0, label=label))
             for label in (*BASKETS, *labels)}
    return inspect(baskets, items, groups, poses)
