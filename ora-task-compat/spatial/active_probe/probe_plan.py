"""Active probe planning (NumPy only): a deliberately small push, or a small lift-and-turn, inside a safety zone.

The planner only produces a list of generic steps. It never talks to a robot: an adapter turns the steps into
calls on the execution channel of whatever system runs them, and that channel's own checks still apply.
All positions are FINGERTIP contact points in the world frame (metres); the adapter converts to its controlled link.
"""
from dataclasses import dataclass, field, asdict
import numpy as np
from blobs import footprint


@dataclass
class SafetyZone:
    enabled: bool = False                    # master switch: a plan is never 'permitted' while this is False
    max_push_m: float = 0.015
    max_rotate_deg: float = 10.
    max_lift_m: float = 0.010
    keep_in_xy: tuple = None                 # ((x0, x1), (y0, y1)) the object must stay inside (table minus edge band, reachable area)
    min_edge_clearance_m: float = 0.05       # distance the moved object must keep from the keep_in boundary
    min_neighbor_clearance_m: float = 0.03   # distance the moved object and the tool path must keep from other blobs
    max_height_to_width: float = 2.0         # taller-than-wide objects tip over; refuse above this ratio
    max_object_height_m: float = 0.20
    max_tool_speed_m_s: float = 0.02         # request to the executor
    contact_effort_fraction: float = 0.5     # request to the executor: stop when joint effort exceeds this share of its limit
    standoff_m: float = 0.015                # free gap between tool and object before the push starts
    table_clearance_m: float = 0.008         # lowest fingertip height above the table
    restore: bool = False                    # push back by the same amount afterwards (approximate, not exact)
    forbidden_blob_ids: tuple = ()           # e.g. objects the task says must not be disturbed
    max_tilt_after_deg: float = 5.
    judge_tolerance_m: float = 0.008         # slack when judging the outcome against max_push_m
    judge_tolerance_deg: float = 3.
    max_probes_per_object: int = 1


@dataclass
class Tool:
    """The part of the robot that touches the object. Robot-specific; values must come from the robot profile."""
    radius_m: float = 0.012                  # half-width of the closed fingertips as a pusher
    max_aperture_m: float = 0.08
    source: str = 'assumed'


@dataclass
class ProbePlan:
    kind: str
    blob_id: str
    permitted: bool
    checks: list
    steps: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    zone: dict = field(default_factory=dict)

    def refused(self): return [c for c in self.checks if not c['ok']]


def _check(name, ok, detail): return {'check': name, 'ok': bool(ok), 'detail': detail}


def _min_dist_xy(A, B):
    if A is None or B is None or not len(A) or not len(B): return np.inf
    A = A[:: max(1, len(A) // 400)]; B = B[:: max(1, len(B) // 400)]
    return float(np.sqrt(((A[:, None, :2] - B[None, :, :2]) ** 2).sum(2).min()))


def _edge_margin(xy, keep_in):
    if keep_in is None: return np.inf
    (x0, x1), (y0, y1) = keep_in
    return float(min((xy[:, 0] - x0).min(), (x1 - xy[:, 0]).min(), (xy[:, 1] - y0).min(), (y1 - xy[:, 1]).min()))


def _seg_dist(P, a, b):
    ab = b - a; L2 = float(ab @ ab)
    s = np.clip(((P - a) @ ab) / L2, 0, 1) if L2 > 1e-12 else np.zeros(len(P))
    return np.linalg.norm(P - (a + s[:, None] * ab), axis=1)


def plan_push(blob, others, table, zone, tool=None, direction=None, distance_m=None, n_directions=16, park_note=True):
    """Plan one small horizontal push of `blob`. others: list of Blob (everything else on the table)."""
    tool = tool or Tool(); zone = zone or SafetyZone()
    fp = footprint(blob, table); xy = blob.points_world[:, :2]; c = fp['center_xy']
    dist = float(min(distance_m if distance_m is not None else 0.010, zone.max_push_m))
    other_xy = np.concatenate([o.points_world[:, :2] for o in others]) if others else np.zeros((0, 2))
    checks = [_check('master_switch', zone.enabled, 'active probing is switched on' if zone.enabled else 'SafetyZone.enabled is False (default)'),
              _check('not_forbidden', blob.blob_id not in zone.forbidden_blob_ids, 'blob is not on the do-not-touch list'),
              _check('height_limit', fp['height_m'] <= zone.max_object_height_m, f"height {fp['height_m'] * 1e3:.0f} mm, limit {zone.max_object_height_m * 1e3:.0f} mm"),
              _check('tall_enough_to_push', fp['height_m'] >= zone.table_clearance_m + 0.004, f"height {fp['height_m'] * 1e3:.0f} mm; fingertip may not go below {zone.table_clearance_m * 1e3:.0f} mm")]
    cands = []
    dirs = [np.asarray(direction, float)[:2] / np.linalg.norm(np.asarray(direction, float)[:2])] if direction is not None else \
        [np.array([np.cos(a), np.sin(a)]) for a in np.arange(n_directions) * 2 * np.pi / n_directions]
    centre = np.array([np.mean(zone.keep_in_xy[0]), np.mean(zone.keep_in_xy[1])]) if zone.keep_in_xy is not None else c
    for d in dirs:
        s = (xy - c) @ d; lat = (xy - c) @ np.array([-d[1], d[0]])
        s_back = float(np.percentile(s, 1))                           # rear face of the object along the push
        extent = float(np.percentile(s, 99) - s_back)
        # push through the middle of the rear face (not the centroid) so the contact is on the object
        rear = np.abs(s - s_back) < 0.006
        lat0 = float(np.median(lat[rear])) if rear.any() else 0.
        perp = np.array([-d[1], d[0]])
        touch = c + d * s_back + perp * lat0
        start = touch - d * (zone.standoff_m + tool.radius_m); end = touch + d * (dist - tool.radius_m)     # tool-centre positions
        moved = xy + d * dist
        edge = _edge_margin(moved, zone.keep_in_xy)
        neigh = _min_dist_xy(moved, other_xy)
        tool_clear = float(_seg_dist(other_xy, start, end).min() - tool.radius_m) if len(other_xy) else np.inf
        tool_edge = _edge_margin(np.array([start, end]), zone.keep_in_xy)
        slender = fp['height_m'] / max(extent, 1e-6)
        score = min(edge - zone.min_edge_clearance_m, neigh - zone.min_neighbor_clearance_m, tool_clear - zone.min_neighbor_clearance_m, tool_edge)
        ok = score >= 0 and slender <= zone.max_height_to_width
        cands.append({'dir': d, 'start': start, 'end': end, 'touch': touch, 'edge': edge, 'neigh': neigh, 'tool_clear': tool_clear, 'tool_edge': tool_edge,
                      'slender': slender, 'score': score, 'ok': ok, 'toward_centre': float(d @ (centre - c))})
    good = [k for k in cands if k['ok']]
    pick = max(good or cands, key=lambda k: (k['ok'], round(min(k['score'], 0.05), 3), k['toward_centre']))
    checks += [_check('edge_clearance', pick['edge'] >= zone.min_edge_clearance_m, f"after the push the object keeps {pick['edge'] * 1e3:.0f} mm to the allowed-area boundary (need {zone.min_edge_clearance_m * 1e3:.0f})" if np.isfinite(pick['edge']) else 'no allowed area given: NOT checked'),
               _check('neighbor_clearance', pick['neigh'] >= zone.min_neighbor_clearance_m, f"after the push the object keeps {pick['neigh'] * 1e3:.0f} mm to the nearest other blob (need {zone.min_neighbor_clearance_m * 1e3:.0f})" if np.isfinite(pick['neigh']) else 'no other blobs'),
               _check('tool_path_clearance', pick['tool_clear'] >= zone.min_neighbor_clearance_m and pick['tool_edge'] >= 0, f"tool path keeps {pick['tool_clear'] * 1e3:.0f} mm to other blobs" if np.isfinite(pick['tool_clear']) else 'no other blobs near the tool path'),
               _check('not_top_heavy', pick['slender'] <= zone.max_height_to_width, f"height / depth along push = {pick['slender']:.2f} (limit {zone.max_height_to_width})"),
               _check('allowed_area_known', zone.keep_in_xy is not None, 'allowed area given' if zone.keep_in_xy is not None else 'keep_in_xy missing: table edge / reach cannot be checked')]
    permitted = all(x['ok'] for x in checks)
    # contact low on the object: pushing below half height slides rather than tips
    h_contact = float(max(zone.table_clearance_m, min(0.5 * fp['height_m'], fp['height_m'] - 0.005)))
    z_push = fp['base_z'] + h_contact; z_safe = fp['top_z'] + 0.05
    d3 = np.r_[pick['dir'], 0.]
    P = lambda xy_, z: [float(xy_[0]), float(xy_[1]), float(z)]
    steps = [{'op': 'observe', 'tag': 'before', 'note': 'arm parked out of the cameras\' view of the object'},
             {'op': 'gripper', 'state': 'close', 'note': 'closed fingertips act as the pusher'},
             {'op': 'move_tip', 'position': P(pick['start'], z_safe), 'mode': 'free', 'tag': 'above_start'},
             {'op': 'move_tip', 'position': P(pick['start'], z_push), 'mode': 'careful', 'tag': 'pre_contact'},
             {'op': 'move_tip', 'position': P(pick['end'], z_push), 'mode': 'contact', 'tag': 'push', 'max_speed_m_s': zone.max_tool_speed_m_s,
              'stop_effort_fraction': zone.contact_effort_fraction},
             {'op': 'move_tip', 'position': P(pick['end'] - pick['dir'] * 0.012, z_push), 'mode': 'careful', 'tag': 'back_off'},
             {'op': 'move_tip', 'position': P(pick['end'] - pick['dir'] * 0.012, z_safe), 'mode': 'free', 'tag': 'lift_clear'}]
    if zone.restore:
        depth = float(np.percentile((xy - c) @ pick['dir'], 99) - np.percentile((xy - c) @ pick['dir'], 1))
        back_start = pick['touch'] + pick['dir'] * (dist + depth + zone.standoff_m + tool.radius_m)
        back_end = back_start - pick['dir'] * (zone.standoff_m + dist)
        steps += [{'op': 'move_tip', 'position': P(back_start, z_safe), 'mode': 'free', 'tag': 'restore_above'},
                  {'op': 'move_tip', 'position': P(back_start, z_push), 'mode': 'careful', 'tag': 'restore_pre_contact'},
                  {'op': 'move_tip', 'position': P(back_end, z_push), 'mode': 'contact', 'tag': 'restore_push', 'max_speed_m_s': zone.max_tool_speed_m_s},
                  {'op': 'move_tip', 'position': P(back_end + pick['dir'] * 0.012, z_safe), 'mode': 'free', 'tag': 'restore_clear'}]
    steps += [{'op': 'park', 'note': 'return the arm to where it was for the "before" shot'}, {'op': 'observe', 'tag': 'after'}]
    return ProbePlan('push', blob.blob_id, permitted, checks, steps if permitted else [],
                     {'direction_xy': pick['dir'].tolist(), 'direction': d3.tolist(), 'push_distance_m': dist, 'tool_travel_m': dist + zone.standoff_m,
                      'contact_point': P(pick['touch'], z_push), 'contact_height_above_table_m': h_contact, 'start': P(pick['start'], z_push), 'end': P(pick['end'], z_push),
                      'footprint': {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in fp.items()}, 'restore': zone.restore,
                      'expected_object_displacement_m': dist, 'directions_tried': len(cands), 'directions_allowed': len(good)}, asdict(zone))


def plan_lift_rotate(blob, others, table, zone, tool=None, angle_deg=8., lift_m=None):
    """Plan: pinch the object, lift it a few millimetres, turn it a small angle about the vertical, set it down.

    Reveals whether the whole blob is one rigid body, shows faces the fixed camera could not see, and gives a
    weight cue while it hangs in the gripper.  Needs a successful pinch; NOT verified on a robot or in simulation.
    """
    tool = tool or Tool(); zone = zone or SafetyZone()
    fp = footprint(blob, table); c = fp['center_xy']
    ang = float(np.clip(angle_deg, -zone.max_rotate_deg, zone.max_rotate_deg)); lift = float(min(lift_m if lift_m is not None else zone.max_lift_m, zone.max_lift_m))
    other_xy = np.concatenate([o.points_world[:, :2] for o in others]) if others else np.zeros((0, 2))
    reach = 0.5 * np.hypot(fp['length_m'], fp['width_m'])            # swept radius while turning
    neigh = float(np.linalg.norm(other_xy - c, axis=1).min() - reach) if len(other_xy) else np.inf
    edge = _edge_margin(blob.points_world[:, :2], zone.keep_in_xy)
    checks = [_check('master_switch', zone.enabled, 'active probing is switched on' if zone.enabled else 'SafetyZone.enabled is False (default)'),
              _check('not_forbidden', blob.blob_id not in zone.forbidden_blob_ids, 'blob is not on the do-not-touch list'),
              _check('fits_gripper', fp['width_m'] <= tool.max_aperture_m - 0.010, f"narrow side {fp['width_m'] * 1e3:.0f} mm, opening {tool.max_aperture_m * 1e3:.0f} mm"),
              _check('tall_enough_to_pinch', fp['height_m'] >= 0.015, f"height {fp['height_m'] * 1e3:.0f} mm"),
              _check('height_limit', fp['height_m'] <= zone.max_object_height_m, f"height {fp['height_m'] * 1e3:.0f} mm"),
              _check('neighbor_clearance', neigh >= zone.min_neighbor_clearance_m, f"turning sweep keeps {neigh * 1e3:.0f} mm to other blobs" if np.isfinite(neigh) else 'no other blobs'),
              _check('edge_clearance', edge >= zone.min_edge_clearance_m, f"{edge * 1e3:.0f} mm to the allowed-area boundary" if np.isfinite(edge) else 'no allowed area given: NOT checked'),
              _check('allowed_area_known', zone.keep_in_xy is not None, 'allowed area given' if zone.keep_in_xy is not None else 'keep_in_xy missing')]
    permitted = all(x['ok'] for x in checks)
    z_grasp = fp['base_z'] + max(zone.table_clearance_m, fp['height_m'] - min(0.03, 0.6 * fp['height_m'])); z_safe = fp['top_z'] + 0.06
    jaw = np.r_[fp['minor_axis'], 0.]
    P = lambda z: [float(c[0]), float(c[1]), float(z)]
    steps = [{'op': 'observe', 'tag': 'before'}, {'op': 'gripper', 'state': 'open'},
             {'op': 'move_tip', 'position': P(z_safe), 'mode': 'free', 'orientation': 'top_down', 'jaw_axis': jaw.tolist(), 'tag': 'above'},
             {'op': 'move_tip', 'position': P(z_grasp), 'mode': 'careful', 'tag': 'descend'},
             {'op': 'gripper', 'state': 'close', 'tag': 'pinch'},
             {'op': 'move_tip', 'position': P(z_grasp + lift), 'mode': 'contact', 'tag': 'lift', 'max_speed_m_s': zone.max_tool_speed_m_s},
             {'op': 'observe', 'tag': 'lifted', 'note': 'weight cue: effort while holding'},
             {'op': 'rotate_tip_about_vertical', 'angle_deg': ang, 'tag': 'turn', 'max_speed_m_s': zone.max_tool_speed_m_s},
             {'op': 'move_tip_relative', 'delta': [0., 0., -lift], 'mode': 'contact', 'tag': 'set_down'},
             {'op': 'gripper', 'state': 'open', 'tag': 'release'},
             {'op': 'move_tip_relative', 'delta': [0., 0., z_safe - z_grasp], 'mode': 'free', 'tag': 'retreat'},
             {'op': 'park'}, {'op': 'observe', 'tag': 'after'}]
    return ProbePlan('lift_rotate', blob.blob_id, permitted, checks, steps if permitted else [],
                     {'angle_deg': ang, 'lift_m': lift, 'grasp_point': P(z_grasp), 'jaw_axis': jaw.tolist(), 'expected_object_displacement_m': 0.,
                      'footprint': {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in fp.items()}, 'verified': False}, asdict(zone))
