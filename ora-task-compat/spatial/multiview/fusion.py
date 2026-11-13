"""Multi-view RGB-D fusion: fused point cloud, support plane, object blobs.

Pure NumPy. Input is a list of `Frame`; nothing here knows where the frames
came from. Every output is an estimate from the supplied frames only.
"""
import numpy as np

from . import geometry as g
from .frames import Blob, FusionResult, Plane

DEFAULTS = {
    'voxel_m': 0.005,             # fused point spacing
    'depth_min_m': 0.05,
    'depth_max_m': 3.0,
    'edge_jump_ratio': 0.04,      # drop pixels at depth discontinuities; 0 disables
    'region_lo_m': None,          # optional axis-aligned work volume in the base frame
    'region_hi_m': None,
    'up': (0.0, 0.0, 1.0),        # base-frame up direction; None -> RANSAC plane
    'plane_tolerance_m': 0.006,
    'plane_height_range_m': None,  # optional (lo, hi) along `up` to search for the plane
    'object_min_height_m': 0.008,
    'object_max_height_m': 0.60,
    'cluster_cell_m': 0.010,      # blobs are connected components on this grid
    'min_blob_voxels': 10,
    'max_blobs': 40,
    'carve_tolerance_m': 0.015,   # a newer view must see this far past a voxel to remove it
    'static_window_s': 0.5,       # frames closer in time than this are "the same moment"
    'agree_tolerance_m': 0.03,    # depth differences above this are another surface, not noise
    'seen_min_voxels': 4,
    'distinct_view_deg': 8.0,     # views closer than this, seen from the blob, count as one viewpoint
    'noise_k': 3.5,               # a point must stand this many noise sigmas above the plane to count as an object
    'plane_align': True,          # tilt/shift each view so its own support plane meets the reference view's
    'plane_align_max_tilt_deg': 2.0,
    'plane_align_max_shift_m': 0.02,
    'reference_frame_id': None,   # view whose pose the others are aligned to; default: most plane points
}


def _frame_points(frame, p):
    mask = g.valid_depth_mask(frame.depth_m, p['depth_min_m'], p['depth_max_m'], p['edge_jump_ratio'])
    valid_fraction = float(mask.mean())
    cam, v, u = g.backproject(frame.depth_m, frame.K, mask)
    pts = g.transform(frame.T_base_cam, cam)
    colors = frame.rgb[v, u] if frame.rgb is not None else None
    keep = np.ones(len(pts), dtype=bool)
    if p['region_lo_m'] is not None:
        keep &= np.all(pts >= np.asarray(p['region_lo_m']), axis=1)
    if p['region_hi_m'] is not None:
        keep &= np.all(pts <= np.asarray(p['region_hi_m']), axis=1)
    robot = np.zeros(len(pts), dtype=bool)
    if frame.robot_boxes:
        robot = g.points_in_boxes(pts, frame.robot_boxes) & keep
        keep &= ~robot
    return pts[keep], (colors[keep] if colors is not None else None), valid_fraction, int(robot.sum()), cam[keep, 2]


def _voxelize(pts, colors, voxel, z):
    keys = g.pack(g.voxel_index(pts, voxel))
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    sums = np.stack([np.bincount(inv, weights=pts[:, c], minlength=len(uniq)) for c in range(3)], axis=1)
    csum = None
    if colors is not None:
        csum = np.stack([np.bincount(inv, weights=colors[:, c].astype(np.float64), minlength=len(uniq))
                         for c in range(3)], axis=1)
    zmin = np.full(len(uniq), np.inf)
    np.minimum.at(zmin, inv, z)                      # nearest range this view measured the voxel from
    return uniq, sums, csum, counts, zmin


def _noise_coefficient(pts, z, plane):
    """Depth noise of one view measured on the support plane, as sigma = c * z^2."""
    res = plane.height(pts)
    band = np.abs(res) < 0.03
    if band.sum() < 500:
        return None
    r = res[band] / (z[band] ** 2)
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def _plane_correction(pts, plane, p):
    """Small rigid correction that puts this view's own support plane onto the reference plane.
    Fixes height and tilt disagreement between views (3 of 6 degrees of freedom); a sideways
    shift or a turn about the plane normal cannot be seen from a plane and is left alone."""
    res = plane.height(pts)
    band = np.abs(res) < 0.03
    info = {'applied': False, 'plane_points': int(band.sum())}
    if band.sum() < 2000:
        info['reason'] = 'too few points on the support plane'
        return None, info
    own = pts[band]
    for _ in range(3):
        n, d = g.fit_plane_svd(own)
        if n @ plane.normal < 0:
            n, d = -n, -d
        r = own @ n - d
        keep = np.abs(r) < max(3 * 1.4826 * np.median(np.abs(r)), 0.002)
        own = own[keep]
    span = np.ptp(own, axis=0)
    centre = own.mean(axis=0)
    tilt = float(np.degrees(np.arccos(np.clip(n @ plane.normal, -1, 1))))
    shift = float(plane.height(centre[None])[0])        # this view's plane sits this far above the reference
    info.update(tilt_deg=round(tilt, 4), shift_m=round(shift, 5))
    if np.sort(span)[1] < 0.15:
        info['reason'] = 'plane patch too small to trust its tilt'
        return None, info
    if tilt > p['plane_align_max_tilt_deg'] or abs(shift) > p['plane_align_max_shift_m']:
        info['reason'] = 'disagreement beyond the allowed correction: check the camera pose'
        return None, info
    axis = np.cross(n, plane.normal)
    C = np.eye(4)
    if np.linalg.norm(axis) > 1e-12:
        axis /= np.linalg.norm(axis)
        a = np.radians(tilt)
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        C[:3, :3] = np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * (Kx @ Kx)
    C[:3, 3] = centre - C[:3, :3] @ centre - shift * plane.normal     # rotate about the patch centre, then drop onto the plane
    info['applied'] = True
    return C, info


def _merge(per_frame):
    """Merge per-frame voxel tables into one; returns keys, points, colors, view mask, pixel counts."""
    keys = np.concatenate([f[0] for f in per_frame]).astype(np.int64)
    sums = np.concatenate([f[1] for f in per_frame])
    counts = np.concatenate([f[3] for f in per_frame])
    bits = np.concatenate([np.full(len(f[0]), 1 << i, dtype=np.uint64) for i, f in enumerate(per_frame)])
    have_color = all(f[2] is not None for f in per_frame)
    uniq, inv = np.unique(keys, return_inverse=True)
    n = len(uniq)
    total = np.bincount(inv, weights=counts, minlength=n)
    pts = np.stack([np.bincount(inv, weights=sums[:, c], minlength=n) for c in range(3)], axis=1) / total[:, None]
    colors = None
    if have_color:
        csum = np.concatenate([f[2] for f in per_frame])
        colors = np.stack([np.bincount(inv, weights=csum[:, c], minlength=n) for c in range(3)], axis=1) / total[:, None]
        colors = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
    mask = np.zeros(n, dtype=np.uint64)
    np.bitwise_or.at(mask, inv, bits)
    return uniq, pts, colors, mask


def _look(frame, pts):
    """Project base-frame points into a frame: integer pixel, depth along the axis, in-image flag."""
    cam = g.transform(g.invert(frame.T_base_cam), pts)
    u, v, z = g.project(cam, frame.K)
    w, h = frame.size
    ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    inside = (z > 1e-6) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    return ui, vi, z, inside


def _carve(frames, pts, mask, p):
    """Voxels a strictly newer view sees through are removed (the scene changed);
    voxels a same-moment view sees through are only counted (noise or thin edges)."""
    times = np.array([f.time_s for f in frames])
    latest_support = np.full(len(pts), -np.inf)
    for i in range(len(frames)):
        seen = (mask >> np.uint64(i)) & np.uint64(1) == 1
        latest_support[seen] = np.maximum(latest_support[seen], times[i])
    remove = np.zeros(len(pts), dtype=bool)
    same_moment = np.zeros(len(pts), dtype=bool)
    for i, f in enumerate(frames):
        not_seen = (mask >> np.uint64(i)) & np.uint64(1) == 0
        if not not_seen.any():
            continue
        idx = np.nonzero(not_seen)[0]
        ui, vi, z, inside = _look(f, pts[idx])
        idx, ui, vi, z = idx[inside], ui[inside], vi[inside], z[inside]
        near = g.min_filter(f.depth_m, 2)[vi, ui]         # nearest surface around that pixel
        through = np.isfinite(near) & (near > z + p['carve_tolerance_m'])
        newer = times[i] > latest_support[idx] + p['static_window_s']
        remove[idx[through & newer]] = True
        same_moment[idx[through & ~newer]] = True
    return remove, same_moment & ~remove


def _find_plane(pts, p, cam_centre):
    tol = p['plane_tolerance_m']
    if p['up'] is not None:
        found = g.find_plane_with_up(pts, p['up'], tol, height_range=p['plane_height_range_m'])
        method = 'height histogram along the declared up axis, highest major level, least-squares refit'
    else:
        found = g.find_plane_ransac(pts, tol)
        method = 'RANSAC largest plane, least-squares refit; no up direction declared'
        if found is not None and (cam_centre @ found[0] - found[1]) < 0:
            found = (-found[0], -found[1], found[2])
    if found is None:
        return None, None
    normal, offset, inl = found
    # Keep the largest connected patch at that level, so unrelated surfaces at the same height drop out.
    u, v = g.plane_basis(normal)
    cells = np.floor(np.stack([pts[inl] @ u, pts[inl] @ v], axis=1) / 0.02).astype(np.int64)
    ucell, inv = np.unique(cells, axis=0, return_inverse=True)
    main = g.connected_components(ucell)[inv.ravel()] == 0
    idx = np.nonzero(inl)[0][main]
    inl = np.zeros(len(pts), dtype=bool)
    inl[idx] = True
    d = pts[inl] @ normal - offset
    plane = Plane(normal=normal, offset=float(offset), inliers=int(inl.sum()),
                  inlier_fraction=float(inl.mean()), spread_m=float(np.sqrt(np.mean(d * d))),
                  extent_lo=pts[inl].min(axis=0), extent_hi=pts[inl].max(axis=0), method=method)
    return plane, inl


def _view_status(frame, bit_seen, pts, p):
    """Why a view did or did not observe a blob."""
    n_seen = int(bit_seen.sum())
    if n_seen >= p['seen_min_voxels']:
        return 'seen'
    ui, vi, z, inside = _look(frame, pts)
    if inside.mean() < 0.5:
        return 'out_of_view'
    d = frame.depth_m[vi[inside], ui[inside]].astype(np.float64)
    zz = z[inside]
    ok = np.isfinite(d) & (d > 0)
    if ok.mean() < 0.5:
        return 'no_depth'
    if (d[ok] < zz[ok] - p['carve_tolerance_m']).mean() > 0.5:
        return 'blocked'             # something nearer is in the way (another object or the robot)
    return 'not_resolved'


def _cross_view_residual(frames, mask, pts, p):
    """Median |depth disagreement| where one view's points are re-observed by another view."""
    res = []
    for i in range(len(frames)):
        seen_i = (mask >> np.uint64(i)) & np.uint64(1) == 1
        if seen_i.sum() < p['seen_min_voxels']:
            continue
        for j, f in enumerate(frames):
            if j == i or ((mask >> np.uint64(j)) & np.uint64(1) == 1).sum() < p['seen_min_voxels']:
                continue
            ui, vi, z, inside = _look(f, pts[seen_i])
            d = f.depth_m[vi[inside], ui[inside]].astype(np.float64)
            r = d - z[inside]
            r = r[np.isfinite(r) & (np.abs(r) < p['agree_tolerance_m'])]
            if len(r) >= p['seen_min_voxels']:
                res.append(np.abs(r))
    if not res:
        return None
    return float(np.median(np.concatenate(res)))


def _confidence(voxels, n_seen, residual):
    support = min(1.0, voxels / 60.0)
    views = {0: 0.0, 1: 0.6, 2: 0.85}.get(n_seen, 1.0)
    agree = 1.0 if residual is None else float(np.exp(-residual / 0.01))
    return support * views * agree


def fuse(frames, **overrides):
    """Fuse frames into a point cloud, a support plane and object blobs.

    All frames are assumed to show the same scene; frames taken at different
    times are reconciled by letting a newer view remove what it sees through.
    """
    import dataclasses
    p = dict(DEFAULTS)
    unknown = set(overrides) - set(p)
    if unknown:
        raise TypeError('unknown fusion parameters: %s' % sorted(unknown))
    p.update(overrides)
    if not frames:
        raise ValueError('no frames')
    if len(frames) > 64:
        raise ValueError('at most 64 frames per fusion')
    if len({f.frame_id for f in frames}) != len(frames):
        raise ValueError('frame ids must be unique')
    frames = list(frames)
    state = _build(frames, p)
    alignment = [None] * len(frames)
    if p['plane_align'] and len(frames) > 1 and state['plane'] is not None:
        counts = [int((np.abs(state['plane'].height(pf[0])) < p['plane_tolerance_m']).sum()) if len(pf[0]) else 0
                  for pf in state['per_frame']]
        ids = [f.frame_id for f in frames]
        ref = ids.index(p['reference_frame_id']) if p['reference_frame_id'] in ids else int(np.argmax(counts))
        ref_pts = state['per_frame'][ref][0]
        found = _find_plane(ref_pts, p, frames[ref].T_base_cam[:3, 3]) if len(ref_pts) else (None, None)
        if found[0] is not None:
            aligned, changed = [], False
            for i, f in enumerate(frames):
                if i == ref:
                    alignment[i] = {'applied': False, 'reference': True}
                    aligned.append(f)
                    continue
                C, info = _plane_correction(state['per_frame'][i][0], found[0], p) if len(state['per_frame'][i][0]) \
                    else (None, {'applied': False, 'reason': 'no points'})
                alignment[i] = info
                if C is not None:
                    changed = True
                    aligned.append(dataclasses.replace(f, T_base_cam=C @ f.T_base_cam,
                                                       robot_boxes=[(C @ T, lo, hi) for T, lo, hi in f.robot_boxes]))
                else:
                    aligned.append(f)
            if changed:
                frames = aligned
                state = _build(frames, p)
    warnings, summaries = state['warnings'], state['summaries']
    pts, colors, mask, keys, flagged = state['pts'], state['colors'], state['mask'], state['keys'], state['flagged']
    plane, plane_inl = state['plane'], state['plane_inl']
    for i, s in enumerate(summaries):
        s['plane_alignment'] = alignment[i]
        if alignment[i] and alignment[i].get('reason', '').startswith('disagreement'):
            warnings.append('view %s disagrees with the reference view about the support plane (tilt %.2f deg, shift %.1f mm): '
                            'not corrected' % (s['frame_id'], alignment[i]['tilt_deg'], alignment[i]['shift_m'] * 1000))
    if len(pts) == 0:
        return FusionResult(pts, colors, mask, None, [], summaries, _public_params(p), warnings + ['no valid depth'],
                            used_frames=frames)
    span = max(f.time_s for f in frames) - min(f.time_s for f in frames)
    if span > p['static_window_s']:
        warnings.append('frames span %.1f s; the result assumes nothing moved except what newer views contradict' % span)
    if not all(f.robot_boxes for f in frames):
        warnings.append('no robot-body filter on some frames: parts of the robot may appear as blobs')

    blobs, blob_of_point = [], np.full(len(pts), -1, dtype=np.int64)
    if plane is None:
        warnings.append('no support plane found; blobs not computed')
    else:
        # Noise of each view measured on the plane; a voxel is as trustworthy as the best view that measured it.
        sigma = np.full(len(pts), np.inf)
        coeffs = []
        for i, (fp, fz, table) in enumerate(state['per_frame']):
            c = _noise_coefficient(fp, fz, plane) if len(fp) else None
            coeffs.append(c)
        known = [c for c in coeffs if c is not None]
        for i, (fp, fz, table) in enumerate(state['per_frame']):
            c = coeffs[i] if coeffs[i] is not None else (max(known) if known else 0.0)
            summaries[i]['depth_noise_sigma_at_1m_m'] = None if coeffs[i] is None else round(coeffs[i], 5)
            if not len(table[0]):
                continue
            pos = np.searchsorted(keys, table[0])
            pos[pos >= len(keys)] = len(keys) - 1
            hit = keys[pos] == table[0]
            np.minimum.at(sigma, pos[hit], c * table[4][hit] ** 2)
        sigma[~np.isfinite(sigma)] = 0.0
        min_height = np.maximum(p['object_min_height_m'], p['noise_k'] * sigma)
        if np.median(min_height) > 1.5 * p['object_min_height_m']:
            warnings.append('depth noise is high: over most of the scene, things lower than about %.0f mm cannot be told '
                            'from the support surface; a closer view lowers this' % (np.median(min_height) * 1000))
        u, v = g.plane_basis(plane.normal)
        uv = np.stack([pts @ u, pts @ v], axis=1)
        hull = g.convex_hull_2d(uv[plane_inl])
        h = plane.height(pts)
        cand = (h > min_height) & (h < p['object_max_height_m']) & g.inside_convex(uv, hull, 0.0)
        idx = np.nonzero(cand)[0]
        if len(idx):
            cells = g.voxel_index(pts[idx], p['cluster_cell_m'])
            ucell, inv = np.unique(cells, axis=0, return_inverse=True)
            labels = g.connected_components(ucell)[inv.ravel()]
            order = 0
            for lab in range(labels.max() + 1):
                member = idx[labels == lab]
                if len(member) < p['min_blob_voxels']:
                    break                                   # labels are ordered by size
                if order >= p['max_blobs']:
                    warnings.append('more than %d blobs; smaller ones omitted' % p['max_blobs'])
                    break
                blobs.append(_describe(order, member, frames, pts, colors, mask, flagged, plane, uv, h, p))
                blob_of_point[member] = order
                order += 1
    return FusionResult(points=pts, colors=colors, view_mask=mask, plane=plane, blobs=blobs, frames=summaries,
                        params=_public_params(p), warnings=warnings, blob_of_point=blob_of_point, used_frames=frames)


def _build(frames, p):
    """Back-project, voxelise, merge, carve and find the plane for the given camera poses."""
    warnings, summaries, tables, per_frame = [], [], [], []
    for f in frames:
        pts, colors, valid, robot, z = _frame_points(f, p)
        if len(pts) == 0:
            table = (np.zeros(0, dtype=np.int64), np.zeros((0, 3)), None if colors is None else np.zeros((0, 3)),
                     np.zeros(0), np.zeros(0))
            warnings.append('frame %s contributed no points' % f.frame_id)
        else:
            table = _voxelize(pts, colors, p['voxel_m'], z)
        tables.append(table)
        per_frame.append((pts, z, table))
        summaries.append({'frame_id': f.frame_id, 'camera': f.camera, 'time_s': float(f.time_s),
                          'pose_source': f.pose_source, 'valid_depth_fraction': round(valid, 4),
                          'points_used': int(len(pts)), 'points_dropped_as_robot': robot,
                          'robot_filter': bool(f.robot_boxes), 'voxels': int(len(table[0])),
                          'camera_position_m': [round(float(v), 4) for v in f.T_base_cam[:3, 3]]})
    if any(t[2] is None for t in tables) and any(t[2] is not None for t in tables):
        tables = [(t[0], t[1], None, t[3], t[4]) for t in tables]
    keys, pts, colors, mask = _merge(tables)
    flagged = np.zeros(len(pts), dtype=bool)
    if len(frames) > 1 and len(pts):
        remove, flagged = _carve(frames, pts, mask, p)
        if remove.any():
            warnings.append('%d fused points removed: a newer view sees through them (scene changed between captures)'
                            % int(remove.sum()))
            keys, pts, mask = keys[~remove], pts[~remove], mask[~remove]
            colors = colors[~remove] if colors is not None else None
            flagged = flagged[~remove]
    for i, s in enumerate(summaries):
        seen = (mask >> np.uint64(i)) & np.uint64(1) == 1
        s['voxels_only_this_view'] = int((mask[seen] == np.uint64(1 << i)).sum())
    plane, plane_inl = (None, None)
    if len(pts):
        plane, plane_inl = _find_plane(pts, p, np.mean([f.T_base_cam[:3, 3] for f in frames], axis=0))
    return {'warnings': warnings, 'summaries': summaries, 'per_frame': per_frame, 'keys': keys, 'pts': pts,
            'colors': colors, 'mask': mask, 'flagged': flagged, 'plane': plane, 'plane_inl': plane_inl}


def _describe(blob_id, member, frames, pts, colors, mask, flagged, plane, uv, h, p):
    bp = pts[member]
    centre2 = uv[member].mean(axis=0)
    d2 = uv[member] - centre2
    cov = d2.T @ d2 / max(len(d2), 1)
    w, vec = np.linalg.eigh(cov)
    major = vec[:, 1]
    if major[0] < 0:
        major = -major
    minor = np.array([-major[1], major[0]])
    long_, short_ = np.ptp(d2 @ major), np.ptp(d2 @ minor)
    views, directions = {}, []
    centre = bp.mean(axis=0)
    for i, f in enumerate(frames):
        bit = (mask[member] >> np.uint64(i)) & np.uint64(1) == 1
        status = _view_status(f, bit, bp, p)
        views[f.frame_id] = {'camera': f.camera, 'status': status, 'voxels': int(bit.sum())}
        if status == 'seen':
            d = f.T_base_cam[:3, 3] - centre
            d = d / max(np.linalg.norm(d), 1e-9)
            # The same camera in the same place twice is one viewpoint, not two.
            if all(np.degrees(np.arccos(np.clip(d @ e, -1, 1))) > p['distinct_view_deg'] for e in directions):
                directions.append(d)
    n_seen = len(directions)
    residual = _cross_view_residual(frames, mask[member], bp, p) if n_seen > 1 else None
    notes = []
    if n_seen == 1:
        notes.append('seen from one viewpoint only: far side and exact extent are unknown')
    if w[1] > 0 and w[0] / w[1] > 0.7:
        notes.append('footprint is nearly round or square: yaw is not meaningful')
    if flagged[member].mean() > 0.3:
        notes.append('another same-moment view sees past much of this blob: thin, glossy or noisy surface')
    return Blob(blob_id=blob_id, centroid=bp.mean(axis=0), box_lo=bp.min(axis=0), box_hi=bp.max(axis=0),
                height_m=float(h[member].max()), footprint_yaw=float(np.arctan2(major[1], major[0])),
                footprint_size=np.array([long_, short_]), voxels=int(len(member)),
                mean_rgb=None if colors is None else colors[member].mean(axis=0),
                views=views, viewpoints=n_seen, cross_view_residual_m=residual,
                confidence=_confidence(len(member), n_seen, residual), notes=notes)


def _public_params(p):
    return {k: (list(v) if isinstance(v, (tuple, np.ndarray)) else v) for k, v in p.items()}
