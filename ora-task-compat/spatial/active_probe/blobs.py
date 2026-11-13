"""Table plane and object blobs from depth (NumPy only). Blobs are estimates: clusters of points above the plane."""
import numpy as np
from frames import Blob, TablePlane
from registration import fit_plane_ransac


def table_from_world_points(P, rng=None, thresh=0.004):
    """Fit the supporting plane in world coordinates (normal within 20 deg of +z)."""
    rng = rng or np.random.default_rng(0)
    sub = P[rng.choice(len(P), min(len(P), 20000), replace=False)]
    # fit_plane_ransac orients the normal toward the origin; shift so the origin is well above the table
    shift = np.array([0., 0., sub[:, 2].max() + 1.])
    fit = fit_plane_ransac(sub - shift, rng, thresh=thresh, up_hint=np.array([0., 0., 1.]), max_tilt_deg=20.)
    if fit is None: return None
    n, d, inl, rms = fit
    return TablePlane(n=n, d=float(d - n @ shift), inlier_rms_m=rms)


def extract_blobs(P, table, min_height=0.006, max_height=0.40, cell=0.005, min_points=40, bounds_xy=None):
    """Cluster points above the table into blobs with 8-connected components on a top-down grid.

    Objects that touch or overlap in the top-down view come out as ONE blob; that is exactly the ambiguity an
    active probe can resolve.  Returns a list of Blob sorted by size.
    """
    h = table.height(P)
    m = (h > min_height) & (h < max_height)
    if bounds_xy is not None:
        (x0, x1), (y0, y1) = bounds_xy
        m &= (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
    Q = P[m]
    if len(Q) < min_points: return []
    lo = Q[:, :2].min(0); ij = np.floor((Q[:, :2] - lo) / cell).astype(int)
    shape = ij.max(0) + 1
    occ = np.zeros(shape, bool); occ[ij[:, 0], ij[:, 1]] = True
    lab = np.zeros(shape, int); cur = 0
    for seed in zip(*np.nonzero(occ)):
        if lab[seed]: continue
        cur += 1; stack = [seed]; lab[seed] = cur
        while stack:
            a, b = stack.pop()
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    x, y = a + da, b + db
                    if 0 <= x < shape[0] and 0 <= y < shape[1] and occ[x, y] and not lab[x, y]:
                        lab[x, y] = cur; stack.append((x, y))
    pl = lab[ij[:, 0], ij[:, 1]]
    out = [Blob(f'blob-{k:02d}', Q[pl == k]) for k in range(1, cur + 1) if (pl == k).sum() >= min_points]
    out.sort(key=lambda b: -len(b.points_world))
    for i, b in enumerate(out): b.blob_id = f'blob-{i:02d}'
    return out


def footprint(blob, table):
    """Top-down footprint: centroid, principal axes and extents on the table plane, and height."""
    P = blob.points_world; h = table.height(P)
    xy = P[:, :2]; c = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - c).T) + 1e-12 * np.eye(2))
    major = V[:, 1]; minor = V[:, 0]
    a = (xy - c) @ major; b = (xy - c) @ minor
    return {'center_xy': c, 'major_axis': major, 'minor_axis': minor, 'length_m': float(np.ptp(a)), 'width_m': float(np.ptp(b)),
            'height_m': float(np.percentile(h, 99)), 'top_z': float(np.percentile(P[:, 2], 99)), 'base_z': float(np.percentile(P[:, 2], 99) - np.percentile(h, 99))}
