"""Geometry helpers: pinhole projection, rigid transforms, voxel keys, planes,
connected components, convex hulls. Pure NumPy."""
import numpy as np

_OFF = 1 << 20          # voxel index offset; +-2**20 voxels around the origin
_BITS = 21


# ---------------------------------------------------------------- transforms
def quat_xyzw_to_matrix(q):
    x, y, z, w = [float(v) for v in q]
    n = x * x + y * y + z * z + w * w
    if n == 0:
        raise ValueError('zero quaternion')
    s = 2.0 / n
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def matrix_to_quat_xyzw(R):
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(R[i, i] - R[j, j] - R[k, k] + 1.0, 1e-18)) * 2
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def pose_to_matrix(xyz_xyzw):
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_to_matrix(xyz_xyzw[3:7])
    T[:3, 3] = xyz_xyzw[:3]
    return T


def matrix_to_pose(T):
    return np.concatenate([T[:3, 3], matrix_to_quat_xyzw(T[:3, :3])])


def invert(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def rotation_angle(R):
    return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def transform(T, points):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def look_at(eye, target, up=(0.0, 0.0, 1.0), roll=0.0):
    """Camera pose (OpenCV optical axes) at `eye` looking at `target`.

    With roll = 0 the image "up" direction is as close to `up` as the view
    direction allows; roll rotates the image about the optical axis.
    """
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    z = target - eye
    n = np.linalg.norm(z)
    if n < 1e-9:
        raise ValueError('eye and target coincide')
    z /= n
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:           # looking straight along `up`
        x = np.cross(z, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(x) < 1e-6:
            x = np.cross(z, np.array([1.0, 0.0, 0.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    if roll:
        c, s = np.cos(roll), np.sin(roll)
        x, y = c * x + s * y, -s * x + c * y
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


# ---------------------------------------------------------------- pinhole
def valid_depth_mask(depth, depth_min, depth_max, edge_jump_ratio=0.0):
    d = np.asarray(depth, dtype=np.float64)
    ok = np.isfinite(d) & (d > depth_min) & (d < depth_max)
    if edge_jump_ratio and edge_jump_ratio > 0:
        # Drop pixels next to a depth discontinuity ("flying pixels" on real sensors).
        dd = np.where(ok, d, np.nan)
        jump = np.zeros(d.shape, dtype=bool)
        a = np.abs(dd[:, 1:] - dd[:, :-1]) > edge_jump_ratio * np.fmin(dd[:, 1:], dd[:, :-1])
        jump[:, 1:] |= a
        jump[:, :-1] |= a
        b = np.abs(dd[1:, :] - dd[:-1, :]) > edge_jump_ratio * np.fmin(dd[1:, :], dd[:-1, :])
        jump[1:, :] |= b
        jump[:-1, :] |= b
        ok &= ~jump
    return ok


def backproject(depth, K, mask=None):
    """Pixels with valid depth -> (N, 3) camera-frame points and their (v, u) indices."""
    d = np.asarray(depth, dtype=np.float64)
    if mask is None:
        mask = np.isfinite(d) & (d > 0)
    v, u = np.nonzero(mask)
    z = d[v, u]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], axis=1), v, u


def project(points_cam, K):
    """Camera-frame points -> pixel (u, v) floats and depth z. z <= 0 is behind the camera."""
    p = np.asarray(points_cam, dtype=np.float64)
    z = p[:, 2]
    safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = K[0, 0] * p[:, 0] / safe + K[0, 2]
    v = K[1, 1] * p[:, 1] / safe + K[1, 2]
    return u, v, z


def min_filter(depth, radius):
    """Smallest valid depth in a (2r+1)^2 window; invalid pixels are ignored."""
    d = np.where(np.isfinite(depth) & (depth > 0), depth, np.inf).astype(np.float64)
    out = d.copy()
    h, w = d.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
            xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
            out[yd, xd] = np.minimum(out[yd, xd], d[ys, xs])
    return out


def max_filter(depth, radius):
    d = np.where(np.isfinite(depth) & (depth > 0), depth, -np.inf).astype(np.float64)
    out = d.copy()
    h, w = d.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
            xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
            out[yd, xd] = np.maximum(out[yd, xd], d[ys, xs])
    return out


# ---------------------------------------------------------------- voxels
def voxel_index(points, voxel):
    return np.floor(np.asarray(points) / voxel).astype(np.int64)

def pack(ijk):
    a = ijk + _OFF
    if a.size and (a.min() < 0 or a.max() >= (1 << _BITS)):
        raise ValueError('point outside the voxel index range')
    out = a[..., 0]
    for c in range(1, a.shape[-1]):
        out = (out << _BITS) | a[..., c]
    return out


def unpack(keys, dims=3):
    cols = []
    k = np.asarray(keys).copy()
    for _ in range(dims):
        cols.append((k & ((1 << _BITS) - 1)) - _OFF)
        k = k >> _BITS
    return np.stack(cols[::-1], axis=-1)


def connected_components(ijk):
    """Label unique integer cells (any dimension) that touch by face, edge or corner.

    Returns labels 0..n-1 ordered by decreasing size.
    """
    ijk = np.asarray(ijk, dtype=np.int64)
    n, dims = ijk.shape
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    keys = pack(ijk)
    order = np.argsort(keys)
    skeys = keys[order]
    offsets = np.array(np.meshgrid(*[[-1, 0, 1]] * dims, indexing='ij')).reshape(dims, -1).T
    offsets = offsets[[tuple(o) > (0,) * dims for o in offsets]]      # half of the neighbourhood
    ea, eb = [], []
    for off in offsets:
        target = pack(ijk + off)
        pos = np.searchsorted(skeys, target)
        pos[pos >= n] = n - 1
        hit = skeys[pos] == target
        ea.append(np.nonzero(hit)[0])
        eb.append(order[pos[hit]])
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    label = np.arange(n)
    while True:
        low = np.minimum(label[ea], label[eb])
        new = label.copy()
        np.minimum.at(new, ea, low)
        np.minimum.at(new, eb, low)
        new = new[new]                       # pointer jumping
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    _, inv, counts = np.unique(label, return_inverse=True, return_counts=True)
    rank = np.empty(len(counts), dtype=np.int64)
    rank[np.argsort(-counts, kind='stable')] = np.arange(len(counts))
    return rank[inv]


# ---------------------------------------------------------------- planes
def fit_plane_svd(points):
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    n = vt[2]
    return n, float(n @ c)


def find_plane_with_up(points, up, tolerance, bin_m=0.002, peak_fraction=0.4, height_range=None):
    """Dominant level surface along a known up direction.

    Among height-histogram peaks holding at least `peak_fraction` of the
    largest peak, the highest one is taken (a work surface sits above the
    floor), then refined by least squares. Returns (normal, offset, inlier mask).
    """
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    h = points @ up
    sel = np.ones(len(h), dtype=bool) if height_range is None else (h >= height_range[0]) & (h <= height_range[1])
    if sel.sum() < 50:
        return None
    lo = h[sel].min()
    bins = np.floor((h[sel] - lo) / bin_m).astype(np.int64)
    hist = np.bincount(bins).astype(np.float64)
    smooth = np.convolve(hist, np.ones(3), mode='same')
    peaks = [i for i in range(len(smooth)) if smooth[i] >= peak_fraction * smooth.max()
             and smooth[i] >= smooth[max(i - 1, 0)] and smooth[i] >= smooth[min(i + 1, len(smooth) - 1)]]
    h0 = lo + (max(peaks) + 0.5) * bin_m
    normal, offset = up, h0
    inl = np.abs(h - h0) < 3 * tolerance
    for _ in range(3):
        if inl.sum() < 50:
            return None
        n, d = fit_plane_svd(points[inl])
        if n @ up < 0:
            n, d = -n, -d
        if n @ up < 0.9:                      # refit ran away from the level surface
            break
        normal, offset = n, d
        inl = np.abs(points @ normal - offset) < tolerance
    return normal, offset, inl


def find_plane_ransac(points, tolerance, iterations=300, seed=0):
    """Largest plane by inlier count when no up direction is known."""
    rng = np.random.default_rng(seed)
    n_pts = len(points)
    if n_pts < 50:
        return None
    sub = points if n_pts <= 20000 else points[rng.choice(n_pts, 20000, replace=False)]
    best, best_count = None, 0
    for _ in range(iterations):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n /= ln
        count = int((np.abs(sub @ n - n @ a) < tolerance).sum())
        if count > best_count:
            best, best_count = (n, float(n @ a)), count
    if best is None:
        return None
    normal, offset = best
    inl = np.abs(points @ normal - offset) < tolerance
    for _ in range(2):
        if inl.sum() < 50:
            return None
        normal, offset = fit_plane_svd(points[inl])
        inl = np.abs(points @ normal - offset) < tolerance
    return normal, offset, inl


def plane_basis(normal, prefer_x=(1.0, 0.0, 0.0)):
    """Two unit vectors spanning the plane; u is the projection of `prefer_x`."""
    n = normal / np.linalg.norm(normal)
    u = np.asarray(prefer_x, dtype=np.float64) - (np.asarray(prefer_x) @ n) * n
    if np.linalg.norm(u) < 1e-6:
        u = np.array([0.0, 1.0, 0.0]) - n[1] * n
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def convex_hull_2d(points):
    """Andrew's monotone chain; returns hull vertices counter-clockwise.

    Above 2000 points the input is first thinned to the lowest and highest point of each
    of 1000 columns, so the hull can fall short of the exact one by up to one column
    width (a thousandth of the x extent)."""
    pts = np.unique(np.round(np.asarray(points, dtype=np.float64), 6), axis=0)
    if len(pts) < 3:
        return pts
    if len(pts) > 2000:
        col = np.floor((pts[:, 0] - pts[:, 0].min()) / max(np.ptp(pts[:, 0]) / 1000.0, 1e-9)).astype(np.int64)
        order = np.lexsort((pts[:, 1], col))
        first = np.concatenate([[True], col[order][1:] != col[order][:-1]])
        last = np.concatenate([first[1:], [True]])
        pts = np.unique(pts[order][first | last], axis=0)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))].tolist()

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out
    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def inside_convex(points, hull, margin=0.0):
    """True where 2D points lie inside the counter-clockwise hull grown by `margin`."""
    pts = np.asarray(points, dtype=np.float64)
    if len(hull) < 3:
        return np.zeros(len(pts), dtype=bool)
    ok = np.ones(len(pts), dtype=bool)
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        e = b - a
        ln = np.linalg.norm(e)
        if ln < 1e-12:
            continue
        cross = (e[0] * (pts[:, 1] - a[1]) - e[1] * (pts[:, 0] - a[0])) / ln
        ok &= cross >= -margin
    return ok


def points_in_boxes(points, boxes):
    """True for points inside any oriented box (T_base_box, lo, hi)."""
    inside = np.zeros(len(points), dtype=bool)
    for T, lo, hi in boxes:
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        world = corners @ T[:3, :3].T + T[:3, 3]
        near = np.nonzero(np.all((points >= world.min(axis=0)) & (points <= world.max(axis=0)), axis=1))[0]
        if not len(near):
            continue
        local = (points[near] - T[:3, 3]) @ T[:3, :3]
        inside[near[np.all((local >= lo) & (local <= hi), axis=1)]] = True
    return inside
