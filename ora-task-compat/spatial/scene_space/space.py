"""The scene space: incremental fusion of RGB-D snapshots into one persistent estimate.

What it keeps (all estimates, all from this run's own sensors):
  * the table plane,
  * a voxel grid above the table with three states: unseen / free / occupied,
  * "blobs": connected lumps of occupied space with a persistent id, position, size,
    orientation, last time seen, and whether they were seen to change,
  * which voxels are the robot itself right now (never reconstructed as objects).

NumPy + stdlib only; no simulator imports.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .frames import ArmState, CameraFrame, Snapshot
from .geometry import backproject, fit_plane_ransac, oriented_extent_xy, project

UNSEEN, FREE, OCC = 0, 1, 2


@dataclass
class SpaceConfig:
    voxel_m: float = 0.008
    base_above_table_m: float = 0.003      # first voxel layer starts this far above the plane
    height_m: float = 0.45                 # grid height above the table
    xy_pad_m: float = 0.0
    xy_limits: Optional[tuple] = None      # ((xmin, xmax), (ymin, ymax)) overrides the table extent
    table_z: Optional[float] = None        # declared table height; None = fit from the first snapshot
    table_camera: Optional[str] = None     # camera used for the plane fit (default: first fixed one)
    hit_min_points: int = 2
    free_margin_m: float = 0.001           # measured surface must be this far beyond a voxel to call it empty
    robot_inflate_m: float = 0.016
    min_blob_voxels: int = 3
    stride: int = 1
    max_range_m: float = 3.0
    relocate_max_m: float = 0.45           # a vanished blob may be re-identified this far away
    moved_min_m: float = 0.012             # centroid shift that counts as "moved"
    moved_iou_max: float = 0.45            # or footprint overlap below this
    change_min_voxels: int = 3             # voxels that must be vacated / newly entered to count as a change
    change_min_fraction: float = 0.15
    mount_zone_m: float = 0.06             # lumps this close (xy) to an arm's base link are the robot's mount


@dataclass
class Blob:
    """One lump of occupied space.  Every number is an estimate."""
    id: int
    centroid: np.ndarray            # world xyz of the occupied volume
    box_centre_xy: np.ndarray       # centre of the oriented footprint box
    length_m: float                 # footprint long side
    width_m: float                  # footprint short side
    yaw_rad: float                  # direction of the long side, (-pi/2, pi/2]
    height_m: float                 # top above the table
    base_m: float                   # lowest occupied point above the table (0 = resting on it)
    n_voxels: int
    footprint_m2: float
    aabb_min: np.ndarray
    aabb_max: np.ndarray
    first_seq: int
    last_seen_seq: int              # last snapshot in which a real part of it was measured
    last_seen_stamp_s: float
    cameras: List[str]
    hidden_fraction: float          # share of its sides bordering unseen space (true extent may be larger)
    pos_sigma_m: float
    near_robot: bool                # touches the robot's current volume (may be held, or a masking leak)
    status: str = "present"         # present | stale (not re-observed) | gone
    kind: str = "object"            # object | robot_mount (fixed structure under / around an arm base)
    parent_id: Optional[int] = None  # the lump this one split off from, if any
    moved_count: int = 0
    colour: Optional[List[int]] = None
    voxels: Optional[np.ndarray] = field(default=None, repr=False)   # flat voxel indices (measured + assumed fill)
    occ_voxels: Optional[np.ndarray] = field(default=None, repr=False)  # the measured-surface subset

    def to_json(self, table_z, now_seq=None, now_stamp=None, digits=3):
        r = lambda v: [round(float(x), digits) for x in v]
        out = {
            "id": self.id, "status": self.status, "kind": self.kind,
            "centre_m": r(self.centroid), "footprint_centre_xy_m": r(self.box_centre_xy),
            "size_lwh_m": r([self.length_m, self.width_m, self.height_m]),
            "yaw_deg": round(float(np.degrees(self.yaw_rad)), 1),
            "top_z_m": round(float(table_z + self.height_m), digits),
            "base_above_table_m": round(float(self.base_m), digits),
            "position_uncertainty_m": round(float(self.pos_sigma_m), digits),
            "hidden_side_fraction": round(float(self.hidden_fraction), 2),
            "cameras": self.cameras, "first_seq": self.first_seq, "last_seen_seq": self.last_seen_seq,
            "near_robot": self.near_robot, "moved_count": self.moved_count, "n_voxels": self.n_voxels,
        }
        if now_stamp is not None:
            out["seconds_since_seen"] = round(float(now_stamp - self.last_seen_stamp_s), 2)
        if self.colour is not None:
            out["mean_rgb"] = self.colour
        return out


def _components(coords):
    """26-connected components of integer voxel coordinates (N,3) -> labels (N,) 0..k-1."""
    n = len(coords)
    if n == 0:
        return np.zeros(0, np.int64)
    c = coords.astype(np.int64)
    c = c - c.min(0)
    dims = c.max(0) + 3
    key = ((c[:, 0] + 1) * dims[1] + (c[:, 1] + 1)) * dims[2] + (c[:, 2] + 1)
    order = np.argsort(key)
    skey = key[order]
    lab = np.arange(n)
    ea, eb = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                off = (dx * dims[1] + dy) * dims[2] + dz
                if off <= 0:
                    continue
                pos = np.searchsorted(skey, key + off)
                pos[pos >= n] = n - 1
                hit = skey[pos] == key + off
                ea.append(np.nonzero(hit)[0])
                eb.append(order[pos[hit]])
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    while True:
        m = np.minimum(lab[ea], lab[eb])
        new = lab.copy()
        np.minimum.at(new, ea, m)
        np.minimum.at(new, eb, m)
        new = new[new]
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    _, inv = np.unique(lab, return_inverse=True)
    return inv


class SceneSpace:
    def __init__(self, config: Optional[SpaceConfig] = None):
        self.cfg = config or SpaceConfig()
        self.table = None            # dict(z, normal, rms_m, source, extent)
        self.origin = None
        self.shape = None
        self.state = None            # int8 grid
        self.last_evidence_seq = None
        self.cam_bits = None         # uint8 bitmask of cameras that have measured a surface in the voxel
        self.colour = None           # uint8 (.., 3) last colour measured
        self.label = None            # int32 grid: blob id of solid voxels (0 = none)
        self.robot_mask = None       # bool grid: robot volume at the last snapshot
        self.prev_state = None       # state grid before the last snapshot was fused
        self.mount_cols = None       # bool (nx, ny): columns in an arm's mount zone
        self.blobs: Dict[int, Blob] = {}
        self.gone: List[Blob] = []
        self.next_id = 1
        self.seq = -1
        self.stamp = 0.0
        self.cameras: List[str] = []
        self.robot_arms: Dict[str, ArmState] = {}
        self.timing: List[dict] = []
        self.notes: List[str] = []

    # ------------------------------------------------------------------ grid
    def _init_grid(self, snapshot, kin):
        cfg = self.cfg
        frame = None
        for f in snapshot.frames:
            if cfg.table_camera and f.camera == cfg.table_camera:
                frame = f
        if frame is None:
            fixed = [f for f in snapshot.frames if f.pose_source == "fixed_calibration"]
            frame = (fixed or snapshot.frames)[0]
        pts, _ = backproject(frame.depth_m, frame.K, frame.T_world_cam, stride=max(2, cfg.stride),
                             bottom_rows_invalid=frame.bottom_rows_invalid, max_range_m=cfg.max_range_m)
        robot_pts = self._robot_points(snapshot.arms, kin)
        if len(robot_pts) and len(pts):          # drop points on the robot before fitting
            keep = self._far_from(pts, robot_pts, 0.03)
            pts = pts[keep]
        fit = None
        if cfg.table_z is None:
            # the supporting surface is the largest near-horizontal plane; ignore the floor by
            # taking the highest plane among the two largest candidates.
            cand = []
            rest = pts
            for _ in range(2):
                f = fit_plane_ransac(rest)
                if f is None or f["inliers"].sum() < 0.05 * len(pts):
                    break
                cand.append((f, rest[f["inliers"]]))
                rest = rest[~f["inliers"]]
            if not cand:
                raise ValueError("no near-horizontal plane found for the table")
            fit, inl = max(cand, key=lambda c: -c[0]["d"] / c[0]["normal"][2])
            z = float(np.median(inl[:, 2]))
            tilt = float(np.degrees(np.arccos(np.clip(fit["normal"][2], -1, 1))))
            self.table = {"z": z, "normal": fit["normal"].tolist(), "tilt_deg": tilt, "rms_m": fit["rms"],
                          "source": "plane fit on %s depth, snapshot %s" % (frame.camera, snapshot.snapshot_id),
                          "inlier_points": int(len(inl))}
            if tilt > 2.0:
                self.notes.append("table plane tilted %.1f deg from world z; grid assumes a level table" % tilt)
        else:
            z = float(cfg.table_z)
            inl = pts[np.abs(pts[:, 2] - z) < 0.006]
            self.table = {"z": z, "normal": [0, 0, 1], "tilt_deg": 0.0, "rms_m": float("nan"),
                          "source": "declared table height", "inlier_points": int(len(inl))}
        if cfg.xy_limits is not None:
            (x0, x1), (y0, y1) = cfg.xy_limits
        else:
            if len(inl) < 100:
                raise ValueError("table extent cannot be estimated: too few plane points")
            x0, x1 = np.percentile(inl[:, 0], [0.2, 99.8])
            y0, y1 = np.percentile(inl[:, 1], [0.2, 99.8])
            x0, x1, y0, y1 = x0 - cfg.xy_pad_m, x1 + cfg.xy_pad_m, y0 - cfg.xy_pad_m, y1 + cfg.xy_pad_m
        self.table["extent_xy_m"] = [[round(float(x0), 3), round(float(x1), 3)], [round(float(y0), 3), round(float(y1), 3)]]
        v = cfg.voxel_m
        # with stated depth noise the first layer must start above the table's own scatter
        sig = max((f.depth_sigma_m for f in snapshot.frames), default=0.0)
        if sig > 0:
            reach = float(np.percentile(np.linalg.norm(inl - frame.T_world_cam[:3, 3], axis=1), 90)) if len(inl) else 1.0
            lift = 3.0 * sig * reach ** 2
            if lift > cfg.base_above_table_m:
                self.notes.append("stated depth noise %.1f mm at 1 m: first voxel layer raised from %.0f to %.0f mm above the table"
                                  % (sig * 1e3, cfg.base_above_table_m * 1e3, lift * 1e3))
                cfg.base_above_table_m = lift
                cfg.hit_min_points = max(cfg.hit_min_points, 3)
        self.origin = np.array([x0, y0, z + cfg.base_above_table_m])
        self.shape = (int(np.ceil((x1 - x0) / v)), int(np.ceil((y1 - y0) / v)), int(np.ceil(cfg.height_m / v)))
        self.state = np.zeros(self.shape, np.int8)
        self.last_evidence_seq = np.full(self.shape, -1, np.int32)
        self.cam_bits = np.zeros(self.shape, np.uint8)
        self.colour = np.zeros(self.shape + (3,), np.uint8)
        self.label = np.zeros(self.shape, np.int32)
        self.robot_mask = np.zeros(self.shape, bool)
        ii, jj, kk = np.meshgrid(*[np.arange(s) for s in self.shape], indexing="ij")
        self._centres = (np.stack([ii, jj, kk], -1).reshape(-1, 3) + 0.5) * v + self.origin

    def voxel_index(self, pts):
        """World points -> (ijk (N,3) int, inside (N,) bool)."""
        ijk = np.floor((np.asarray(pts, float) - self.origin) / self.cfg.voxel_m).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < np.array(self.shape)), axis=1)
        return ijk, inside

    def flat(self, ijk):
        return (ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.shape[2] + ijk[:, 2]

    def unflat(self, flat):
        k = flat % self.shape[2]
        j = (flat // self.shape[2]) % self.shape[1]
        i = flat // (self.shape[1] * self.shape[2])
        return np.stack([i, j, k], 1)

    def centres_of(self, flat):
        return (self.unflat(flat) + 0.5) * self.cfg.voxel_m + self.origin

    # ----------------------------------------------------------------- robot
    @staticmethod
    def _robot_points(arms, kin, base_only=False):
        out = []
        for name, arm in (arms or {}).items():
            k = (kin or {}).get(name)
            if k is None or arm.joint_q is None or k.T_world_base is None:
                continue
            p, _, _ = k.world_points(arm.joint_q, arm.finger_q, links=[k.model.root] if base_only else None)
            out.append(p)
        return np.concatenate(out) if out else np.zeros((0, 3))

    def _mount_columns(self, arms, kin):
        """Columns within mount_zone of an arm's base link: structure there is the robot's own mount."""
        cols = np.zeros(self.shape[:2], bool)
        pts = self._robot_points(arms, kin, base_only=True)
        if not len(pts):
            return cols
        v = self.cfg.voxel_m
        r = int(np.ceil(self.cfg.mount_zone_m / v))
        ij = np.unique(np.floor((pts[:, :2] - self.origin[:2]) / v).astype(np.int64), axis=0)
        rng = np.arange(-r, r + 1)
        offs = np.array([[a, b] for a in rng for b in rng if a * a + b * b <= r * r])
        allc = (ij[:, None, :] + offs[None]).reshape(-1, 2)
        ok = (allc[:, 0] >= 0) & (allc[:, 0] < self.shape[0]) & (allc[:, 1] >= 0) & (allc[:, 1] < self.shape[1])
        cols[allc[ok, 0], allc[ok, 1]] = True
        return cols

    @staticmethod
    def _far_from(pts, ref, radius):
        """True for pts farther than `radius` from every ref point (coarse hash grid)."""
        cell = radius
        offs = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
        rk = (np.floor(ref / cell).astype(np.int64)[:, None, :] + offs[None]).reshape(-1, 3)
        pk = np.floor(pts / cell).astype(np.int64)
        lo = np.minimum(rk.min(0), pk.min(0))
        rk, pk = rk - lo, pk - lo
        dims = np.maximum(rk.max(0), pk.max(0)) + 1
        f = lambda a: (a[:, 0] * dims[1] + a[:, 1]) * dims[2] + a[:, 2]
        return ~np.isin(f(pk), np.unique(f(rk)))

    def _robot_voxels(self, arms, kin):
        mask = np.zeros(self.shape, bool)
        pts = self._robot_points(arms, kin)
        if not len(pts):
            return mask
        v = self.cfg.voxel_m
        r = int(np.ceil(self.cfg.robot_inflate_m / v))
        rng = np.arange(-r, r + 1)
        offs = np.array([[a, b, c] for a in rng for b in rng for c in rng
                         if a * a + b * b + c * c <= (self.cfg.robot_inflate_m / v + 0.5) ** 2])
        ijk = np.floor((pts - self.origin) / v).astype(np.int64)
        near = np.all((ijk >= -r) & (ijk < np.array(self.shape) + r), axis=1)
        ijk = np.unique(ijk[near], axis=0)
        if not len(ijk):
            return mask
        allv = (ijk[:, None, :] + offs[None]).reshape(-1, 3)
        ok = np.all((allv >= 0) & (allv < np.array(self.shape)), axis=1)
        allv = allv[ok]
        mask[allv[:, 0], allv[:, 1], allv[:, 2]] = True
        return mask

    # ------------------------------------------------------------- integrate
    def integrate(self, snapshot: Snapshot, kin=None):
        """Fuse one snapshot.  `kin` maps arm name -> ArmKinematics (for masking the robot)."""
        import time
        t0 = time.perf_counter()
        first = self.state is None
        if first:
            self._init_grid(snapshot, kin)
        t1 = time.perf_counter()
        cfg, shape = self.cfg, self.shape
        nvox = int(np.prod(shape))
        robot = self._robot_voxels(snapshot.arms, kin)
        if self.mount_cols is None:
            self.mount_cols = self._mount_columns(snapshot.arms, kin)
        self.prev_state = self.state.copy()
        robot_flat = robot.reshape(-1)
        hit = np.zeros(nvox, bool)
        free = np.zeros(nvox, bool)
        cam_hits = {}
        for f in snapshot.frames:
            if f.camera not in self.cameras:
                self.cameras.append(f.camera)
            bit = np.uint8(1 << min(self.cameras.index(f.camera), 7))
            pts, (vv, uu) = backproject(f.depth_m, f.K, f.T_world_cam, stride=cfg.stride,
                                        bottom_rows_invalid=f.bottom_rows_invalid, max_range_m=cfg.max_range_m)
            ijk, inside = self.voxel_index(pts)
            fl = self.flat(ijk[inside])
            fl_ok = ~robot_flat[fl]
            cnt = np.bincount(fl[fl_ok], minlength=nvox)
            h = cnt >= cfg.hit_min_points
            hit |= h
            cam_hits[f.camera] = h
            self.cam_bits.reshape(-1)[h] |= bit
            if f.rgb is not None:
                sel = np.nonzero(inside)[0][fl_ok]
                self.colour.reshape(-1, 3)[fl[fl_ok]] = f.rgb[vv[sel], uu[sel]]
            # free space: voxels the ray passed completely through before reaching the measured surface
            u, v, z = project(self._centres, f.K, f.T_world_cam)
            hgt, wid = f.depth_m.shape
            ui, vi = np.rint(u), np.rint(v)
            inimg = (z > 0.03) & (ui >= 0) & (ui < wid) & (vi >= 0) & (vi < hgt - f.bottom_rows_invalid)
            idx = np.nonzero(inimg)[0]
            d = f.depth_m[vi[idx].astype(np.int64), ui[idx].astype(np.int64)]
            # distance (in optical Z) from the voxel centre to where this ray leaves the voxel cube:
            # the voxel is empty only if the measured surface lies beyond that exit point
            ray = self._centres[idx] - f.T_world_cam[:3, 3]
            dist = np.linalg.norm(ray, axis=1)
            exit_len = (cfg.voxel_m / 2) / (np.abs(ray).max(1) / dist)
            margin = exit_len * (z[idx] / dist) + cfg.free_margin_m + 2.0 * f.depth_sigma_m * z[idx] ** 2
            ok = np.isfinite(d) & (d > 0.02) & (z[idx] < d - margin)
            free[idx[ok]] = True
        st = self.state.reshape(-1)
        upd_occ = hit & ~robot_flat
        upd_free = free & ~hit & ~robot_flat
        st[upd_occ] = OCC
        st[upd_free] = FREE
        ev = self.last_evidence_seq.reshape(-1)
        ev[upd_occ | upd_free] = snapshot.seq
        self.robot_mask = robot
        self.seq, self.stamp = snapshot.seq, snapshot.stamp_s
        self.robot_arms = dict(snapshot.arms)
        t2 = time.perf_counter()
        self._update_blobs(upd_occ, cam_hits, snapshot)
        t3 = time.perf_counter()
        rec = {"seq": snapshot.seq, "first": first, "init_s": round(t1 - t0, 4), "fuse_s": round(t2 - t1, 4),
               "blobs_s": round(t3 - t2, 4), "total_s": round(t3 - t0, 4), "frames": len(snapshot.frames)}
        self.timing.append(rec)
        return rec

    # ----------------------------------------------------------------- blobs
    def solid_grid(self, with_stale=True):
        """Occupied voxels plus the voxels underneath them that are assumed solid.

        Two kinds of fill, both assumptions rather than measurements:
          * never-observed voxels under an occupied one (the inside of an object);
          * voxels last seen empty BEFORE the surface above them appeared (something was put
            down there since).  This second kind is only applied to lumps that are measured to
            reach the table, so an object carried in the air does not grow a column down to it.
        Returns (solid, stale) when with_stale is False: the first kind as a grid, the second
        kind as a separate candidate grid.
        """
        occ = self.state == OCC
        solid = occ.copy()
        stale = np.zeros(self.shape, bool)
        ev = self.last_evidence_seq
        above = np.zeros(self.shape[:2], bool)
        above_seq = np.full(self.shape[:2], -1, np.int32)
        for k in range(self.shape[2] - 1, -1, -1):
            layer = occ[:, :, k]
            st = self.state[:, :, k]
            free_robot = ~layer & ~self.robot_mask[:, :, k]
            fill = above & free_robot & (st == UNSEEN)
            cand = above & free_robot & (st == FREE) & (ev[:, :, k] < above_seq)
            solid[:, :, k] |= fill
            stale[:, :, k] = cand
            above_seq = np.where(layer, ev[:, :, k], np.where(fill | cand, above_seq, -1))
            above = layer | fill | cand
        if with_stale:
            return solid | stale
        return solid, stale

    def _update_blobs(self, upd_occ, cam_hits, snapshot):
        cfg = self.cfg
        solid, stale = self.solid_grid(with_stale=False)
        st_flat = self.state.reshape(-1)
        # pass 1: which lumps are measured to reach the table; only those may claim stale fill
        coords = np.argwhere(solid)
        lab = _components(coords)
        if len(coords) and stale.any():
            flat0 = self.flat(coords)
            low_occ = (coords[:, 2] <= 1) & (st_flat[flat0] == OCC)
            grounded = np.zeros(int(lab.max()) + 1, bool)
            grounded[np.unique(lab[low_occ])] = True
            g = grounded[lab]
            top = np.full(self.shape[:2], -1, np.int32)
            np.maximum.at(top, (coords[g, 0], coords[g, 1]), coords[g, 2])
            sc = np.argwhere(stale)
            ok = sc[:, 2] < top[sc[:, 0], sc[:, 1]]
            if ok.any():
                solid[sc[ok, 0], sc[ok, 1], sc[ok, 2]] = True
                coords = np.argwhere(solid)
                lab = _components(coords)
        flat_all = self.flat(coords)
        prev_label = self.label.reshape(-1)
        old = self.blobs
        comps = []
        for c in range(int(lab.max()) + 1 if len(lab) else 0):
            sel = lab == c
            if sel.sum() < cfg.min_blob_voxels:
                continue
            comps.append(flat_all[sel])
        comps.sort(key=len, reverse=True)
        # 1) match by voxel overlap with the previous labelling
        pairs = []
        for ci, fl in enumerate(comps):
            ids, counts = np.unique(prev_label[fl], return_counts=True)
            for i, n in zip(ids, counts):
                if i > 0 and i in old:
                    pairs.append((int(n), ci, int(i)))
        pairs.sort(reverse=True)
        assign, used = {}, set()
        for n, ci, i in pairs:
            if ci in assign or i in used:
                continue
            if n >= 0.15 * min(len(comps[ci]), old[i].n_voxels):
                assign[ci] = i
                used.add(i)
        # 2) blobs that left their place: try to find them again among new, unmatched lumps
        st = self.state.reshape(-1)
        vanished = {}
        for i, b in old.items():
            if i in used:
                continue
            s = st[b.voxels]
            if (s == FREE).mean() > 0.6:
                vanished[i] = b
        relocated = {}
        for ci, fl in enumerate(comps):
            if ci in assign or not vanished:
                continue
            cen = self.centres_of(fl).mean(0)
            best = None
            for i, b in vanished.items():
                ratio = float((st[fl] == OCC).sum()) / max(len(b.occ_voxels) if b.occ_voxels is not None else b.n_voxels, 1)
                dist = float(np.linalg.norm(cen[:2] - b.centroid[:2]))
                if 0.4 <= ratio <= 2.5 and dist <= cfg.relocate_max_m:
                    score = dist + 0.05 * abs(np.log(ratio))
                    if best is None or score < best[0]:
                        best = (score, i)
            if best:
                assign[ci] = best[1]
                relocated[ci] = best[1]
                used.add(best[1])
                vanished.pop(best[1])
        parent = {}
        for n, ci, i in pairs:                    # a lump that overlaps an old one but did not get its id split off it
            if ci not in assign and ci not in parent:
                parent[ci] = i
        new_blobs, new_label = {}, np.zeros(prev_label.shape, np.int32)
        robot_dil = self._dilate(self.robot_mask).reshape(-1)
        unseen_flat = (self.state == UNSEEN).reshape(-1)
        for ci, fl in enumerate(comps):
            bid = assign.get(ci)
            prev = old.get(bid) if bid else None
            if bid is None:
                bid = self.next_id
                self.next_id += 1
            measured = float(upd_occ[fl].mean())
            b = self._describe(bid, fl, prev, measured, cam_hits, snapshot, robot_dil, unseen_flat)
            if prev is not None:
                b.moved_count = prev.moved_count
                b.parent_id = prev.parent_id
            elif ci in parent:
                b.parent_id = parent[ci]
            new_blobs[bid] = b
            new_label[fl] = bid
        for i, b in old.items():
            if i in new_blobs:
                continue
            b.status = "gone"
            b.voxels = None
            self.gone.append(b)
        self.blobs = new_blobs
        self.label = new_label.reshape(self.shape)

    def _dilate(self, grid):
        out = grid.copy()
        out[1:] |= grid[:-1]; out[:-1] |= grid[1:]
        out[:, 1:] |= grid[:, :-1]; out[:, :-1] |= grid[:, 1:]
        out[:, :, 1:] |= grid[:, :, :-1]; out[:, :, :-1] |= grid[:, :, 1:]
        return out

    def _describe(self, bid, fl, prev, measured, cam_hits, snapshot, robot_dil, unseen_flat):
        cfg, v = self.cfg, self.cfg.voxel_m
        ijk = self.unflat(fl)
        pts = (ijk + 0.5) * v + self.origin
        cen = pts.mean(0)
        cols = np.unique(ijk[:, :2], axis=0)
        cxy = (cols + 0.5) * v + self.origin[:2]
        # use column corners so a one-voxel-wide blob still has a width
        corners = (cxy[:, None, :] + np.array([[-.5, -.5], [.5, -.5], [-.5, .5], [.5, .5]])[None] * v).reshape(-1, 2)
        bc, length, width, yaw = oriented_extent_xy(corners)
        top = float((ijk[:, 2].max() + 1) * v + cfg.base_above_table_m)
        base = float(ijk[:, 2].min() * v)
        # sides bordering unseen space
        nb = 0
        tot = 0
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = ijk.copy()
            q[:, 0] += d[0]; q[:, 1] += d[1]
            ok = (q[:, 0] >= 0) & (q[:, 0] < self.shape[0]) & (q[:, 1] >= 0) & (q[:, 1] < self.shape[1])
            qf = self.flat(q[ok])
            outside = ~np.isin(qf, fl)
            tot += int(outside.sum())
            nb += int(unseen_flat[qf[outside]].sum())
        hidden = nb / tot if tot else 0.0
        seen_now = measured >= 0.08
        cams = [c for c, h in cam_hits.items() if h[fl].any()] if seen_now else (prev.cameras if prev else [])
        colour = None
        col = self.colour.reshape(-1, 3)[fl]
        nz = col.any(1)
        if nz.any():
            colour = [int(x) for x in col[nz].mean(0)]
        sig = v / 2 + max((f.pose_sigma_m for f in snapshot.frames), default=0.0) + hidden * max(length, width) / 4
        return Blob(
            id=bid, centroid=cen, box_centre_xy=bc, length_m=length, width_m=width, yaw_rad=yaw,
            height_m=top, base_m=base, n_voxels=len(fl), footprint_m2=float(len(cols) * v * v),
            aabb_min=pts.min(0) - v / 2, aabb_max=pts.max(0) + v / 2,
            first_seq=prev.first_seq if prev else snapshot.seq,
            last_seen_seq=snapshot.seq if seen_now or prev is None else prev.last_seen_seq,
            last_seen_stamp_s=snapshot.stamp_s if seen_now or prev is None else prev.last_seen_stamp_s,
            cameras=cams, hidden_fraction=float(hidden), pos_sigma_m=float(sig),
            near_robot=bool(robot_dil[fl].any()),
            status="present" if seen_now or prev is None else "stale", colour=colour, voxels=fl,
            occ_voxels=fl[self.state.reshape(-1)[fl] == OCC],
            kind="robot_mount" if self.mount_cols is not None and self.mount_cols[cols[:, 0], cols[:, 1]].mean() >= 0.5 else "object")

    # ---------------------------------------------------------------- export
    def coverage(self):
        st = self.state
        n = st.size
        return {"unseen_fraction": round(float((st == UNSEEN).sum() / n), 3),
                "free_fraction": round(float((st == FREE).sum() / n), 3),
                "occupied_fraction": round(float((st == OCC).sum() / n), 4)}

    def copy_blobs(self):
        import copy
        return {i: copy.copy(b) for i, b in self.blobs.items()}

    def scene_json(self):
        blobs = sorted(self.blobs.values(), key=lambda b: -b.n_voxels)
        return {
            "schema": "scene_space.scene.v1",
            "claim_boundary": "every value is an estimate from this run's own cameras and robot readings; "
                              "nothing here comes from a simulator's internal state or from other runs",
            "frame": "world as reported by the robot, metres, +z up",
            "seq": self.seq, "stamp_s": self.stamp,
            "table": self.table,
            "grid": {"origin_m": [round(float(x), 4) for x in self.origin], "voxel_m": self.cfg.voxel_m,
                     "shape": list(self.shape),
                     "states": {"0": "unseen", "1": "free", "2": "occupied"}},
            "coverage": self.coverage(),
            "cameras": self.cameras,
            "blobs": [b.to_json(self.table["z"], self.seq, self.stamp) for b in blobs],
            "gone": [b.to_json(self.table["z"]) for b in self.gone[-20:]],
            "robot": {a: {"ee_pose_xyz_xyzw": [round(float(x), 4) for x in s.ee_pose_xyz_xyzw],
                          "gripper_opening": None if s.gripper_opening is None else round(float(s.gripper_opening), 3)}
                      for a, s in self.robot_arms.items()},
            "notes": self.notes,
        }

    def save(self, path_json, path_npz=None):
        with open(path_json, "w") as f:
            json.dump(self.scene_json(), f, ensure_ascii=False, indent=1)
        if path_npz:
            np.savez_compressed(path_npz, state=self.state, label=self.label, robot=self.robot_mask,
                                origin=self.origin, voxel=self.cfg.voxel_m)


# ------------------------------------------------------------------ changes
def detect_changes(space: SceneSpace, before: Dict[int, Blob], after: Optional[Dict[int, Blob]] = None):
    """Which blobs changed when the last snapshot was fused (normally: across one action).

    A change needs evidence, not just a different outline:
      * "vacated": voxels that were measured as surface before and are measured empty now;
      * "entered": voxels measured as surface now that were measured empty before.
    Parts that merely became visible (unseen -> occupied) or hidden do not count.  A blob
    whose earlier surface could not be re-observed (hidden by the arm, out of view) is
    reported as "not_observed", never as unchanged.
    """
    cfg = space.cfg
    after = space.blobs if after is None else after
    st = space.state.reshape(-1)
    pst = space.prev_state.reshape(-1) if space.prev_state is not None else st
    ev = space.last_evidence_seq.reshape(-1)
    need = lambda n: max(cfg.change_min_voxels, int(np.ceil(cfg.change_min_fraction * n)))
    out = []
    for i, b0 in before.items():
        occ0 = b0.occ_voxels if b0.occ_voxels is not None else np.zeros(0, np.int64)
        fresh = ev[occ0] == space.seq
        n_obs = int(fresh.sum())
        vac_idx = occ0[fresh & (st[occ0] == FREE)]
        b1 = after.get(i)
        rec = {"id": i, "kind": b0.kind, "observed_fraction": round(n_obs / max(len(occ0), 1), 2),
               "vacated_voxels": int(len(vac_idx))}
        if b1 is None:
            frac = len(vac_idx) / max(len(occ0), 1)
            rec["change"] = "vanished" if frac > 0.6 else ("not_observed" if n_obs < 0.25 * len(occ0) else "merged")
            rec["was_centre_m"] = [round(float(x), 3) for x in b0.centroid]
            out.append(rec)
            continue
        occ1 = b1.occ_voxels
        ent_idx = occ1[pst[occ1] == FREE]
        rec["entered_voxels"] = int(len(ent_idx))
        if n_obs < 0.25 * len(occ0) and len(ent_idx) < need(len(occ1)):
            rec["change"] = "not_observed"
            out.append(rec)
            continue
        vacated = len(vac_idx) >= need(n_obs)
        entered = len(ent_idx) >= need(len(occ1))
        shift = b1.centroid - b0.centroid
        if vacated and entered and (len(vac_idx) < 0.8 * len(occ0)):
            # partly visible before/after: the displacement of the changed part is the better estimate
            shift_part = space.centres_of(ent_idx).mean(0) - space.centres_of(vac_idx).mean(0)
            rec["shift_changed_part_m"] = [round(float(x), 4) for x in shift_part]
        rec.update({"shift_xy_m": round(float(np.linalg.norm(shift[:2])), 4),
                    "shift_m": [round(float(x), 4) for x in shift],
                    "yaw_change_deg": round(float(np.degrees((b1.yaw_rad - b0.yaw_rad + np.pi / 2) % np.pi - np.pi / 2)), 1),
                    "height_change_m": round(float(b1.height_m - b0.height_m), 4)})
        dh = b1.height_m - b0.height_m
        if vacated and entered:
            if dh < -max(0.3 * b0.height_m, 1.5 * cfg.voxel_m) and b1.footprint_m2 > 1.3 * b0.footprint_m2:
                rec["change"] = "toppled"
            elif b1.base_m > 2 * cfg.voxel_m and b0.base_m <= cfg.voxel_m:
                rec["change"] = "lifted"
            else:
                rec["change"] = "moved"
        elif vacated:
            rec["change"] = "shrunk"        # part of it left: taken away, or moved into unseen space
        elif entered:
            rec["change"] = "grew"          # something arrived at / merged with it
        else:
            rec["change"] = "unchanged"
        out.append(rec)
    for i, b1 in after.items():
        if i not in before:
            ent = int((pst[b1.occ_voxels] == FREE).sum())
            out.append({"id": i, "kind": b1.kind, "change": "appeared", "near_robot": b1.near_robot, "parent_id": b1.parent_id,
                        "entered_voxels": ent, "centre_m": [round(float(x), 3) for x in b1.centroid]})
    for rec in out:
        if rec["change"] in ("moved", "toppled", "lifted") and rec["id"] in space.blobs:
            space.blobs[rec["id"]].moved_count += 1
    return out


REAL_CHANGES = ("moved", "toppled", "lifted", "vanished", "shrunk", "grew")
