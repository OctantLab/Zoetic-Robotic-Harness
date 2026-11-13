"""Top-down picture of the scene space, written as a PNG with NumPy + zlib only."""
from __future__ import annotations

import struct
import zlib

import numpy as np

from .space import FREE, OCC, UNSEEN, SceneSpace

_GLYPHS = {
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111", "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
    ".": "00000 00000 00000 00000 00000 01100 01100", "-": "00000 00000 00000 11111 00000 00000 00000",
    "L": "10000 10000 10000 10000 10000 10000 11111", "R": "11110 10001 10001 11110 10100 10010 10001",
    "X": "10001 10001 01010 00100 01010 10001 10001", "Y": "10001 10001 01010 00100 00100 00100 00100",
    "M": "10001 11011 10101 10101 10001 10001 10001", "#": "01010 01010 11111 01010 11111 01010 01010",
    "?": "01110 10001 00001 00010 00100 00000 00100", " ": "00000 00000 00000 00000 00000 00000 00000",
}
_FONT = {k: np.array([[c == "1" for c in row] for row in v.split()]) for k, v in _GLYPHS.items()}

UNSEEN_RGB = (112, 112, 120)
FREE_RGB = (238, 234, 224)
MOUNT_RGB = (128, 146, 176)
RAMP = [(0.0, (255, 226, 130)), (0.08, (250, 160, 60)), (0.18, (215, 70, 50)), (0.30, (120, 25, 70))]


def write_png(path, rgb):
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _text(img, x, y, s, colour=(0, 0, 0), scale=1, box=None):
    s = str(s).upper()
    w = (6 * len(s) - 1) * scale
    if box is not None:
        y0, y1, x0, x1 = max(y - 1, 0), min(y + 7 * scale + 1, img.shape[0]), max(x - 1, 0), min(x + w + 1, img.shape[1])
        img[y0:y1, x0:x1] = box
    for i, ch in enumerate(s):
        g = _FONT.get(ch, _FONT["?"])
        if scale > 1:
            g = np.kron(g, np.ones((scale, scale), bool))
        gx, gy = x + i * 6 * scale, y
        hh = min(g.shape[0], img.shape[0] - gy)
        ww = min(g.shape[1], img.shape[1] - gx)
        if hh <= 0 or ww <= 0 or gx < 0 or gy < 0:
            continue
        img[gy:gy + hh, gx:gx + ww][g[:hh, :ww]] = colour


def _line(img, p0, p1, colour, width=1):
    n = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]), 1)) + 1
    xs = np.rint(np.linspace(p0[0], p1[0], n)).astype(int)
    ys = np.rint(np.linspace(p0[1], p1[1], n)).astype(int)
    for dx in range(-(width // 2), width // 2 + 1):
        for dy in range(-(width // 2), width // 2 + 1):
            x, y = xs + dx, ys + dy
            ok = (x >= 0) & (x < img.shape[1]) & (y >= 0) & (y < img.shape[0])
            img[y[ok], x[ok]] = colour


def _ramp(h):
    h = np.asarray(h, float)
    out = np.zeros(h.shape + (3,), float)
    xs = [r[0] for r in RAMP]
    for c in range(3):
        out[..., c] = np.interp(h, xs, [r[1][c] for r in RAMP])
    return out


def top_view(space: SceneSpace, path=None, scale=4, plan=None, prediction=None, kin=None):
    """Top-down image: +x to the right, +y up.  Returns the RGB array; writes a PNG if path is given.

    grey = never observed, cream = table seen empty, yellow->dark red = height of occupied space
    (0 to 0.30 m above the table), blue-grey = robot mount, blue hatching = where the robot is
    right now (space under it is hidden), black outline + number = lump id, grey outline =
    lump not re-observed at the last snapshot.  Grid lines every 0.1 m; labels in metres.
    """
    nx, ny, nz = space.shape
    v = space.cfg.voxel_m
    solid = space.label > 0
    any_solid = solid.any(2)
    top = np.where(any_solid, (nz - np.argmax(solid[:, :, ::-1], axis=2)) * v + space.cfg.base_above_table_m, 0.0)
    seen_floor = (space.state[:, :, :3] != UNSEEN).any(2) | (space.state == FREE).any(2)
    col = np.empty((nx, ny, 3), float)
    col[:] = UNSEEN_RGB
    col[seen_floor] = FREE_RGB
    col[any_solid] = _ramp(top[any_solid])
    lab2 = space.label.max(2)
    for bid, b in space.blobs.items():
        if b.kind == "robot_mount":
            col[lab2 == bid] = MOUNT_RGB
    img = np.kron(col.transpose(1, 0, 2)[::-1], np.ones((scale, scale, 1)))
    H, W = img.shape[:2]
    # robot hatch
    rob = np.kron(space.robot_mask.any(2).T[::-1], np.ones((scale, scale), bool))
    yy, xx = np.mgrid[0:H, 0:W]
    hatch = rob & (((xx + yy) % 6) < 2)
    img[hatch] = img[hatch] * 0.35 + np.array([50, 90, 210]) * 0.65
    px = lambda x: (x - space.origin[0]) / v * scale
    py = lambda y: H - (y - space.origin[1]) / v * scale
    # grid lines
    x0, y0 = space.origin[0], space.origin[1]
    for gx in np.arange(np.ceil(x0 * 10) / 10, x0 + nx * v, 0.1):
        c = int(px(gx))
        if 0 <= c < W:
            img[:, c] = img[:, c] * 0.82
    for gy in np.arange(np.ceil(y0 * 10) / 10, y0 + ny * v, 0.1):
        r = int(py(gy))
        if 0 <= r < H:
            img[r, :] = img[r, :] * 0.82
    # outlines
    lab_img = np.kron(lab2.T[::-1], np.ones((scale, scale), np.int32))
    edge = np.zeros((H, W), bool)
    edge[:-1] |= lab_img[:-1] != lab_img[1:]
    edge[:, :-1] |= lab_img[:, :-1] != lab_img[:, 1:]
    stale_ids = [bid for bid, b in space.blobs.items() if b.status != "present"]
    stale = np.isin(lab_img, stale_ids) if stale_ids else np.zeros((H, W), bool)
    img[edge] = (20, 20, 20)
    img[edge & stale] = (150, 150, 150)
    img = img.astype(np.uint8)
    # plan overlay
    if plan is not None:
        p0 = (px(plan.start_pose[0]), py(plan.start_pose[1]))
        p1 = (px(plan.target_pose[0]), py(plan.target_pose[1]))
        _line(img, p0, p1, (200, 0, 200), 3)
    if prediction is not None:
        for c in prediction.get("contacts", []) + ([prediction["table"]] if prediction.get("table") else []):
            if c.get("at_start"):
                continue
            cx, cy = px(c["point_m"][0]), py(c["point_m"][1])
            _line(img, (cx - 6, cy - 6), (cx + 6, cy + 6), (255, 0, 255), 3)
            _line(img, (cx - 6, cy + 6), (cx + 6, cy - 6), (255, 0, 255), 3)
    # grippers
    for arm, st in space.robot_arms.items():
        cx, cy = int(px(st.ee_pose_xyz_xyzw[0])), int(py(st.ee_pose_xyz_xyzw[1]))
        _line(img, (cx - 5, cy), (cx + 5, cy), (0, 60, 200), 3)
        _line(img, (cx, cy - 5), (cx, cy + 5), (0, 60, 200), 3)
        _text(img, cx + 7, cy - 10, arm[:1], (0, 60, 200), 2, box=(255, 255, 255))
    # blob ids
    for bid, b in sorted(space.blobs.items(), key=lambda kv: -kv[1].n_voxels):
        if b.kind == "robot_mount":
            continue
        cx, cy = int(px(b.box_centre_xy[0])), int(py(b.box_centre_xy[1]))
        s = str(bid)
        small = max(b.length_m, b.width_m) / v * scale < 40
        tx = cx + int(b.length_m / v * scale / 2) + 6 if small else cx - 6 * len(s)
        _text(img, min(tx, W - 12 * len(s) - 2), cy - 7, s, (0, 0, 0), 2, box=(255, 255, 255))
    # axes margin
    ml, mb = 40, 16
    out = np.full((H + mb, W + ml, 3), 255, np.uint8)
    out[:H, ml:] = img
    for gx in np.arange(np.ceil(x0 * 5) / 5, x0 + nx * v, 0.2):
        _text(out, ml + int(px(gx)) - 9, H + 5, "%.1f" % gx)
    for gy in np.arange(np.ceil(y0 * 5) / 5, y0 + ny * v, 0.2):
        _text(out, 4, int(py(gy)) - 3, "%.1f" % gy)
    _text(out, 4, H + 5, "Y X M")
    if path:
        write_png(path, out)
    return out
