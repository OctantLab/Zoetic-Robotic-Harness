"""One picture for the model: every view plus a top-down orthographic render,
all carrying the same numbered blob markers. Pure NumPy (own 5x7 font)."""
import numpy as np

from . import geometry as g

_FONT = {
    '0': '01110 10001 10011 10101 11001 10001 01110', '1': '00100 01100 00100 00100 00100 00100 01110',
    '2': '01110 10001 00001 00010 00100 01000 11111', '3': '11110 00001 00001 01110 00001 00001 11110',
    '4': '00010 00110 01010 10010 11111 00010 00010', '5': '11111 10000 11110 00001 00001 10001 01110',
    '6': '00110 01000 10000 11110 10001 10001 01110', '7': '11111 00001 00010 00100 01000 01000 01000',
    '8': '01110 10001 10001 01110 10001 10001 01110', '9': '01110 10001 10001 01111 00001 00010 01100',
    'A': '01110 10001 10001 11111 10001 10001 10001', 'B': '11110 10001 10001 11110 10001 10001 11110',
    'C': '01110 10001 10000 10000 10000 10001 01110', 'D': '11110 10001 10001 10001 10001 10001 11110',
    'E': '11111 10000 10000 11110 10000 10000 11111', 'F': '11111 10000 10000 11110 10000 10000 10000',
    'G': '01110 10001 10000 10111 10001 10001 01111', 'H': '10001 10001 10001 11111 10001 10001 10001',
    'I': '01110 00100 00100 00100 00100 00100 01110', 'J': '00111 00010 00010 00010 00010 10010 01100',
    'K': '10001 10010 10100 11000 10100 10010 10001', 'L': '10000 10000 10000 10000 10000 10000 11111',
    'M': '10001 11011 10101 10101 10001 10001 10001', 'N': '10001 11001 10101 10011 10001 10001 10001',
    'O': '01110 10001 10001 10001 10001 10001 01110', 'P': '11110 10001 10001 11110 10000 10000 10000',
    'Q': '01110 10001 10001 10001 10101 10010 01101', 'R': '11110 10001 10001 11110 10100 10010 10001',
    'S': '01111 10000 10000 01110 00001 00001 11110', 'T': '11111 00100 00100 00100 00100 00100 00100',
    'U': '10001 10001 10001 10001 10001 10001 01110', 'V': '10001 10001 10001 10001 10001 01010 00100',
    'W': '10001 10001 10001 10101 10101 11011 10001', 'X': '10001 10001 01010 00100 01010 10001 10001',
    'Y': '10001 10001 01010 00100 00100 00100 00100', 'Z': '11111 00001 00010 00100 01000 10000 11111',
    '-': '00000 00000 00000 11111 00000 00000 00000', '.': '00000 00000 00000 00000 00000 01100 01100',
    '_': '00000 00000 00000 00000 00000 00000 11111', '=': '00000 00000 11111 00000 11111 00000 00000',
    ':': '00000 01100 01100 00000 01100 01100 00000', '/': '00001 00001 00010 00100 01000 10000 10000',
    '+': '00000 00100 00100 11111 00100 00100 00000', '(': '00010 00100 01000 01000 01000 00100 00010',
    ')': '01000 00100 00010 00010 00010 00100 01000', '?': '01110 10001 00001 00010 00100 00000 00100',
    ' ': '00000 00000 00000 00000 00000 00000 00000',
}
_GLYPH = {c: np.array([[int(b) for b in row] for row in rows.split()], dtype=bool) for c, rows in _FONT.items()}

MARK = (255, 230, 0)        # blob seen in this view
MARK_UNSEEN = (255, 90, 200)  # blob position projected into a view that did not observe it
UNSEEN_GROUND = (56, 56, 64)  # top-down cells no view observed


def text_mask(text, scale=2):
    text = ''.join(c if c in _GLYPH else '?' for c in str(text).upper())
    out = np.zeros((7, 6 * len(text)), dtype=bool)
    for i, c in enumerate(text):
        out[:, 6 * i:6 * i + 5] = _GLYPH[c]
    return np.kron(out, np.ones((scale, scale), dtype=bool))


def draw_text(img, x, y, text, color=(255, 255, 255), scale=2, box=(0, 0, 0)):
    """Text with its top-left corner at (x, y); clipped at the image border."""
    m = text_mask(text, scale)
    h, w = img.shape[:2]
    x, y = int(x), int(y)
    x = max(0, min(x, w - m.shape[1] - 2))
    y = max(0, min(y, h - m.shape[0] - 2))
    y1, x1 = min(h, y + m.shape[0] + 2), min(w, x + m.shape[1] + 2)
    if box is not None:
        img[y:y1, x:x1] = box
    sub = img[y + 1:min(h, y + 1 + m.shape[0]), x + 1:min(w, x + 1 + m.shape[1])]
    sub[m[:sub.shape[0], :sub.shape[1]]] = color


def draw_ring(img, x, y, radius, color, thickness=2, filled=False):
    h, w = img.shape[:2]
    r = radius + thickness
    x0, x1, y0, y1 = int(max(0, x - r)), int(min(w, x + r + 1)), int(max(0, y - r)), int(min(h, y + r + 1))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x, yy - y)
    m = d <= radius if filled else (d <= radius + thickness / 2) & (d >= radius - thickness / 2)
    img[y0:y1, x0:x1][m] = color


def draw_rect(img, x0, y0, x1, y1, color):
    h, w = img.shape[:2]
    x0, x1 = sorted((int(round(x0)), int(round(x1))))
    y0, y1 = sorted((int(round(y0)), int(round(y1))))
    xa, xb, ya, yb = max(x0, 0), min(x1, w - 1), max(y0, 0), min(y1, h - 1)
    if xa > xb or ya > yb:
        return
    if 0 <= y0 < h: img[y0, xa:xb + 1] = color
    if 0 <= y1 < h: img[y1, xa:xb + 1] = color
    if 0 <= x0 < w: img[ya:yb + 1, x0] = color
    if 0 <= x1 < w: img[ya:yb + 1, x1] = color


def depth_to_gray(depth):
    d = np.asarray(depth, dtype=np.float64)
    ok = np.isfinite(d) & (d > 0)
    out = np.zeros(d.shape + (3,), dtype=np.uint8)
    if ok.any():
        lo, hi = np.percentile(d[ok], [2, 98])
        s = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
        out[ok] = (255 - 200 * s[ok])[:, None].astype(np.uint8)
    return out


def view_tile(frame, result, label):
    """A view with markers at the projected blob centroids."""
    img = (frame.rgb if frame.rgb is not None else depth_to_gray(frame.depth_m)).copy()
    w, h = frame.size
    T = g.invert(frame.T_base_cam)
    for b in result.blobs:
        u, v, z = g.project(g.transform(T, b.centroid[None]), frame.K)
        if z[0] <= 0 or not (0 <= u[0] < w and 0 <= v[0] < h):
            continue
        seen = b.views[frame.frame_id]['status'] == 'seen'
        color = MARK if seen else MARK_UNSEEN
        draw_ring(img, u[0], v[0], 9, (0, 0, 0), thickness=5)
        draw_ring(img, u[0], v[0], 9, color, thickness=2)
        draw_text(img, u[0] + 12, v[0] - 8, str(b.blob_id), color=color)
    draw_text(img, 4, 4, label, color=(255, 255, 255))
    return img


def top_view(result, size=(640, 480), bounds=None, margin_m=0.05):
    """Orthographic render along the plane normal: fused colours of the topmost
    surface, a 0.1 m grid labelled in base-frame metres, blob boxes and ids.

    Returns (image, mapping) where mapping describes pixel <-> base coordinates.
    """
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = UNSEEN_GROUND
    if result.plane is None or len(result.points) == 0:
        draw_text(img, 4, 4, 'TOP: NO PLANE', color=(255, 255, 255))
        return img, None
    n = result.plane.normal
    ax, ay = g.plane_basis(n)
    pts = result.points
    px, py, ph = pts @ ax, pts @ ay, result.plane.height(pts)
    if bounds is None:
        corners = np.array([[x, y, z] for x in (result.plane.extent_lo[0], result.plane.extent_hi[0])
                            for y in (result.plane.extent_lo[1], result.plane.extent_hi[1])
                            for z in (result.plane.extent_lo[2], result.plane.extent_hi[2])])
        cx, cy = corners @ ax, corners @ ay                 # the main support patch, not every point at that height
        bounds = (cx.min() - margin_m, cx.max() + margin_m, cy.min() - margin_m, cy.max() + margin_m)
    x0, x1, y0, y1 = bounds
    top = 22                                            # title strip
    scale = min((w - 1) / (x1 - x0), (h - top - 1) / (y1 - y0))      # pixels per metre
    col = np.rint((px - x0) * scale).astype(np.int64)
    row = np.rint(top + (y1 - py) * scale).astype(np.int64)
    ok = (col >= 0) & (col < w) & (row >= top) & (row < h) & (ph > -0.03)
    order = np.argsort(ph[ok])                           # highest written last
    cc, rr = col[ok][order], row[ok][order]
    if result.colors is not None:
        colours = result.colors[ok][order]
    else:
        s = np.clip(ph[ok][order] / 0.15, 0, 1)
        colours = np.stack([90 + 160 * s, 90 + 100 * s, 120 - 60 * s], axis=1).astype(np.uint8)
    splat = max(1, int(np.ceil(result.params['voxel_m'] * scale)) + 1)
    for dy in range(splat):
        for dx in range(splat):
            r2, c2 = np.clip(rr + dy, top, h - 1), np.clip(cc + dx, 0, w - 1)
            img[r2, c2] = colours
    # grid every 0.1 m, labels every 0.2 m
    for k in range(int(np.ceil(x0 * 10)), int(np.floor(x1 * 10)) + 1):
        c = int(round((k / 10 - x0) * scale))
        if 0 <= c < w:
            img[top:h:4, c] = (150, 150, 150)
            if k % 2 == 0:
                draw_text(img, c + 2, h - 12, ('%.1f' % (k / 10)), color=(220, 220, 220), scale=1)
    for k in range(int(np.ceil(y0 * 10)), int(np.floor(y1 * 10)) + 1):
        r = int(round(top + (y1 - k / 10) * scale))
        if top <= r < h:
            img[r, 0:w:4] = (150, 150, 150)
            if k % 2 == 0:
                draw_text(img, 2, r + 2, ('%.1f' % (k / 10)), color=(220, 220, 220), scale=1)
    for b in result.blobs:
        member = result.blob_of_point == b.blob_id
        bx, by = px[member], py[member]
        draw_rect(img, (bx.min() - x0) * scale, top + (y1 - by.max()) * scale,
                  (bx.max() - x0) * scale, top + (y1 - by.min()) * scale, MARK)
        draw_text(img, (bx.max() - x0) * scale + 3, top + (y1 - by.max()) * scale - 2, str(b.blob_id), color=MARK)
    img[:top] = (0, 0, 0)
    draw_text(img, 4, 4, 'TOP VIEW  X RIGHT  Y UP  GRID 0.1M  DARK=UNSEEN', color=(255, 255, 255))
    mapping = {'axis_right': [round(float(v), 5) for v in ax], 'axis_up': [round(float(v), 5) for v in ay],
               'pixels_per_metre': round(float(scale), 3), 'origin_pixel_of': [round(float(x0), 4), round(float(y1), 4)],
               'title_strip_px': top,
               'note': 'pixel (col,row) -> right = x0 + col/ppm, up = y1 - (row - strip)/ppm, in plane coordinates'}
    return img, mapping


def preview(result, K, T_base_cam, size=(640, 480), label='PREVIEW'):
    """What a camera at T_base_cam would roughly see, drawn from the fused points alone.

    Only surfaces some earlier view already measured can appear; everything else stays
    dark. It shows where a planned view points, not what it will newly reveal.
    """
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = UNSEEN_GROUND
    cam = g.transform(g.invert(T_base_cam), result.points)
    u, v, z = g.project(cam, K)
    ok = (z > 0.02) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    order = np.argsort(-z[ok])                           # nearest written last
    uu, vv, zz = u[ok][order], v[ok][order], z[ok][order]
    colours = result.colors[ok][order] if result.colors is not None else np.full((len(uu), 3), 200, dtype=np.uint8)
    splat = np.clip(np.ceil(result.params['voxel_m'] * K[0, 0] / zz), 1, 12).astype(np.int64)
    for size_px in np.unique(splat):
        m = splat == size_px
        for dy in range(size_px):
            for dx in range(size_px):
                r2 = np.clip(np.rint(vv[m]).astype(np.int64) + dy - size_px // 2, 0, h - 1)
                c2 = np.clip(np.rint(uu[m]).astype(np.int64) + dx - size_px // 2, 0, w - 1)
                img[r2, c2] = colours[m]
    for b in result.blobs:
        bu, bv, bz = g.project(g.transform(g.invert(T_base_cam), b.centroid[None]), K)
        if bz[0] > 0 and 0 <= bu[0] < w and 0 <= bv[0] < h:
            draw_ring(img, bu[0], bv[0], 9, MARK, thickness=2)
            draw_text(img, bu[0] + 12, bv[0] - 8, str(b.blob_id), color=MARK)
    draw_text(img, 4, 4, label, color=(255, 255, 255))
    return img


def collage(frames, result, tile=(640, 480), columns=2, top_bounds=None):
    """All views plus the top view in a grid. Returns (image, layout dict)."""
    tw, th = tile
    tiles, labels = [], []
    if result.used_frames is not None:
        frames = result.used_frames                 # poses as the fusion used them
    for i, f in enumerate(frames):
        letter = chr(ord('A') + i) if i < 26 else '?'
        label = '%s %s T=%.1fS' % (letter, f.camera, f.time_s)
        t = view_tile(f, result, label)
        if (t.shape[1], t.shape[0]) != (tw, th):
            ys = (np.arange(th) * t.shape[0] / th).astype(np.int64)
            xs = (np.arange(tw) * t.shape[1] / tw).astype(np.int64)
            t = t[ys][:, xs]
        tiles.append(t)
        labels.append({'tile': letter, 'frame_id': f.frame_id, 'camera': f.camera})
    top, mapping = top_view(result, tile, top_bounds)
    tiles.append(top)
    labels.append({'tile': 'TOP', 'top_view': mapping})
    rows = -(-len(tiles) // columns)
    out = np.zeros((rows * th, columns * tw, 3), dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, columns)
        out[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
        labels[i]['offset_px'] = [c * tw, r * th]
    return out, {'tile_size': [tw, th], 'columns': columns, 'tiles': labels,
                 'legend': 'yellow ring+number = blob seen in that view; pink = blob position projected into a view '
                           'that did not observe it; same number = same blob in every tile'}
