"""Fit collision spheres to the manufacturer link meshes.

Replaces the per-link AABB cell spheres (30 mm cells filling each link's whole bounding box) in the
B601 cuRobo config. Method: dense surface samples of the URDF collision mesh; candidate centres are
samples moved inward along the face normal by `inset`; a greedy set cover picks centres until every
surface sample lies inside some sphere of radius r. Every surface sample is covered by construction,
so two links whose surfaces touch always have overlapping spheres.
Output: robodojo_generic/robot_refined/link-spheres.json. Host tool; reads only the robot URDF and
manufacturer STL files.
usage: build_link_spheres.py [--spec link:radius_mm,...] [--inset-fraction .5] [--out path] [--dry]
"""
import argparse, hashlib, heapq, json, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
URDF = ROOT/'work/ora-b601-pickup/robot/robot.urdf'
OUT = ROOT/'work/ora-task-compat/robodojo_generic/robot_refined/link-spheres.json'
SPEC = 'base_link:16,link1:16,link2:16,link3:14,link4:14,link5:10,link6:10,gripper_end:10'


def origin(el):
    t = np.eye(4)
    if el is not None:
        t[:3, 3] = [float(x) for x in (el.get('xyz') or '0 0 0').split()]
        t[:3, :3] = Rotation.from_euler('xyz', [float(x) for x in (el.get('rpy') or '0 0 0').split()]).as_matrix()
    return t


def link_points(link, spacing, normals=False):
    """Dense surface samples of a link in its link frame (and outward face normals), with the mesh files used."""
    geoms = link.findall('collision') or link.findall('visual'); kind = 'collision' if link.findall('collision') else 'visual'
    pts, nrm, files = [], [], []
    for g in geoms:
        m = g.find('geometry/mesh')
        if m is None: continue
        path = Path(m.get('filename')); mesh = trimesh.load(path, force='mesh')
        scale = np.array([float(x) for x in (m.get('scale') or '1 1 1').split()])
        n = int(max(2000, mesh.area * scale.mean() ** 2 / spacing ** 2 * 3))
        p, face = trimesh.sample.sample_surface(mesh, n, seed=601)
        t = origin(g.find('origin')); pts.append((p * scale) @ t[:3, :3].T + t[:3, 3]); nrm.append(mesh.face_normals[face] @ t[:3, :3].T)
        if not normals: pts.append((mesh.vertices * scale) @ t[:3, :3].T + t[:3, 3])
        files.append({'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'element': kind,
                      'watertight': bool(mesh.is_watertight), 'area_m2': float(mesh.area)})
    if normals: return np.vstack(pts), np.vstack(nrm), files
    return (np.vstack(pts) if pts else np.zeros((0, 3))), files


def cover(points, normals, radius, inset, max_candidates=8000, seed=601):
    """Greedy set cover of the surface samples by spheres centred `inset` inside the surface."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(points), min(len(points), max_candidates), replace=False)
    cand = np.vstack([points[pick] - normals[pick] * inset, points[pick]])   # inset centres first, on-surface centres as fallback
    tree = cKDTree(points); member = tree.query_ball_point(cand, radius)
    covered = np.zeros(len(points), bool); gain = [len(m) for m in member]
    heap = [(-g, i) for i, g in enumerate(gain) if g]; heapq.heapify(heap); chosen = []
    while heap and not covered.all():
        g, i = heapq.heappop(heap); m = np.asarray(member[i]); real = int((~covered[m]).sum())
        if real == 0: continue
        if real < -g: heapq.heappush(heap, (-real, i)); continue
        chosen.append(i); covered[m] = True
    if not covered.all():   # isolated samples no candidate reaches: centre a sphere on each
        rest = points[~covered]; extra = []
        while len(rest):
            extra.append(rest[0]); rest = rest[np.linalg.norm(rest - rest[0], axis=1) > radius]
        return np.vstack([cand[chosen], np.asarray(extra)])
    return cand[chosen]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--spec', default=SPEC); ap.add_argument('--inset-fraction', type=float, default=.5)
    ap.add_argument('--out', default=str(OUT)); ap.add_argument('--dry', action='store_true')
    a = ap.parse_args(); tree = ET.parse(URDF).getroot(); spheres, audit = {}, {}
    for item in a.spec.split(','):
        name, mm = item.split(':'); r = float(mm) / 1000; inset = r * a.inset_fraction
        pts, nrm, files = link_points(tree.find(f"link[@name='{name}']"), min(.003, r / 4), normals=True)
        c = cover(pts, nrm, r, inset)
        d, _ = cKDTree(c).query(pts); surf, _ = cKDTree(pts).query(c)
        spheres[name] = [{'center': [round(float(v), 5) for v in row], 'radius': round(r, 5)} for row in c]
        audit[name] = {'meshes': files, 'samples': int(len(pts)), 'mesh_min': pts.min(0).round(4).tolist(), 'mesh_max': pts.max(0).round(4).tolist(),
                       'spheres': int(len(c)), 'radius_m': r, 'inset_m': inset, 'envelope_min': (c.min(0) - r).round(4).tolist(), 'envelope_max': (c.max(0) + r).round(4).tolist(),
                       'max_sample_to_nearest_centre_m': float(d.max()), 'all_samples_covered': bool(d.max() <= r + 1e-9),
                       'centre_to_surface_m': {'median': float(np.median(surf)), 'min': float(surf.min())},
                       'bbox_growth_m': (np.maximum(pts.min(0) - (c.min(0) - r), (c.max(0) + r) - pts.max(0))).round(4).tolist()}
        print(name, len(c), 'spheres r', mm, 'mm covered', audit[name]['all_samples_covered'], 'bbox growth mm', (np.asarray(audit[name]['bbox_growth_m']) * 1000).round(1).tolist())
    print('total', sum(len(v) for v in spheres.values()))
    if a.dry: return
    Path(a.out).write_text(json.dumps({'method': 'greedy set cover of manufacturer link STL surface samples (URDF collision meshes) by spheres centred inset*radius inside the surface; replaces 30 mm per-link AABB cell spheres',
                                       'urdf_sha256': hashlib.sha256(URDF.read_bytes()).hexdigest(), 'spec': a.spec, 'inset_fraction': a.inset_fraction, 'spheres': spheres, 'audit': audit}, indent=1))
    print('wrote', a.out)


if __name__ == '__main__': main()
