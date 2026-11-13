"""Offline tests on a synthetic scene (no simulator, no recorded data).

Run from ora-task-compat/spatial:  python -B -m unittest scene_space.tests.test_scene_space -v
"""
import ast
import os
import tempfile
import unittest

import numpy as np

from scene_space.frames import ActionRecord, ArmState, CameraFrame, Snapshot
from scene_space.geometry import R_to_quat_xyzw
from scene_space.predict import MotionPlan, predict_close, predict_motion, reaction_guess
from scene_space.render import top_view
from scene_space.robot_model import ArmKinematics, RobotModel
from scene_space.session import TaskSpaceSession
from scene_space.space import SceneSpace, SpaceConfig, detect_changes

TABLE_Z = 0.50
K = np.array([[300.0, 0, 320], [0, 300.0, 240], [0, 0, 1]])


def look_down_camera(height=1.3, tilt_deg=25.0, y=-0.45):
    """Camera above the table edge, looking down and forward (OpenCV axes)."""
    t = np.radians(tilt_deg)
    fwd = np.array([0, np.sin(t), -np.cos(t)])
    right = np.array([1.0, 0, 0])
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, [0, y, height]
    return T


def render_depth(T, boxes, table=((-0.6, 0.6), (-0.4, 0.4))):
    """Depth image of a table slab and axis-aligned boxes [(min xyz, max xyz), ...]."""
    h, w = 480, 640
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    dirs_c = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1)
    dirs = dirs_c @ T[:3, :3].T
    o = T[:3, 3]
    slabs = [((table[0][0], table[1][0], TABLE_Z - 0.05), (table[0][1], table[1][1], TABLE_Z))] + list(boxes)
    slabs.append(((-3, -3, -0.01), (3, 3, 0.0)))            # floor
    best = np.full((h, w), np.inf)
    for lo, hi in slabs:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / dirs
            t2 = (hi - o) / dirs
        tn = np.nanmax(np.minimum(t1, t2), -1)
        tf = np.nanmin(np.maximum(t1, t2), -1)
        hit = (tf >= tn) & (tf > 0)
        best = np.where(hit & (tn < best), tn, best)
    depth = best.astype(np.float32)      # dirs have z_cam = 1, so the ray parameter is optical Z
    depth[~np.isfinite(depth)] = np.nan
    return depth


def snapshot(seq, boxes, arms=None):
    T = look_down_camera()
    f = CameraFrame("head", render_depth(T, boxes), K, T, stamp_s=float(seq), pose_source="fixed_calibration")
    return Snapshot("s%d" % seq, seq, float(seq), [f], arms or {})


def box(cx, cy, sx, sy, h):
    return ((cx - sx / 2, cy - sy / 2, TABLE_Z), (cx + sx / 2, cy + sy / 2, TABLE_Z + h))


def _stl_box(path, lo, hi, n=7):
    """ASCII STL whose vertices sample the faces of a box densely enough for the surface sampler."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    g = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    pts = np.array([[x, y, z] for x in g[0] for y in g[1] for z in g[2]
                    if x in (lo[0], hi[0]) or y in (lo[1], hi[1]) or z in (lo[2], hi[2])])
    with open(path, "w") as f:
        f.write("solid b\n")
        for i in range(0, len(pts) - 2, 3):
            f.write("facet normal 0 0 0\nouter loop\n")
            for p in pts[i:i + 3]:
                f.write("vertex %f %f %f\n" % tuple(p))
            f.write("endloop\nendfacet\n")
        f.write("endsolid b\n")


def toy_gripper(tmp):
    """base -> hand (ee); two prismatic fingers along +-y, pointing along +x of the ee frame."""
    _stl_box(os.path.join(tmp, "hand.stl"), (-0.10, -0.06, -0.02), (-0.06, 0.06, 0.02))
    _stl_box(os.path.join(tmp, "finger.stl"), (-0.06, -0.005, -0.01), (0.0, 0.005, 0.01))
    urdf = """<robot name="toy"><link name="base"/>
<link name="hand"><visual><geometry><mesh filename="hand.stl"/></geometry></visual></link>
<link name="fl"><visual><geometry><mesh filename="finger.stl"/></geometry></visual></link>
<link name="fr"><visual><geometry><mesh filename="finger.stl"/></geometry></visual></link>
<joint name="j0" type="fixed"><parent link="base"/><child link="hand"/></joint>
<joint name="jl" type="prismatic"><parent link="hand"/><child link="fl"/><origin xyz="0 0 0"/><axis xyz="0 -1 0"/><limit lower="0" upper="0.05"/></joint>
<joint name="jr" type="prismatic"><parent link="hand"/><child link="fr"/><origin xyz="0 0 0"/><axis xyz="0 1 0"/><limit lower="0" upper="0.05"/></joint>
</robot>"""
    p = os.path.join(tmp, "toy.urdf")
    with open(p, "w") as f:
        f.write(urdf)
    model = RobotModel.from_urdf(p, sample_cell_m=0.006)
    k = ArmKinematics(model, [], ["jl", "jr"], "hand")
    k.approach_axis_ee, k.closing_axis_ee = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    return {"left": k}


def pose_pointing_down(x, y, z, jaw_along_x=False):
    """ee +x (approach) points down; jaws close along world y (or x)."""
    a = np.array([0, 0, -1.0])
    c = np.array([1.0, 0, 0]) if jaw_along_x else np.array([0, 1.0, 0])
    R = np.stack([a, c, np.cross(a, c)], 1)
    return np.concatenate([[x, y, z], R_to_quat_xyzw(R)])


def pose_pointing_forward(x, y, z):
    """ee +x (approach) points along world +y; jaws close along world x."""
    a = np.array([0, 1.0, 0])
    c = np.array([1.0, 0, 0])
    R = np.stack([a, c, np.cross(a, c)], 1)
    return np.concatenate([[x, y, z], R_to_quat_xyzw(R)])


class SceneSpaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.kin = toy_gripper(cls.tmp.name)
        cls.boxes = [box(-0.20, 0.05, 0.06, 0.06, 0.05),     # low cube
                     box(0.15, 0.10, 0.03, 0.03, 0.15),      # tall thin post
                     box(0.30, -0.10, 0.20, 0.12, 0.08)]     # big block

    def fresh(self, boxes=None):
        sp = SceneSpace(SpaceConfig())
        sp.integrate(snapshot(0, boxes if boxes is not None else self.boxes))
        return sp

    def test_table_and_blobs(self):
        sp = self.fresh()
        self.assertAlmostEqual(sp.table["z"], TABLE_Z, delta=0.002)
        objs = sorted(sp.blobs.values(), key=lambda b: b.box_centre_xy[0])
        self.assertEqual(len(objs), 3)
        for b, (cx, cy, h) in zip(objs, [(-0.20, 0.05, 0.05), (0.15, 0.10, 0.15), (0.30, -0.10, 0.08)]):
            # the far side is hidden from a single camera, so allow one voxel plus the hidden part
            self.assertLess(abs(b.box_centre_xy[0] - cx), 0.012)
            self.assertLess(abs(b.box_centre_xy[1] - cy), 0.03)
            self.assertAlmostEqual(b.height_m, h, delta=0.012)
        cov = sp.coverage()
        self.assertGreater(cov["free_fraction"], 0.5)

    def test_static_scene_reports_no_change(self):
        sp = self.fresh()
        before = sp.copy_blobs()
        sp.integrate(snapshot(1, self.boxes))
        ch = detect_changes(sp, before)
        self.assertTrue(all(c["change"] == "unchanged" for c in ch), ch)

    def test_moved_box_is_detected_and_keeps_its_id(self):
        sp = self.fresh()
        before = sp.copy_blobs()
        cube = min(before.values(), key=lambda b: b.box_centre_xy[0])
        moved = [box(-0.12, 0.05, 0.06, 0.06, 0.05)] + self.boxes[1:]
        sp.integrate(snapshot(1, moved))
        ch = {c["id"]: c for c in detect_changes(sp, before)}
        self.assertEqual(ch[cube.id]["change"], "moved")
        self.assertAlmostEqual(sp.blobs[cube.id].box_centre_xy[0], -0.12, delta=0.012)
        others = [c["change"] for i, c in ch.items() if i != cube.id]
        self.assertTrue(all(o == "unchanged" for o in others), ch)

    def test_removed_box_vanishes(self):
        sp = self.fresh()
        before = sp.copy_blobs()
        cube = min(before.values(), key=lambda b: b.box_centre_xy[0])
        sp.integrate(snapshot(1, self.boxes[1:]))
        ch = {c["id"]: c["change"] for c in detect_changes(sp, before)}
        self.assertEqual(ch[cube.id], "vanished")

    def test_sweep_predicts_first_contact(self):
        sp = self.fresh()
        cube = min(sp.blobs.values(), key=lambda b: b.box_centre_xy[0])
        start = pose_pointing_forward(-0.20, -0.25, TABLE_Z + 0.03)
        end = pose_pointing_forward(-0.20, 0.20, TABLE_Z + 0.03)
        pred = predict_motion(sp, self.kin, MotionPlan("left", start, end, finger_q=np.array([0.0, 0.0])))
        ev = pred["first_event"]
        self.assertIsNotNone(ev)
        self.assertEqual(ev["id"], cube.id)
        # fingertips are at the ee origin; the cube's near face is at y = 0.02
        self.assertAlmostEqual(ev["at_distance_m"], 0.27, delta=0.03)
        self.assertIn(ev["reaction"]["kind"], ("slide", "slide_or_topple"))

    def test_clear_path_predicts_nothing(self):
        sp = self.fresh()
        start = pose_pointing_forward(-0.45, -0.25, TABLE_Z + 0.20)
        end = pose_pointing_forward(-0.45, 0.20, TABLE_Z + 0.20)
        pred = predict_motion(sp, self.kin, MotionPlan("left", start, end, finger_q=np.array([0.0, 0.0])))
        self.assertIsNone(pred["first_event"])

    def test_descent_reaches_table(self):
        sp = self.fresh()
        start = pose_pointing_down(-0.45, 0.0, TABLE_Z + 0.15)
        end = pose_pointing_down(-0.45, 0.0, TABLE_Z - 0.02)
        pred = predict_motion(sp, self.kin, MotionPlan("left", start, end, finger_q=np.array([0.05, 0.05])))
        self.assertEqual(pred["first_event"]["target"], "table")
        self.assertAlmostEqual(pred["first_event"]["at_distance_m"], 0.15, delta=0.01)

    def test_tall_post_topples_low_cube_slides(self):
        sp = self.fresh()
        objs = sorted(sp.blobs.values(), key=lambda b: b.box_centre_xy[0])
        cube, post = objs[0], objs[1]
        z = sp.table["z"]
        r_post = reaction_guess(post, [0, 1, 0], [post.box_centre_xy[0], post.box_centre_xy[1], z + 0.13], z)
        r_cube = reaction_guess(cube, [0, 1, 0], [cube.box_centre_xy[0], cube.box_centre_xy[1], z + 0.02], z)
        self.assertEqual(r_post["kind"], "topple")
        self.assertEqual(r_cube["kind"], "slide")

    def test_close_prediction(self):
        sp = self.fresh()
        cube = min(sp.blobs.values(), key=lambda b: b.box_centre_xy[0])
        over = ArmState(pose_pointing_down(-0.20, 0.05, TABLE_Z + 0.02), finger_q=np.array([0.05, 0.05]))
        empty = ArmState(pose_pointing_down(-0.45, 0.0, TABLE_Z + 0.03), finger_q=np.array([0.05, 0.05]))
        self.assertEqual(predict_close(sp, self.kin, "left", over)["expect"], "meets_object")
        self.assertEqual(predict_close(sp, self.kin, "left", over)["between_fingers"][0]["id"], cube.id)
        self.assertEqual(predict_close(sp, self.kin, "left", empty)["expect"], "closes_on_nothing")

    def test_session_ledger_hit_and_quiet(self):
        sess = TaskSpaceSession(self.kin, SpaceConfig())
        sess.observe(snapshot(0, self.boxes))
        cube = min(sess.space.blobs.values(), key=lambda b: b.box_centre_xy[0])
        # push the cube 8 cm along +y
        s0 = ArmState(pose_pointing_forward(-0.20, -0.25, TABLE_Z + 0.03), finger_q=np.array([0.0, 0.0]))
        s1 = ArmState(pose_pointing_forward(-0.20, 0.10, TABLE_Z + 0.03), finger_q=np.array([0.0, 0.0]))
        act = ActionRecord("a1", "move", ["left"], status="reached", before={"left": s0}, after={"left": s1},
                           target_pose={"left": s1.ee_pose_xyz_xyzw})
        sess.begin_action(act)
        pushed = [box(-0.20, 0.13, 0.06, 0.06, 0.05)] + self.boxes[1:]
        res = sess.end_action(act, snapshot(1, pushed))
        self.assertEqual(res["ledger"][0]["verdict"], "hit")
        self.assertEqual(res["ledger"][0]["pairs"][0]["id"], cube.id)
        # a free-space move far from everything
        s2 = ArmState(pose_pointing_forward(-0.45, -0.25, TABLE_Z + 0.25), finger_q=np.array([0.0, 0.0]))
        s3 = ArmState(pose_pointing_forward(-0.45, 0.10, TABLE_Z + 0.25), finger_q=np.array([0.0, 0.0]))
        act2 = ActionRecord("a2", "move", ["left"], status="reached", before={"left": s2}, after={"left": s3},
                            target_pose={"left": s3.ee_pose_xyz_xyzw})
        sess.begin_action(act2)
        res2 = sess.end_action(act2, snapshot(2, pushed))
        self.assertEqual(res2["ledger"][0]["verdict"], "quiet_correct")
        st = sess.ledger.stats()
        self.assertEqual(st["contact_outcomes"].get("confirmed_change"), 1)
        self.assertLess(len(str(sess.summary())), 3500)

    def test_top_view_png(self):
        sp = self.fresh()
        p = os.path.join(self.tmp.name, "top.png")
        img = top_view(sp, p)
        self.assertEqual(img.shape[2], 3)
        with open(p, "rb") as f:
            self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")


class IsolationTests(unittest.TestCase):
    """The sensor-only code path must not be able to reach simulator-internal state."""
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ALLOWED = {"numpy", "PIL", "scene_space"}

    def _sources(self):
        for d, _, files in os.walk(self.ROOT):
            if os.path.basename(d) in ("host_eval", "tests", "__pycache__"):
                continue
            for f in files:
                if f.endswith(".py"):
                    yield os.path.join(d, f)

    def test_only_numpy_and_stdlib_imports(self):
        import sys
        std = set(sys.stdlib_module_names)
        for path in self._sources():
            with open(path) as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    mods = [node.module]
                for m in mods:
                    top = m.split(".")[0]
                    self.assertTrue(top in std or top in self.ALLOWED, "%s imports %s" % (path, m))

    def test_nothing_imports_host_eval_or_opens_private_files(self):
        for path in self._sources():
            with open(path) as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn("host_eval", node.module or "", path)
                if isinstance(node, ast.Import):
                    self.assertFalse(any("host_eval" in a.name for a in node.names), path)
                # string literals that would name a host-private file
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 80:
                    if isinstance(getattr(node, "parent", None), ast.Expr):
                        continue
                    for bad in ("private-physics", "private-observations", "private-tool", "receipts/", "scene_truth"):
                        self.assertNotIn(bad, node.value, "%s mentions %s" % (path, bad))

    def test_public_adapter_refuses_other_directories(self):
        from scene_space.adapters.harness_public import HarnessPublicRun
        with self.assertRaises(ValueError):
            HarnessPublicRun(self.ROOT)


if __name__ == "__main__":
    unittest.main()
