"""Offline tests: synthetic scenes with known sizes, a small 6-joint arm, and
round trips through both adapters. No simulator, no recorded data needed.

Run from work/ora-task-compat/spatial/:  python -m pytest multiview/tests -q
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from multiview import fusion, geometry as g, render, synthetic, view_planner  # noqa: E402
from multiview.adapters import real_robot, sim_harness  # noqa: E402
from multiview.frames import Frame  # noqa: E402
from multiview.kinematics import Arm  # noqa: E402
from multiview.rig import ArmRig, Rig  # noqa: E402

TABLE_Z = 0.75
TABLE = ((-0.7, -0.5, TABLE_Z - 0.04), (0.7, 0.5, TABLE_Z), (120, 70, 40))
RED = ((-0.25, -0.05, TABLE_Z), (-0.15, 0.05, TABLE_Z + 0.08), (200, 40, 40))      # 10 x 10 x 8 cm
GREEN = ((0.10, 0.10, TABLE_Z), (0.16, 0.22, TABLE_Z + 0.04), (40, 180, 60))       # 6 x 12 x 4 cm
BLUE = ((0.20, -0.20, TABLE_Z), (0.24, -0.16, TABLE_Z + 0.03), (40, 60, 200))      # 4 x 4 x 3 cm
K_HEAD = synthetic.intrinsics(288.0)
K_WRIST = synthetic.intrinsics(397.0)
HEAD = g.look_at((0.0, -0.75, 1.45), (0.0, 0.0, TABLE_Z))
SIDE_L = g.look_at((-0.55, 0.35, 1.05), (0.0, 0.0, TABLE_Z))
SIDE_R = g.look_at((0.55, 0.40, 1.05), (0.0, 0.0, TABLE_Z))

URDF = """<?xml version="1.0"?>
<robot name="test_arm">
  <link name="base_link"/><link name="link1"/><link name="link2"/><link name="link3"/>
  <link name="link4"/><link name="link5"/><link name="link6"/><link name="tip"/>
  <link name="finger_a"/><link name="finger_b"/>
  <joint name="joint1" type="revolute"><parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0.075" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/></joint>
  <joint name="joint2" type="revolute"><parent link="link1"/><child link="link2"/>
    <origin xyz="0.02 0.027 0.07" rpy="-1.5708 0 0"/><axis xyz="0 0 -1"/><limit lower="-3.14" upper="0"/></joint>
  <joint name="joint3" type="revolute"><parent link="link2"/><child link="link3"/>
    <origin xyz="-0.236 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3.14" upper="0"/></joint>
  <joint name="joint4" type="revolute"><parent link="link3"/><child link="link4"/>
    <origin xyz="0.228 -0.0727 0.0045" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-1.79" upper="1.69"/></joint>
  <joint name="joint5" type="revolute"><parent link="link4"/><child link="link5"/>
    <origin xyz="0.087 -0.048 -0.0307" rpy="-1.5708 0 0"/><axis xyz="0 0 1"/><limit lower="-1.57" upper="1.57"/></joint>
  <joint name="joint6" type="revolute"><parent link="link5"/><child link="link6"/>
    <origin xyz="0.0365 0 0.048" rpy="0 1.5708 0"/><axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14"/></joint>
  <joint name="tip_fixed" type="fixed"><parent link="link6"/><child link="tip"/>
    <origin xyz="0 0 0.166" rpy="3.1416 -1.5708 0"/></joint>
  <joint name="slide_a" type="prismatic"><parent link="tip"/><child link="finger_a"/>
    <origin xyz="-0.04 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="0" upper="0.05"/></joint>
  <joint name="slide_b" type="prismatic"><parent link="tip"/><child link="finger_b"/>
    <origin xyz="-0.04 0 0" rpy="0 0 0"/><axis xyz="0 -1 0"/><limit lower="0" upper="0.05"/></joint>
</robot>
"""
Q_HOME = np.array([0.0, -1.0, -1.2, 0.0, 0.0, 0.0])
# Camera 6 cm behind and 8 cm above the tip, looking forward and down (like the B601 wrist mount).
T_TIP_CAM = np.array([[0.0, 0.836, 0.549, -0.06], [1.0, 0.0, 0.0, 0.0], [0.0, 0.549, -0.836, 0.08], [0, 0, 0, 1.0]])


@pytest.fixture()
def urdf(tmp_path):
    path = tmp_path / 'robot' / 'robot.urdf'
    path.parent.mkdir()
    path.write_text(URDF)
    return path


def scene_frames(boxes, cams=(('head', K_HEAD, HEAD), ('side_l', K_WRIST, SIDE_L), ('side_r', K_WRIST, SIDE_R)), t=0.0):
    return [synthetic.make_frame(name, name, boxes, K, T, t, table=TABLE) for name, K, T in cams]


def blob_near(result, xy, tol=0.03):
    for b in result.blobs:
        centre = (b.box_lo + b.box_hi) / 2
        if np.linalg.norm(centre[:2] - np.asarray(xy)) < tol:
            return b
    return None


# ------------------------------------------------------------------ geometry
def test_pose_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        T = g.pose_to_matrix(np.concatenate([rng.normal(size=3), q]))
        back = g.pose_to_matrix(g.matrix_to_pose(T))
        assert np.allclose(T, back, atol=1e-9)
        assert np.allclose(g.invert(T) @ T, np.eye(4), atol=1e-9)


def test_look_at_centres_target():
    T = g.look_at((0.3, -0.4, 1.2), (0.05, 0.1, 0.8), roll=0.7)
    u, v, z = g.project(g.transform(g.invert(T), np.array([[0.05, 0.1, 0.8]])), K_HEAD)
    assert abs(u[0] - 320) < 1e-6 and abs(v[0] - 240) < 1e-6 and z[0] > 0
    assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9) and np.linalg.det(T[:3, :3]) > 0.999


def test_connected_components():
    a = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [5, 5, 5], [5, 6, 5], [9, 9, 9]])
    labels = g.connected_components(a)
    assert labels[0] == labels[1] == labels[2] == 0
    assert labels[3] == labels[4] == 1 and labels[5] == 2


def test_convex_hull_small_exact_and_large_within_a_column():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5], [0.2, 0.9]])
    hull = g.convex_hull_2d(square)
    assert len(hull) == 4 and g.inside_convex(square, hull, 1e-12).all()
    assert not g.inside_convex(np.array([[1.2, 0.5]]), hull)[0]
    pts = np.random.default_rng(0).normal(size=(50000, 2))
    big = g.convex_hull_2d(pts)
    assert g.inside_convex(pts, big, np.ptp(pts[:, 0]) / 1000).all()
    assert not g.inside_convex(pts, big, -0.5).all()


def test_backproject_project_round_trip():
    depth = np.full((480, 640), 1.3, dtype=np.float32)
    pts, v, u = g.backproject(depth, K_HEAD)
    uu, vv, z = g.project(pts, K_HEAD)
    assert np.allclose(uu, u, atol=1e-6) and np.allclose(vv, v, atol=1e-6) and np.allclose(z, 1.3)


# ------------------------------------------------------------------ fusion
def test_fusion_recovers_plane_and_boxes():
    result = fusion.fuse(scene_frames([RED, GREEN, BLUE]))
    assert abs(result.plane.offset - TABLE_Z) < 0.002
    assert result.plane.normal[2] > 0.9999
    assert len(result.blobs) == 3
    for lo, hi, _ in (RED, GREEN, BLUE):
        lo, hi = np.array(lo), np.array(hi)
        b = blob_near(result, (lo[:2] + hi[:2]) / 2)
        assert b is not None
        assert np.all(np.abs((b.box_hi - b.box_lo)[:2] - (hi - lo)[:2]) < 0.012)
        assert abs(b.height_m - (hi[2] - TABLE_Z)) < 0.006
        assert b.viewpoints == 3 and b.cross_view_residual_m is not None and b.cross_view_residual_m < 0.004
    json.dumps(result.summary())                         # serialisable


def test_second_view_reveals_what_the_first_cannot_see():
    wall = ((-0.05, -0.20, TABLE_Z), (0.05, -0.17, TABLE_Z + 0.25), (90, 90, 90))    # tall, between head camera and the cube
    hidden = ((-0.02, -0.12, TABLE_Z), (0.02, -0.08, TABLE_Z + 0.03), (240, 200, 0))
    frames = scene_frames([wall, hidden])
    alone = fusion.fuse(frames[:1])
    assert blob_near(alone, (0.0, -0.10), 0.02) is None
    both = fusion.fuse(frames)
    b = blob_near(both, (0.0, -0.10), 0.02)
    assert b is not None
    assert b.views['head']['status'] == 'blocked'
    assert b.views['side_l']['status'] == 'seen' or b.views['side_r']['status'] == 'seen'


def test_more_views_cover_more_surface():
    frames = scene_frames([RED])
    one = blob_near(fusion.fuse(frames[:1]), (-0.2, 0.0))
    three = blob_near(fusion.fuse(frames), (-0.2, 0.0))
    assert three.voxels > 1.3 * one.voxels
    assert 'seen from one viewpoint only' in ' '.join(one.notes)


def test_newer_view_removes_what_moved_away():
    before = scene_frames([RED, GREEN], cams=(('head', K_HEAD, HEAD),), t=0.0)
    after = scene_frames([GREEN], cams=(('head', K_HEAD, HEAD),), t=10.0)
    before[0].frame_id, after[0].frame_id = 'old', 'new'
    result = fusion.fuse(before + after)
    assert blob_near(result, (-0.2, 0.0)) is None
    assert blob_near(result, (0.13, 0.16)) is not None
    assert any('scene changed' in w for w in result.warnings)


def test_same_camera_twice_is_one_viewpoint():
    a = scene_frames([RED], cams=(('head', K_HEAD, HEAD),), t=0.0)
    b = scene_frames([RED], cams=(('head', K_HEAD, HEAD),), t=5.0)
    a[0].frame_id, b[0].frame_id = 'first', 'second'
    blob = blob_near(fusion.fuse(a + b), (-0.2, 0.0))
    assert blob.viewpoints == 1 and blob.confidence <= 0.6


def test_robot_boxes_are_dropped():
    arm_like = ((-0.45, -0.30, TABLE_Z + 0.05), (-0.35, -0.20, TABLE_Z + 0.30), (180, 180, 180))
    frames = scene_frames([RED, arm_like])
    assert blob_near(fusion.fuse(frames), (-0.40, -0.25)) is not None
    box = (np.eye(4), np.array(arm_like[0]) - 0.02, np.array(arm_like[1]) + 0.02)
    for f in frames:
        f.robot_boxes = [box]
    result = fusion.fuse(frames)
    assert blob_near(result, (-0.40, -0.25)) is None and blob_near(result, (-0.2, 0.0)) is not None
    assert all(s['points_dropped_as_robot'] > 0 for s in result.frames)


def test_fusion_under_assumed_sensor_noise_and_pose_error():
    rng = np.random.default_rng(3)
    frames = scene_frames([RED, GREEN, BLUE])
    for f in frames:
        f.depth_m = synthetic.stereo_like_noise(f.depth_m, f.K, rng)
        if f.camera != 'head':
            f.T_base_cam = synthetic.pose_error(f.T_base_cam, rng, 0.003, np.radians(0.3))
    result = fusion.fuse(frames)
    assert abs(result.plane.offset - TABLE_Z) < 0.005
    for lo, hi, _ in (RED, GREEN, BLUE):
        b = blob_near(result, (np.array(lo[:2]) + np.array(hi[:2])) / 2, 0.03)
        assert b is not None and abs(b.height_m - (hi[2] - TABLE_Z)) < 0.012


def test_plane_alignment_recovers_a_known_pose_error():
    frames = scene_frames([RED, GREEN, BLUE])
    wrong = np.eye(4)
    wrong[:3, :3] = g.look_at((0, 0, 0), (0.0, np.sin(np.radians(0.6)), -np.cos(np.radians(0.6))))[:3, :3] @ \
        g.look_at((0, 0, 0), (0, 0, -1))[:3, :3].T                 # 0.6 degree tilt about x
    wrong[:3, 3] = (0.0, 0.0, 0.007)                               # and 7 mm too high
    frames[1].T_base_cam = wrong @ frames[1].T_base_cam
    off = fusion.fuse(frames, plane_align=False, reference_frame_id='head')
    on = fusion.fuse(frames, reference_frame_id='head')
    info = next(s['plane_alignment'] for s in on.frames if s['frame_id'] == 'side_l')
    assert info['applied'] and 0.4 < info['tilt_deg'] < 0.8
    red_off, red_on = blob_near(off, (-0.2, 0.0), 0.04), blob_near(on, (-0.2, 0.0), 0.04)
    assert red_on.cross_view_residual_m < 0.5 * red_off.cross_view_residual_m
    assert abs(red_on.height_m - 0.08) < 0.006
    assert next(s['plane_alignment'] for s in on.frames if s['frame_id'] == 'side_r').get('reason') == 'views already agree'


def test_large_flat_object_is_not_mistaken_for_a_pose_error():
    slab = ((-0.30, -0.15, TABLE_Z), (0.30, 0.20, TABLE_Z + 0.015), (30, 30, 120))     # low and wide, fills a close view
    close = g.look_at((0.0, -0.05, TABLE_Z + 0.35), (0.0, 0.02, TABLE_Z))
    frames = scene_frames([slab], cams=(('head', K_HEAD, HEAD), ('close', K_WRIST, close)))
    result = fusion.fuse(frames, reference_frame_id='head')
    info = next(s['plane_alignment'] for s in result.frames if s['frame_id'] == 'close')
    assert not info['applied']
    b = blob_near(result, (0.0, 0.025), 0.03)
    assert b is not None and abs(b.height_m - 0.015) < 0.004


def test_plane_without_up_hint():
    result = fusion.fuse(scene_frames([RED]), up=None)
    assert abs(abs(result.plane.offset) - TABLE_Z) < 0.003 and abs(result.plane.normal[2]) > 0.999


def test_unknown_parameter_is_refused():
    with pytest.raises(TypeError):
        fusion.fuse(scene_frames([RED]), voxel=0.01)


def test_shared_naming_export():
    from multiview import interop
    result = fusion.fuse(scene_frames([RED, GREEN]))
    frames = interop.camera_frames(result, pose_sigma_m={'head': 0.002})
    assert [f['camera'] for f in frames] == ['head', 'side_l', 'side_r']
    assert frames[0]['T_world_cam'].shape == (4, 4) and frames[0]['depth_m'].dtype == np.float32
    assert frames[0]['pose_sigma_m'] == 0.002 and frames[1]['pose_sigma_m'] is None
    assert interop.pose_source_tag('joint readings x URDF forward kinematics x wrist mount') == 'kinematics'
    assert interop.pose_source_tag('published per-observation calibration') == 'fixed_calibration'
    lumps = interop.blobs(result)
    red = min(lumps, key=lambda b: np.hypot(b['centre_m'][0] + 0.2, b['centre_m'][1]))
    assert abs(red['size_lwh_m'][2] - 0.08) < 0.006 and red['base_above_table_m'] < 0.02
    assert red['cameras'] == ['head', 'side_l', 'side_r'] and red['status'] == 'present'
    json.dumps(lumps)


# ------------------------------------------------------------------ rendering
def test_collage_layout_and_markers():
    frames = scene_frames([RED, GREEN, BLUE])
    result = fusion.fuse(frames)
    image, layout = render.collage(frames, result)
    assert image.shape == (960, 1280, 3) and image.dtype == np.uint8
    assert [t['tile'] for t in layout['tiles']] == ['A', 'B', 'C', 'TOP']
    assert (np.all(image == np.array(render.MARK, dtype=np.uint8), axis=2)).sum() > 200
    top = layout['tiles'][-1]['top_view']
    assert top['pixels_per_metre'] > 100
    # a blob centre maps to the pixel the top view says it does
    b = blob_near(result, (-0.2, 0.0))
    col = (b.centroid @ np.array(top['axis_right']) - top['origin_pixel_of'][0]) * top['pixels_per_metre']
    row = top['title_strip_px'] + (top['origin_pixel_of'][1] - b.centroid @ np.array(top['axis_up'])) * top['pixels_per_metre']
    tile = image[480:, 640:]
    assert tuple(tile[int(row), int(col)]) != render.UNSEEN_GROUND


def test_text_renders_every_character():
    assert render.text_mask('A HEAD T=3.4S 0123456789').sum() > 100


# ------------------------------------------------------------------ kinematics
def test_fk_ik_round_trip(urdf):
    arm = Arm(urdf, 'tip')
    assert arm.dof == 6
    rng = np.random.default_rng(1)
    solved = 0
    for _ in range(20):
        q = rng.uniform(arm.lower + 0.3, arm.upper - 0.3)
        T = arm.fk(q)
        got, ok, perr, rerr = arm.ik(T, q + rng.normal(size=6) * 0.15)
        if ok:
            solved += 1
            assert np.linalg.norm(arm.fk(got)[:3, 3] - T[:3, 3]) < 1.5e-3
            assert np.all(got >= arm.lower) and np.all(got <= arm.upper)
    assert solved >= 17


def test_jacobian_matches_finite_differences(urdf):
    arm = Arm(urdf, 'tip')
    q = Q_HOME + 0.2
    T, J = arm.jacobian(q)
    for k in range(6):
        dq = np.zeros(6)
        dq[k] = 1e-6
        assert np.allclose((arm.fk(q + dq)[:3, 3] - T[:3, 3]) / 1e-6, J[:3, k], atol=1e-5)


def test_link_poses_include_fingers(urdf):
    arm = Arm(urdf, 'tip')
    poses = arm.link_poses(Q_HOME, {'slide_a': 0.03})
    assert np.allclose(poses['tip'], arm.fk(Q_HOME))
    assert abs(np.linalg.norm(poses['finger_a'][:3, 3] - poses['finger_b'][:3, 3]) - 0.03) < 1e-9


def make_rig(urdf):
    base = np.eye(4)
    base[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    base[:3, 3] = (-0.3, -0.45, TABLE_Z)
    arm = ArmRig(name='left', urdf=str(urdf), tip_link='tip', T_ref_base=base, camera='left_wrist',
                 T_tip_cam=T_TIP_CAM, finger_joints=['slide_a', 'slide_b'])
    return Rig(reference_frame='test', arms={'left': arm}, fixed_cameras={'head': HEAD},
               workspace_lo=(-1.0, -1.0, 0.0), workspace_hi=(1.0, 1.0, 2.0))


def test_work_volume_keeps_the_floor_out(urdf):
    rig = make_rig(urdf)
    rig.workspace_lo = rig.workspace_hi = None
    lo, hi, source = rig.work_volume()
    assert 'reach' in source and lo[2] > 0.2 and hi[2] > TABLE_Z + 0.5
    assert lo[0] < -0.9 and hi[0] > 0.3 and lo[1] < -1.0 and hi[1] > 0.2
    # a floor far larger than the table, seen by every camera, must not be taken for the support plane
    floor = ((-3.0, -3.0, -0.02), (3.0, 3.0, 0.0), (90, 90, 90))
    small_table = ((-0.45, -0.35, TABLE_Z - 0.04), (0.25, 0.25, TABLE_Z), (120, 70, 40))
    frames = [synthetic.make_frame(n, n, [floor, RED], K, T, table=small_table)
              for n, K, T in (('head', K_HEAD, HEAD), ('side_l', K_WRIST, SIDE_L), ('side_r', K_WRIST, SIDE_R))]
    result = fusion.fuse(frames, region_lo_m=lo.tolist(), region_hi_m=hi.tolist())
    assert abs(result.plane.offset - TABLE_Z) < 0.003 and blob_near(result, (-0.2, 0.0)) is not None


# ------------------------------------------------------------------ view planning
def test_planned_views_look_at_the_target_within_limits(urdf):
    rig = make_rig(urdf)
    arm = rig.arms['left']
    target = np.array([-0.15, -0.10, TABLE_Z + 0.03])
    plan = view_planner.plan_views(arm, K_WRIST, (640, 480), target, 0.06, Q_HOME,
                                   existing_view_dirs=[HEAD[:3, 3] - target], workspace_lo=rig.workspace_lo,
                                   workspace_hi=rig.workspace_hi, min_height_m=TABLE_Z, views=3)
    assert len(plan['views']) == 3
    dirs = []
    for v in plan['views']:
        q = np.array(v['joint_positions'])
        assert np.all(q >= arm.arm.lower) and np.all(q <= arm.arm.upper)
        T_cam = arm.camera_pose(q=q)                       # from joints alone, as a real robot would
        u, vv, z = g.project(g.transform(g.invert(T_cam), target[None]), K_WRIST)
        assert abs(u[0] - 320) < 6 and abs(vv[0] - 240) < 6
        assert 0.12 < z[0] < 1.2
        assert T_cam[2, 3] > TABLE_Z + 0.05
        assert v['checks']['scene_collision'] is False
        dirs.append((T_cam[:3, 3] - target) / np.linalg.norm(T_cam[:3, 3] - target))
        assert np.allclose(g.pose_to_matrix(v['tip_pose_xyz_xyzw']), arm.tip_pose(q), atol=2e-3)
    head_dir = (HEAD[:3, 3] - target) / np.linalg.norm(HEAD[:3, 3] - target)
    assert all(np.degrees(np.arccos(d @ head_dir)) > 15 for d in dirs)
    assert np.degrees(np.arccos(np.clip(dirs[0] @ dirs[1], -1, 1))) > 15
    args = sim_harness.move_pose_arguments(plan['views'][0])
    assert args['targets']['left']['orientation_mode'] == 'absolute_quaternion'


def test_planner_keeps_clear_of_measured_surfaces(urdf):
    rig = make_rig(urdf)
    arm = rig.arms['left']
    target = np.array([-0.15, -0.10, TABLE_Z + 0.03])
    common = dict(existing_view_dirs=[HEAD[:3, 3] - target], min_height_m=TABLE_Z, views=4)
    free = view_planner.plan_views(arm, K_WRIST, (640, 480), target, 0.06, Q_HOME, **common)
    # a block of measured surface points right where the first freely chosen camera would sit
    eye = np.array(free['views'][0]['camera_pose_xyz_xyzw'][:3])
    block = eye + (np.random.default_rng(0).random((400, 3)) - 0.5) * 0.08
    plan = view_planner.plan_views(arm, K_WRIST, (640, 480), target, 0.06, Q_HOME, occupied_points=block, **common)
    assert plan['views'] and any('measured surface' in k for k in plan['rejected'])
    for v in plan['views']:
        cam = np.array(v['camera_pose_xyz_xyzw'][:3])
        assert np.linalg.norm(block - cam, axis=1).min() >= 0.06 - 1e-3
        ray = target - cam
        along = np.clip((block - cam) @ ray / (ray @ ray), 0, 1)
        assert np.linalg.norm(block - (cam + along[:, None] * ray), axis=1).min() >= 0.015 - 2e-3
        assert v['checks']['measured_surfaces'] is True and v['checks']['unseen_space'] is False


def test_planner_reports_unreachable_region(urdf):
    rig = make_rig(urdf)
    plan = view_planner.plan_views(rig.arms['left'], K_WRIST, (640, 480), (2.5, 2.5, TABLE_Z), 0.05, Q_HOME)
    assert plan['views'] == [] and sum(plan['rejected'].values()) > 0


# ------------------------------------------------------------------ adapters
def test_recorded_folder_round_trip(urdf, tmp_path):
    rig = make_rig(urdf)
    arm = rig.arms['left']
    q_view = np.array([0.4, -1.3, -1.5, 0.3, 0.2, 0.1])
    wrist_pose = arm.camera_pose(q=q_view)
    boxes = [RED, GREEN]
    frames = [synthetic.make_frame('head', 'head', boxes, K_HEAD, HEAD, 1.0, table=TABLE),
              synthetic.make_frame('left_wrist', 'left_wrist', boxes, K_WRIST, wrist_pose, 1.0, table=TABLE)]
    folder = tmp_path / 'recording'
    real_robot.export_recorded_folder(folder, frames, rig, [{'t_s': 1.0, 'arm': 'left', 'q': q_view.tolist(), 'fingers': [0.02, 0.02]}])
    source = real_robot.RecordedFolderSource(folder)
    loaded = source.capture()
    assert sorted(f.camera for f in loaded) == ['head', 'left_wrist']
    wrist = next(f for f in loaded if f.camera == 'left_wrist')
    assert 'forward kinematics' in wrist.pose_source
    assert np.allclose(wrist.T_base_cam, wrist_pose, atol=1e-9)
    ok = np.isfinite(frames[1].depth_m)
    assert np.nanmax(np.abs(wrist.depth_m[ok] - frames[1].depth_m[ok])) <= 0.0005 + 1e-6      # 1 mm quantisation
    direct, reread = fusion.fuse(frames), fusion.fuse(loaded, edge_jump_ratio=0.04)
    assert len(direct.blobs) == len(reread.blobs) == 2
    for b in direct.blobs:
        other = blob_near(reread, ((b.box_lo + b.box_hi) / 2)[:2], 0.01)
        assert other is not None and np.allclose(other.box_hi - other.box_lo, b.box_hi - b.box_lo, atol=0.011)


def test_recorded_folder_refuses_stale_joint_reading(urdf, tmp_path):
    rig = make_rig(urdf)
    pose = rig.arms['left'].camera_pose(q=Q_HOME)
    frames = [synthetic.make_frame('left_wrist', 'left_wrist', [RED], K_WRIST, pose, 2.0, table=TABLE)]
    real_robot.export_recorded_folder(tmp_path / 'r', frames, rig, [{'t_s': 1.0, 'arm': 'left', 'q': Q_HOME.tolist()}])
    with pytest.raises(ValueError):
        real_robot.RecordedFolderSource(tmp_path / 'r').capture()


def test_capture_views_skips_unreached(urdf):
    class Mover:
        def move_joints(self, arm, q, timeout_s):
            return q[0] < 1.0

    class Source:
        def capture(self):
            return [synthetic.make_frame('cam', 'left_wrist', [RED], K_WRIST, SIDE_L, table=TABLE)]
    views = [{'index': 0, 'arm': 'left', 'joint_positions': [0.0] * 6}, {'index': 1, 'arm': 'left', 'joint_positions': [2.0] * 6}]
    frames, log = real_robot.capture_views(Mover(), Source(), views, sleep=lambda s: None)
    assert [f.frame_id for f in frames] == ['view0/cam'] and [r['arrived'] for r in log] == [True, False]


def write_harness_observation(run, urdf, obs_id, sequence, q, sim_s, boxes):
    """A public observation directory shaped like the harness's, from synthetic frames."""
    from PIL import Image
    import io
    import zipfile
    rig = make_rig(urdf)
    arm = rig.arms['left']
    public = run / 'public'
    (public / 'robot/design').mkdir(parents=True, exist_ok=True)
    (public / 'robot/design/robot.urdf').write_text(URDF)
    (public / 'robot/geometry-index.json').write_text(json.dumps({'controlled_link': 'tip'}))
    d = public / 'observations' / obs_id
    cams = {'head': (K_HEAD, HEAD), 'left_wrist': (K_WRIST, arm.camera_pose(q=q))}
    packet = {'observation_id': obs_id, 'sequence': sequence, 'simulation_seconds': sim_s, 'project_seconds': sim_s,
              'proprioception': {'end_effectors': {'left': {
                  'pose_xyz_xyzw': g.matrix_to_pose(arm.tip_pose(q)).tolist(), 'arm_joint_qpos': list(map(float, q)),
                  'gripper_finger_qpos': [0.02, 0.02]}}}, 'cameras': {}}
    for name, (K, T) in cams.items():
        (d / name).mkdir(parents=True)
        depth, rgb = synthetic.render(boxes, K, T, table=TABLE)
        Image.fromarray(rgb).save(d / name / 'rgb.jpg', quality=75)
        buf = io.BytesIO()
        np.save(buf, depth, allow_pickle=False)
        with zipfile.ZipFile(d / name / 'depth.npz', 'w') as z:
            z.writestr('depth.npy', buf.getvalue())
        (d / name / 'calibration.json').write_text(json.dumps({
            'intrinsic_cv': K.tolist(), 'cam2world_cv': T.tolist(), 'depth_kind': 'distance_to_image_plane',
            'image_size': [640, 480]}))
        packet['cameras'][name] = {}
    (d / 'packet.json').write_text(json.dumps(packet))
    return d


def test_sim_adapter_kinematic_pose_matches_published(urdf, tmp_path):
    run = tmp_path / 'run'
    first = write_harness_observation(run, urdf, 'obs-a', 0, Q_HOME, 1.0, [RED, GREEN])
    q2 = np.array([0.4, -1.3, -1.5, 0.3, 0.2, 0.1])
    second = write_harness_observation(run, urdf, 'obs-b', 1, q2, 2.0, [RED, GREEN])
    assert [d.name for d in sim_harness.list_observations(run)] == ['obs-a', 'obs-b']
    rig = sim_harness.estimate_rig(first, run)
    assert np.allclose(rig.arms['left'].T_tip_cam, T_TIP_CAM, atol=1e-6)
    assert rig.arms['left'].finger_joints == ['slide_a', 'slide_b']
    published = sim_harness.read_observation(second, rig=rig, pose_source='published')
    kinematic = sim_harness.read_observation(second, rig=rig, pose_source='kinematic')
    for a, b in zip(published, kinematic):
        assert np.allclose(a.T_base_cam, b.T_base_cam, atol=1e-6)
    wrist = next(f for f in kinematic if f.camera == 'left_wrist')
    assert 'forward kinematics' in wrist.pose_source and wrist.rgb.shape == (480, 640, 3)
    result = fusion.fuse(kinematic)
    assert blob_near(result, (-0.2, 0.0)) is not None


def test_cli_fuse_and_plan(urdf, tmp_path, capsys):
    from multiview import cli
    run = tmp_path / 'run'
    write_harness_observation(run, urdf, 'obs-a', 0, Q_HOME, 1.0, [RED, GREEN])
    cli.main(['fuse', '--run', str(run), '--out', str(tmp_path / 'out')])
    summary = json.loads((tmp_path / 'out/fusion.json').read_text())
    assert summary['schema'] == 'zoetic.multiview-fusion.v0' and (tmp_path / 'out/collage.jpg').stat().st_size > 10000
    assert np.load(tmp_path / 'out/cloud.npz')['points'].shape[1] == 3
    cli.main(['plan', '--run', str(run), '--arm', 'left', '--target', '-0.15', '-0.10', str(TABLE_Z + 0.03),
              '--min-height', str(TABLE_Z), '--out', str(tmp_path / 'plan.json')])
    plan = json.loads((tmp_path / 'plan.json').read_text())
    assert plan['views'] and len(plan['move_pose_arguments']) == len(plan['views'])


# ------------------------------------------------------------------ isolation
def test_core_imports_no_simulator_and_reads_no_private_data():
    package = HERE.parent
    core = ['frames.py', 'geometry.py', 'fusion.py', 'render.py', 'kinematics.py', 'rig.py', 'view_planner.py', 'synthetic.py',
            'interop.py']
    banned = re.compile(r'^\s*(?:import|from)\s+(isaac|omni|pxr|carb|torch|robodojo|curobo|cv2|scipy|PIL|formal_|backend_)', re.M)
    for name in core:
        assert not banned.search((package / name).read_text()), name
    sim_banned = re.compile(r'^\s*(?:import|from)\s+(isaac|omni|pxr|carb|robodojo|curobo|formal_|backend_)', re.M)
    for path in list(package.glob('*.py')) + list((package / 'adapters').glob('*.py')):
        text = path.read_text()
        assert not sim_banned.search(text), path.name
        for line in text.splitlines():
            code = line.split('#')[0]
            if any(q in code for q in ("'private", '"private', 'scene_truth', '.usd')):
                raise AssertionError('%s touches private or scene data: %s' % (path.name, line.strip()))
