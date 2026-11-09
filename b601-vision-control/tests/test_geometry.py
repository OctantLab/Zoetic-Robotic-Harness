"""Analytic geometry, uncertainty, provenance and approved-RPC boundary tests."""
import copy
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
from PIL import Image

from audit import canonical
from broker import Broker
from geometry import (Calibration, GeometryService, OPTICAL, backproject, digest,
                      fit_plane, robot_pose, transform_points)
from observations import SensorStore
from test_boundary import MemoryAudit

ROOT = Path(__file__).resolve().parents[1]


def calibration_fixture(robot, k, cameras=('fixed',), transform=None):
    """Synthetic calibration ONLY for tests, never installed as live calibration."""
    transform = np.eye(4) if transform is None else transform
    return {"schema_version": 1, "source": "independent_rgbd_robot_correspondences",
            "robot_model_sha256": digest(robot), "cameras": {c: {
                "version": "synthetic-test", "parent_frame": "base_link" if c == 'fixed' else 'gripper_end',
                "T_parent_camera": transform.tolist(), "intrinsics": k,
                "optical_frame": OPTICAL, "depth_kind": "optical_z_m",
                "validation": {"fit_count": 6, "holdout_count": 3, "fit_rmse_m": .001,
                               "holdout_rmse_m": .002, "max_error_m": .003, "measurement_uncertainty_m": .001},
                "evidence_sha256": 'a'*64} for c in cameras}}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.audit = MemoryAudit()
        self.k = dict(fx=200., fy=200., cx=50., cy=50., width=100, height=100)
        stamp = time.monotonic_ns()
        self.packet = {'observation_id': 'obs1', 'timestamp_ns': stamp,
            'cameras': {c: {'rgb': c+'.png', 'depth': c+'.npy', 'intrinsics': self.k,
                           'depth_unit': 'm', 'timestamp_ns': stamp} for c in ('fixed','wrist')},
            'robot': {'joint_positions': [0.,-1.,-1.,0.,0.,0.,.02,.02], 'joint_velocities': [0.]*8,
                      'measured_efforts': None, 'effort_units': ['Nm']*6+['N']*2,
                      'gripper_opening_m': .04, 'timestamp_ns': stamp}, 'calibration': {'status':'unavailable'}}
        for c in ('fixed', 'wrist'):
            Image.fromarray(np.zeros((100,100,3), np.uint8)).save(self.root/(c+'.png'))
            np.save(self.root/(c+'.npy'), np.full((100,100), .5, np.float32))
        self.write()
        self.robot = json.loads((ROOT/'robot.json').read_text())
        self.store = SensorStore(self.root, self.audit)
        self.geo = GeometryService(self.store, self.robot)

    def write(self):
        (self.root/'latest.json').write_text(json.dumps(self.packet))

    def calibration(self, **kwargs):
        return calibration_fixture(self.robot, self.k, **kwargs)

    def test_metric_backprojection_and_missing_base_remain_explicit(self):
        out = self.geo.geometry_query('fixed', points=[[50,50],[70,30]])
        np.testing.assert_allclose(out['points'][0]['camera_xyz_m'], [0,0,.5])
        np.testing.assert_allclose(out['points'][1]['camera_xyz_m'], [.05,-.05,.5])
        self.assertIsNone(out['points'][0]['base_xyz_m'])
        self.assertEqual(out['calibration']['status'], 'unavailable')
        self.assertEqual(out['camera_frame'], OPTICAL)
        self.assertEqual(out['depth_sha256'], __import__('hashlib').sha256((self.root/'fixed.npy').read_bytes()).hexdigest())
        projection = self.geo.geometry_query('fixed', base_points_m=[[0,0,.5]])
        self.assertEqual(projection['status'], 'calibration_required')
        self.assertEqual(projection['base_points'], [])

    def test_nonidentity_calibration_roundtrip_and_behind_camera(self):
        t = np.array([[0,-1,0,.2],[1,0,0,-.1],[0,0,1,.3],[0,0,0,1.]])
        geo = GeometryService(self.store, self.robot, self.calibration(transform=t))
        p = geo.geometry_query('fixed', points=[[70,30]])['points'][0]
        np.testing.assert_allclose(p['base_xyz_m'], [.25,-.05,.8])
        result = geo.geometry_query('fixed', base_points_m=[p['base_xyz_m'],[.2,-.1,.1]])
        np.testing.assert_allclose(result['base_points'][0]['pixel_uv'], [70,30])
        self.assertFalse(result['base_points'][1]['in_front'])

    def test_wrist_uses_joint_feedback_from_selected_observation(self):
        geo = GeometryService(self.store, self.robot, self.calibration(cameras=('wrist',)))
        first = geo.geometry_query('wrist', points=[[50,50]])
        expected = transform_points(robot_pose(self.robot, self.packet['robot']['joint_positions']), [0,0,.5])
        np.testing.assert_allclose(first['points'][0]['base_xyz_m'], expected)
        self.packet['observation_id'] = 'obs2'
        self.packet['timestamp_ns'] += 1
        self.packet['robot']['timestamp_ns'] += 1
        self.packet['robot']['joint_positions'][0] += .5
        for c in self.packet['cameras'].values(): c['timestamp_ns'] += 1
        self.write()
        second = geo.geometry_query('wrist', points=[[50,50]])
        self.assertFalse(np.allclose(first['points'][0]['base_xyz_m'], second['points'][0]['base_xyz_m']))
        old = geo.geometry_query('wrist', points=[[50,50]], observation_id='obs1')
        np.testing.assert_allclose(old['points'][0]['base_xyz_m'], expected)
        self.assertEqual(old['robot_feedback_sha256'], first['robot_feedback_sha256'])

    def test_intrinsics_drift_disables_base_coordinates(self):
        doc = self.calibration()
        doc['cameras']['fixed']['intrinsics'] = dict(self.k, fx=100.)
        geo = GeometryService(self.store, self.robot, doc)
        result = geo.geometry_query('fixed', points=[[50,50]])
        self.assertIsNone(result['points'][0]['base_xyz_m'])
        self.assertEqual(result['calibration']['status'], 'intrinsics_mismatch')

    def test_invalid_and_mixed_depth_have_no_fabricated_confidence(self):
        d = np.full((100,100), np.nan, np.float32)
        d[0,0] = np.inf; d[0,1] = 0; d[0,2] = -1
        np.save(self.root/'fixed.npy', d)
        out = self.geo.geometry_query('fixed', points=[[50,50]])
        p = out['points'][0]
        self.assertFalse(p['valid']); self.assertIsNone(p['camera_xyz_m'])
        json.dumps(out, allow_nan=False)
        self.store = SensorStore(self.root, self.audit)
        d[:] = .5; d[:,50:] = .8
        np.save(self.root/'fixed.npy', d)
        geo = GeometryService(self.store, self.robot)
        p = geo.geometry_query('fixed', points=[[50,50]])['points'][0]
        self.assertEqual(p['status'], 'mixed_depth')
        self.assertGreater(p['quality']['depth_p10_p90_m'][1]-p['quality']['depth_p10_p90_m'][0], .2)

    def test_no_new_cameras_paths_transforms_or_scene_fields(self):
        broker = Broker(self.store, self.audit, self.robot)
        for args in ({'camera':'side','points':[[50,50]]},
                     {'camera':'fixed','points':[[50,50]],'extrinsic':np.eye(4).tolist()},
                     {'camera':'fixed','points':[[50,50]],'prim_path':'/World/Vial'},
                     {'camera':'fixed','points':[[50,50]],'depth_path':'/tmp/a.npy'}):
            with self.assertRaises((TypeError, ValueError)):
                broker.call('geometry_query', args)
        with self.assertRaises(ValueError):
            broker.call('calibration_set', {'T': np.eye(4).tolist()})

    def test_input_limits_depth_switch_and_unknown_observation(self):
        for kwargs in ({'points':[]}, {'points':[[100,50]]}, {'points':[[float('nan'),0]]},
                       {'points':[[2,2]],'window_px':True}, {'region':[0,0,101,10]},
                       {'points':[[2,2]],'region':[0,0,10,10]},
                       {'points':[[2,2]],'observation_id':'old-not-seen'}):
            with self.assertRaises(ValueError): self.geo.geometry_query('fixed', **kwargs)
        self.geo.geometry_query('fixed', points=[[50,50]])
        self.store.switches['fixed']['depth'] = False
        with self.assertRaises(ValueError):
            self.geo.geometry_query('fixed', points=[[50,50]], observation_id='obs1')

    def test_regions_return_visible_surface_and_plane(self):
        out = self.geo.geometry_query('fixed', region=[[10,10],[90,10],[90,90],[10,90]])
        plane = out['region_result']['plane_camera']
        np.testing.assert_allclose(plane['normal'], [0,0,-1], atol=1e-10)
        self.assertAlmostEqual(plane['offset_m'], .5)
        self.assertGreater(plane['inlier_fraction'], .99)
        self.assertIsNone(out['region_result']['surface_centroid_base_m'])
        json.dumps(out, allow_nan=False)

    def test_plane_degenerate_points_do_not_become_support(self):
        line = np.column_stack([np.linspace(0,1,50), np.zeros(50), np.ones(50)])
        self.assertIsNone(fit_plane(line))

    def test_placement_empty_occupied_invalid_and_too_small(self):
        args = dict(camera='fixed', support_region=[2,2,30,30],
                    candidate_regions=[[35,35,85,85]], footprint_radius_m=.02)
        free = self.geo.placement_query(**args)
        self.assertEqual(free['candidates'][0]['status'], 'observed_clear')
        self.assertIsNone(free['candidates'][0]['base_xyz_m'])
        for depth, status in ((.4,'occupied_or_nonplanar'),(np.nan,'unknown_depth')):
            d = np.full((100,100), .5, np.float32); d[55:65,55:65] = depth
            np.save(self.root/'fixed.npy', d)
            geo = GeometryService(SensorStore(self.root,self.audit), self.robot)
            self.assertEqual(geo.placement_query(**args)['candidates'][0]['status'], status)
        np.save(self.root/'fixed.npy', np.full((100,100), .5, np.float32))
        geo = GeometryService(SensorStore(self.root,self.audit), self.robot)
        args['candidate_regions'] = [[0,0,8,8], [48,48,52,52]]
        out = geo.placement_query(**args)
        self.assertTrue(all(x['status']=='insufficient_clearance' for x in out['candidates']))

    def test_support_missing_or_nonplanar_is_uncertain(self):
        np.save(self.root/'fixed.npy', np.full((100,100), np.nan, np.float32))
        out = self.geo.placement_query('fixed',[2,2,30,30],[[35,35,85,85]],.02)
        self.assertEqual(out['status'], 'support_uncertain')
        self.assertEqual(out['candidates'], [])

    def test_mark_point_snapshot_and_audit_before_history_exposure(self):
        broker = Broker(self.store, self.audit, self.robot)
        result = broker.call('mark_point', {'camera':'fixed','point':[50,50],'name':'target_A'})
        self.assertEqual(result['name'], 'target_A')
        self.assertIn('snapshot_only', result['tracking'])
        self.assertEqual(self.audit.events[-1][0], 'tool_response')
        self.assertEqual(broker.geometry.summary()['recent_measurements'][0], result)
        class FailingResponse(MemoryAudit):
            def record(self, kind, payload, context):
                if kind == 'tool_response': raise OSError('disk full')
                super().record(kind,payload,context)
        failed = Broker(self.store, FailingResponse(), self.robot)
        with self.assertRaises(OSError):
            failed.call('geometry_query', {'camera':'fixed','points':[[50,50]]})
        self.assertEqual(failed.geometry.recent, [])
        self.assertTrue(failed.revoked)

    def test_calibration_rejects_unapproved_source_and_bad_numerics(self):
        mutations = [lambda d: d.update(source='from_usd'), lambda d: d.update(object_pose=[1,2,3]),
                     lambda d: d.update(robot_model_sha256='0'*64),
                     lambda d: d['cameras']['fixed']['T_parent_camera'][0].__setitem__(0,-1),
                     lambda d: d['cameras']['fixed']['validation'].update(holdout_count=0),
                     lambda d: d['cameras']['fixed']['validation'].update(max_error_m=.02),
                     lambda d: d['cameras']['fixed'].update(parent_frame='world')]
        for mutate in mutations:
            doc = self.calibration(); mutate(doc)
            with self.assertRaises(ValueError): Calibration(doc, self.robot)

    def test_robot_forward_kinematics_uses_urdf_order_and_axis(self):
        robot = {'joint_order':['j'], 'joints':[
            {'name':'tip','type':'fixed','parent':'arm','child':'gripper_end','origin':{'xyz':[1,0,0],'rpy':[0,0,0]}},
            {'name':'j','type':'revolute','parent':'base_link','child':'arm','origin':{'xyz':[.1,.2,.3],'rpy':[0,0,0]},'axis':[0,0,1]}]}
        t = robot_pose(robot,[np.pi/2])
        np.testing.assert_allclose(t[:3,3],[.1,1.2,.3],atol=1e-10)
        np.testing.assert_allclose(t[:3,:3],[[0,-1,0],[1,0,0],[0,0,1]],atol=1e-10)


if __name__ == '__main__': unittest.main()
