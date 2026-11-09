"""Independent calibration recovered from synthetic observations, including holdout failures."""
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from calibrate_rgbd import fit_calibration, rigid_fit
from geometry import Calibration, robot_pose, transform_points


class CalibrationTests(unittest.TestCase):
    def samples(self, camera):
        robot = {'joint_order':['j0','j1','j2','unused3','unused4','unused5','left','right'], 'joints':[]}
        for i, (parent, child) in enumerate(zip(['base_link','a','b'], ['a','b','gripper_end'])):
            robot['joints'].append({'name':'j'+str(i),'parent':parent,'child':child,'type':'prismatic',
                                   'origin':{'xyz':[0,0,0],'rpy':[0,0,0]},'axis':np.eye(3)[i].tolist()})
        angle = .25
        t = np.array([[np.cos(angle),-np.sin(angle),0,.02],[np.sin(angle),np.cos(angle),0,-.01],
                      [0,0,1,-1. if camera=='fixed' else .03],[0,0,0,1.]])
        reference = [0.,0.,0.] if camera=='fixed' else [.05,.05,1.2]
        spec = {'camera':camera,'version':'test-only','reference':{
            'frame':'gripper_end' if camera=='fixed' else 'base_link','point_m':reference,
            'provenance':'independent_measurement','reference_id':'synthetic-marker'},
            'measurement_uncertainty_m':.001,'samples':[]}
        k = dict(fx=120.,fy=120.,cx=100.,cy=100.,width=200,height=200)
        observations = {}
        rng = np.random.default_rng(42)
        for i, position in enumerate(rng.uniform(-.15,.15,(12,3))):
            q = position.tolist()+[0.]*5
            pose = robot_pose(robot,q)
            point_parent = transform_points(pose if camera=='fixed' else np.linalg.inv(pose),reference)
            point_cam = transform_points(np.linalg.inv(t),point_parent)
            pixel = [k['fx']*point_cam[0]/point_cam[2]+k['cx'], k['fy']*point_cam[1]/point_cam[2]+k['cy']]
            depth = np.full((200,200), point_cam[2],np.float64)
            out = io.BytesIO(); np.save(out,depth)
            oid = 'obs'+str(i)
            packet = {'observation_id':oid,'timestamp_ns':i+1,'robot':{'joint_positions':q},
                      'cameras':{camera:{'intrinsics':k,'depth':'depth.npy','rgb':'rgb.png'}}}
            observations[oid] = {'packet':packet,'arrays':{camera:{'depth':depth}},
                                 'files':{'depth.npy':out.getvalue(),'rgb.png':b'synthetic-test-image'}}
            spec['samples'].append({'observation_id':oid,'pixel_uv':pixel,'split':'fit' if i<8 else 'holdout'})
        return spec,observations,robot,t

    def test_fixed_camera_fit_and_holdout_recover_known_transform(self):
        spec,obs,robot,expected = self.samples('fixed')
        document,evidence = fit_calibration(spec,obs,robot)
        item = document['cameras']['fixed']
        np.testing.assert_allclose(item['T_parent_camera'],expected,atol=1e-10)
        self.assertLess(item['validation']['holdout_rmse_m'],1e-10)
        self.assertEqual(item['validation']['fit_count'],8)
        self.assertEqual(item['validation']['holdout_count'],4)
        self.assertEqual(len(evidence['samples']),12)
        self.assertEqual(item['evidence_sha256'],hashlib.sha256(__import__('audit').canonical(evidence)).hexdigest())

    def test_wrist_fit_recovers_tool_camera_and_resolves_moving_camera(self):
        spec,obs,robot,expected = self.samples('wrist')
        document,_ = fit_calibration(spec,obs,robot)
        np.testing.assert_allclose(document['cameras']['wrist']['T_parent_camera'],expected,atol=1e-10)
        pose,meta = Calibration(document,robot).resolve('wrist',obs['obs0']['packet'])
        np.testing.assert_allclose(pose,robot_pose(robot,obs['obs0']['packet']['robot']['joint_positions'])@expected,atol=1e-10)
        self.assertTrue(meta['base_coordinates_available'])

    def test_holdout_error_prevents_export_even_if_training_is_perfect(self):
        spec,obs,robot,_ = self.samples('fixed')
        # Corrupt only an unseen observation by 50 mm, preserving fit samples.
        obs['obs11']['arrays']['fixed']['depth'] += .05
        with self.assertRaisesRegex(ValueError,'residual'):
            fit_calibration(spec,obs,robot)

    def test_duplicate_and_nonindependent_or_mismatched_calibration_rejected(self):
        spec,obs,robot,_ = self.samples('fixed')
        duplicate = copy.deepcopy(spec); duplicate['samples'][-1]['observation_id']='obs0'
        bad_source = copy.deepcopy(spec); bad_source['reference']['provenance']='from_usd'
        no_holdout = copy.deepcopy(spec)
        for sample in no_holdout['samples']: sample['split']='fit'
        for invalid in (duplicate,bad_source,no_holdout):
            with self.assertRaises(ValueError): fit_calibration(invalid,obs,robot)
        # Camera dictionaries in this fixture share K; replace rather than mutate.
        bad = copy.deepcopy(obs)
        bad['obs2']['packet']['cameras']['fixed']['intrinsics'] = dict(
            bad['obs2']['packet']['cameras']['fixed']['intrinsics'],fx=110.)
        with self.assertRaisesRegex(ValueError,'intrinsics changed'):
            fit_calibration(spec,bad,robot)

    def test_missing_marker_depth_and_degenerate_geometry_rejected(self):
        spec,obs,robot,_ = self.samples('wrist')
        obs['obs0']['arrays']['wrist']['depth'][:] = np.nan
        with self.assertRaisesRegex(ValueError,'depth is missing'): fit_calibration(spec,obs,robot)
        line = np.column_stack([np.linspace(0,1,10),np.zeros(10),np.zeros(10)])
        with self.assertRaisesRegex(ValueError,'coverage'): rigid_fit(line,line+[.1,.2,.3])

    def test_cli_validates_saved_sensor_boundary_and_writes_audited_evidence(self):
        spec,observations,robot,expected = self.samples('fixed')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root/'sensors'; archive.mkdir()
            for oid, obs in observations.items():
                folder = archive/oid; folder.mkdir()
                stamp = obs['packet']['timestamp_ns']
                k = obs['packet']['cameras']['fixed']['intrinsics']
                packet = {'observation_id':oid,'timestamp_ns':stamp,'cameras':{},
                          'robot':{'joint_positions':obs['packet']['robot']['joint_positions'],
                                   'joint_velocities':[0.]*8,'measured_efforts':None,
                                   'effort_units':['Nm']*6+['N']*2,'gripper_opening_m':0.,'timestamp_ns':stamp},
                          'calibration':{'status':'unavailable'}}
                for camera in ('fixed','wrist'):
                    Image.fromarray(np.zeros((200,200,3),np.uint8)).save(folder/(camera+'.png'))
                    np.save(folder/(camera+'.npy'),obs['arrays']['fixed']['depth'])
                    packet['cameras'][camera] = {'rgb':camera+'.png','depth':camera+'.npy',
                                                'intrinsics':k,'depth_unit':'m','timestamp_ns':stamp}
                (folder/'observation.json').write_text(json.dumps(packet))
            (root/'samples.json').write_text(json.dumps(spec))
            (root/'robot.json').write_text(json.dumps(robot))
            command = [sys.executable,str(Path(__file__).resolve().parents[1]/'calibrate_rgbd.py'),
                       '--sensor-dir',str(archive),'--samples',str(root/'samples.json'),
                       '--robot',str(root/'robot.json'),'--output',str(root/'result')]
            result = subprocess.run(command,capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            document = json.loads((root/'result/calibration.json').read_text())
            np.testing.assert_allclose(document['cameras']['fixed']['T_parent_camera'],expected,atol=1e-9)
            evidence = json.loads((root/'result/evidence.json').read_text())
            self.assertEqual(len(evidence['samples']),12)
            events = [json.loads(line)['kind'] for line in (root/'result/audit/events.jsonl').read_text().splitlines()]
            self.assertIn('sensor_packet',events)
            self.assertIn('independent_calibration_evidence',events)


if __name__ == '__main__': unittest.main()
