import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from robot_queue import RobotCommandQueue,NAMES,write
from queue_client import QueueActuator
from control_protocol import validate_result

class Transactions(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.q=np.array([0.,-1.,-1.,0.,0.,0.,.0175,.0175]);self.force=np.zeros(8)
        self.applied=[];self.limits=[]
        ctl=SimpleNamespace(set_max_efforts=lambda values,**kw:self.limits.append(values.tolist()))
        robot=SimpleNamespace(dof_names=NAMES,dof_properties={'lower':[-3.]*6+[0.,0.],'upper':[3.]*6+[.05,.05]},
            get_joint_positions=lambda:self.q.copy(),get_joint_velocities=lambda:np.zeros(8),
            get_measured_joint_efforts=lambda:self.force.copy(),get_articulation_controller=lambda:ctl)
        self.queue=RobotCommandQueue(robot,self.root)
        def apply(q):self.applied.append(q.copy());self.queue.last_target=q.copy()
        self.queue._apply=apply
        self.client=QueueActuator(self.root);self.lease=self.client.begin(30)

    def steps(self,n=30):
        for _ in range(n):self.queue.tick(.1)

    def test_contact_is_candidate_and_not_grasp_or_arm_failure(self):
        self.force[-2:]=-3
        r=self.client.command('gripper',{'opening_m':0.,'duration_s':2.,'mode':'close','effort_limit_n':5.},self.lease,wait=False)
        self.steps()
        s=validate_result(self.client.status(r['request_id']))
        self.assertEqual(s['status'],'completed');self.assertEqual(s['gripper_status'],'contact_suspected')
        self.assertEqual(s['arm_status'],'not_requested');self.assertTrue(self.queue.holding)
        self.assertEqual(self.limits,[[5.,5.]])
        self.assertNotIn('grasp_success',s)

    def test_six_axis_motion_does_not_fail_for_blocked_fingers(self):
        self.queue.holding=True;self.queue.grip_target[:]=.009
        r=self.client.command('move_joints',{'positions':self.q[:6].tolist(),'duration_s':.5},self.lease,wait=False)
        self.steps()
        s=self.client.status(r['request_id']);self.assertEqual(s['status'],'completed')
        self.assertGreater(abs(s['joint_error'][-1]),.002)

    def test_explicit_eight_axis_command_reports_blocked_fingers_separately(self):
        target=self.q.copy();target[-2:]=0.
        r=self.client.command('move_joints',{'positions':target.tolist(),'duration_s':1.},self.lease,wait=False)
        self.steps()
        s=validate_result(self.client.status(r['request_id']))
        self.assertEqual(s['status'],'partial');self.assertEqual(s['arm_status'],'reached')
        self.assertEqual(s['error'],'tracking_failed');self.assertEqual(s['gripper_status'],'target_unreached')

    def test_partial_finger_command_does_not_ratchet_arm_hold_target(self):
        target=self.queue.arm_hold_target.copy();self.q[1]+=.006
        r=self.client.command('gripper',{'opening_m':0.,'duration_s':1.,'mode':'close'},self.lease,wait=False)
        self.steps()
        self.assertEqual(self.client.status(r['request_id'])['status'],'partial')
        np.testing.assert_allclose(self.queue.arm_hold_target,target)

    def test_end_correction_is_bounded_when_small_tracking_error_persists(self):
        target=self.q[:6].copy();target[0]+=.006
        r=self.client.command('move_joints',{'positions':target.tolist(),'duration_s':.5},self.lease,wait=False)
        self.steps()
        self.assertEqual(self.client.status(r['request_id'])['status'],'partial')
        self.assertLessEqual(max(q[0] for q in self.applied),target[0]+.012+1e-9)

    def test_failed_arm_preserves_bounded_grip_target(self):
        self.queue.holding=True;self.queue.grip_target[:]=.009
        target=self.q[:6].copy();target[0]+=.05
        r=self.client.command('move_joints',{'positions':target.tolist(),'duration_s':.5},self.lease,wait=False)
        self.steps();s=self.client.status(r['request_id'])
        self.assertEqual(s['error'],'arm_tracking_failed');self.assertTrue(s['executed'])
        np.testing.assert_allclose(self.applied[-1][-2:],[.009,.009])

    def test_command_identity_idempotence_and_conflict(self):
        args={'positions':self.q[:6].tolist(),'duration_s':.5}
        a=self.client.command('move_joints',args,self.lease,wait=False,request_id='same')
        self.steps();before=len(self.applied)
        b=self.client.command('move_joints',args,self.lease,wait=False,request_id='same')
        self.steps();self.assertEqual(len(self.applied),before);self.assertTrue(b['terminal'])
        with self.assertRaises(ValueError):self.client.command('move_joints',{**args,'duration_s':1.},self.lease,wait=False,request_id='same')

    def test_cancel_has_terminal_ack_and_survives_next_lease(self):
        r=self.client.command('move_joints',{'positions':self.q[:6].tolist(),'duration_s':2.},self.lease,wait=False)
        self.steps(2);self.client.cancel(r['request_id']);self.steps(2)
        self.assertEqual(self.client.status(r['request_id'])['status'],'cancelled')
        self.client.begin(20)
        self.assertTrue(self.client.status(r['request_id'])['terminal'])

    def test_no_second_motion_before_terminal_ack(self):
        args={'positions':self.q[:6].tolist(),'duration_s':1.}
        self.client.command('move_joints',args,self.lease,wait=False)
        with self.assertRaises(ValueError):self.client.command('move_joints',args,self.lease,wait=False)

    def test_capture_can_complete_after_60_seconds_within_program_budget(self):
        clock=[0.]
        def advance(seconds):
            clock[0]+=seconds
            if clock[0]>=70:write(self.root/'capture_completed.json',{'timestamp_ns':int(clock[0]*1e9)})
        with patch('queue_client.time.monotonic',side_effect=lambda:clock[0]),patch('queue_client.time.monotonic_ns',side_effect=lambda:int(clock[0]*1e9)),patch('queue_client.time.sleep',side_effect=advance):
            self.client.request_capture()
        self.assertGreaterEqual(clock[0],70)

    def test_private_fields_fail_schema(self):
        r=self.client.command('move_joints',{'positions':self.q[:6].tolist(),'duration_s':1.},self.lease,wait=False)
        with self.assertRaises(ValueError):validate_result({**r,'object_pose':[1,2,3]})

    def test_gripper_force_bound_checked_in_simulator(self):
        r=self.client.command('gripper',{'opening_m':0.,'duration_s':2.,'mode':'close','effort_limit_n':100.},self.lease,wait=False)
        self.steps(1);self.assertEqual(self.client.status(r['request_id'])['status'],'failed')
        self.assertEqual(self.limits,[])

    def test_maintain_does_not_require_empty_gripper_position(self):
        self.queue.holding=True;self.queue.grip_target[:]=.009
        r=self.client.command('gripper',{'opening_m':0.,'duration_s':.1,'mode':'maintain','effort_limit_n':5.},self.lease,wait=False)
        self.steps();s=self.client.status(r['request_id'])
        self.assertEqual(s['status'],'completed');self.assertEqual(s['gripper_status'],'holding_estimated')
        self.assertTrue(self.queue.holding)
        np.testing.assert_allclose(self.applied[-1][-2:],[.009,.009])

    def test_invalid_opening_never_changes_drive_or_holding_state(self):
        self.queue.holding=True
        r=self.client.command('gripper',{'opening_m':.3,'duration_s':2.,'mode':'open','effort_limit_n':5.},self.lease,wait=False)
        self.steps(1)
        self.assertEqual(self.client.status(r['request_id'])['status'],'failed')
        self.assertEqual(self.limits,[]);self.assertTrue(self.queue.holding)

    def test_one_sided_effort_does_not_assert_bilateral_contact(self):
        self.force[-1]=-3
        r=self.client.command('gripper',{'opening_m':0.,'duration_s':2.,'mode':'close','effort_limit_n':5.},self.lease,wait=False)
        self.steps(40)
        self.assertEqual(self.client.status(r['request_id'])['gripper_status'],'target_unreached')
        self.assertFalse(self.queue.holding)

    def test_partial_close_then_six_axis_retains_measured_fingers(self):
        self.q[-2:]=[.025,.025];self.queue.grip_target[:]=.025
        r=self.client.command('gripper',{'opening_m':0.,'duration_s':2.,'mode':'close','effort_limit_n':8.},self.lease,wait=False)
        self.steps(1);self.q[-2:]=[.00038,.03634];self.force[-1]=3
        self.steps(35)
        self.assertEqual(self.client.status(r['request_id'])['status'],'partial')
        self.assertFalse(self.queue.holding)
        self.client.command('move_joints',{'positions':self.q[:6].tolist(),'duration_s':.5},self.lease,wait=False)
        self.steps(2)
        np.testing.assert_allclose(self.applied[-1][-2:],self.q[-2:])

    def test_cancelled_close_then_six_axis_does_not_restore_open_target(self):
        self.queue.grip_target[:]=.04
        r=self.client.command('gripper',{'opening_m':0.,'duration_s':2.,'mode':'close'},self.lease,wait=False)
        self.steps(2);self.q[-2:]=[.012,.018]
        self.client.cancel(r['request_id']);self.steps(1)
        self.assertEqual(self.client.status(r['request_id'])['status'],'cancelled')
        self.client.command('move_joints',{'positions':self.q[:6].tolist(),'duration_s':.5},self.lease,wait=False)
        self.steps(2)
        np.testing.assert_allclose(self.applied[-1][-2:],[.012,.018])


class ObserverRegression(unittest.TestCase):
    def test_program_completion_exposes_partial_action_in_structured_feedback(self):
        from test_runner import RunnerTests
        from executor import ExecutionResult
        f=RunnerTests();f.setUp()
        try:
            e=f.episode
            action={'request_id':'partial-test','status':'partial','error':'arm_tracking_failed','executed':True,'terminal':True}
            def execute(code,handler,**kwargs):
                handler('move_joints',{'positions':[0]*6})
                return ExecutionResult('completed',0,'hidden log','',[],.1)
            with patch.object(e.executor,'run',side_effect=execute),patch.object(e.broker,'call',return_value=action):
                feedback=e.decide({'kind':'program','phase':'approach','code':'pass'}, {})
            self.assertEqual(feedback['status'],'completed')
            self.assertEqual(feedback['action_results'][0]['status'],'partial')
            summary={k:v for k,v in feedback.items() if k not in ('stdout','stderr')}
            self.assertIn('action_results',summary)
            self.assertTrue(summary['action_results'][0]['executed'])
        finally:f.doCleanups()

    def test_async_completion_uses_original_phase_and_only_registers_once(self):
        from test_runner import RunnerTests
        f=RunnerTests();f.setUp()
        try:
            e=f.episode;e.phase='probe_lift'
            with patch.object(e.broker,'call',return_value={'request_id':'async','status':'accepted'}):
                e.handle('move_joints',{})
            e.phase='observe'
            with patch.object(e.broker,'call',return_value={'request_id':'async','status':'completed'}),patch.object(e.tracker,'mark_action') as mark:
                e.handle('command_status',{'request_id':'async'});e.handle('command_status',{'request_id':'async'})
            self.assertEqual(mark.call_count,1);self.assertEqual(mark.call_args.args,('async','probe_lift'))
        finally:f.doCleanups()

    def test_every_recent_input_published_and_top_observe_uses_broker(self):
        from test_runner import RunnerTests
        from runner import Episode
        f=RunnerTests();f.setUp()
        try:
            e=f.episode
            value=e.sensors.read();self.assertNotIn('frame1',e.tracker.observations)
            e.broker.publish_observation(value)
            self.assertIn('frame1',e.tracker.observations)
            with patch.object(e,'handle',return_value={'packet':{'observation_id':'fresh'}}) as handle:
                r=e.decide({'kind':'observe'},{})
            handle.assert_called_once_with('observe',{})
            self.assertEqual(r['observation_id'],'fresh')
        finally:f.doCleanups()
