"""Public controller description agrees with actual strict runtime constants."""
import unittest
from tracked_control import ControlMixin,POSITION_TOL,ROTATION_TOL,JOINT_TOL


class Base:
    def public_feedback_contract(self):
        return {'position_tolerance_m':.01,'orientation_tolerance_rad':.1,
                'stall_rule':{'old':True},'arm_motion_window':{'native_tick_range':[20,75]},
                'gravity_enabled':True,'arm_effort_limits_Nm':{'joint1':36.}}


class Subject(ControlMixin,Base):pass


class ControllerMetadata(unittest.TestCase):
    def test_inherited_contract_is_unambiguous(self):
        value=Subject().public_feedback_contract()
        self.assertEqual(value['position_tolerance_m'],POSITION_TOL)
        self.assertEqual(value['orientation_tolerance_rad'],ROTATION_TOL)
        self.assertEqual(value['arrival']['position_m'],POSITION_TOL)
        self.assertEqual(value['arrival']['joint_rad'],JOINT_TOL)
        self.assertNotIn('stall_rule',value)
        self.assertEqual(value['arm_motion_window']['native_tick_range'],[30,500])
        self.assertEqual(value['maximum_segment_seconds'],20.)
        self.assertTrue(value['gravity_enabled'])
        self.assertEqual(value['arm_effort_limits_Nm'],{'joint1':36.})


if __name__=='__main__':unittest.main(verbosity=2)
