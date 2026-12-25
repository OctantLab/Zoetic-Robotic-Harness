"""Robot-only kinematics and collision queries of the Isaac Sim / RoboDojo backend (T2 step 10).

A thin handle: every method is the call the harness made at its call site until v0.4.27 (ORA's ``ik`` module, the cuRobo
solver instance of the arm, ``reachability.fk_link6``), with the session and the solver filled in here. Nothing is
re-implemented and no rule changes. The executor, the tools and the composites use ``session.backend.kinematics()`` and
no longer import the simulator backend's modules themselves. No scene objects are known here (KNOWN_LIMITATIONS).
T3 replaces the inside of this handle with a service that does not go through the simulator.
"""
import numpy as np


class IsaacKinematics:
    def __init__(self, session):
        self._session = session

    # --- the arm ---------------------------------------------------------------------------------------------------------
    def _solver(self, arm):
        session = self._session; robot = session.robots[arm]
        return session.environment.robot_manager.ik_solver[robot.robot_name], robot

    def joint_names(self, arm):
        return list(self._session.robots[arm].arm_joints_name)

    def other_arm(self, arm):
        """The other arm when this robot has one, else None."""
        from ora.environment.backends.robodojo import ik
        other = ik.OTHER_ARM.get(arm)
        return other if other in self._session.robots else None

    def measured_joints(self, arm):
        from ora.environment.backends.robodojo.ik import measured_arm_joints
        return measured_arm_joints(self._session, arm)

    def limits(self, arm):
        from ora.environment.backends.robodojo.ik import articulation_limits
        return articulation_limits(self._session, arm)

    def local_jump_limit(self):
        return getattr(self._session, 'local_joint_jump_limit_rad', None)

    def global_jump_limit(self):
        return self._session.global_joint_jump_limit_rad

    def base_origin(self, arm):
        """The arm's IK solver origin in the episode frame, from the robot's own mount pose (None when it cannot be read)."""
        try:
            import transforms3d as t3d
            planner, robot = self._solver(arm)
            base = np.asarray(robot.entity_origin_pose, dtype=float)
            origin = base[:3] - t3d.quaternions.quat2mat(base[3:]) @ np.asarray(planner.frame_bias, dtype=float)
            return origin.tolist() if np.isfinite(origin).all() else None
        except Exception:
            return None

    # --- forward and inverse kinematics --------------------------------------------------------------------------------
    def fk(self, arm, joints):
        from ora.environment.backends.robodojo.reachability import fk_link6
        return fk_link6(self._session, arm, joints)

    def ik_candidates(self, arm, current, pose):
        from ora.environment.backends.robodojo import ik
        planner, robot = self._solver(arm)
        return ik.sdk_candidates(planner, current, pose, robot.entity_origin_pose)

    def select(self, arm, **request):
        """ORA's bounded candidate selection, with this arm's forward kinematics filled in."""
        from ora.environment.backends.robodojo import ik
        return ik.select_candidate_set(fk=lambda q: self.fk(arm, q), **request)

    def solve(self, arm, pose, **options):
        from ora.environment.backends.robodojo.ik import solve_ik
        return solve_ik(self._session, arm, pose, **options)

    # --- robot-only screens ----------------------------------------------------------------------------------------------
    def path_screen(self, arm, **options):
        """(screen(q0, q1) -> evidence, other arm or None), as ORA's ik.path_screen returns it."""
        from ora.environment.backends.robodojo import ik
        return ik.path_screen(self._session, arm, **options)

    def self_model(self, arm):
        from ora.environment.backends.robodojo import ik
        return ik.self_collision_model(self._session, arm, self._solver(arm)[0])

    def inter_arm_screen(self):
        from ora.environment.backends.robodojo import ik
        return ik.inter_arm_screen(self._session)

    # --- pose arithmetic the executor shares with the stock executor ---------------------------------------------------
    def pose_error(self, a, b):
        from ora.environment.backends.robodojo.common import pose_error
        return pose_error(a, b)

    def pose_arrival(self, pose):
        from ora.environment.backends.robodojo import motion_stall
        return motion_stall.pose_arrival(pose)

    def workspace_violation(self, pose, bounds):
        from ora.environment.backends.robodojo.common import workspace_violation
        return workspace_violation(pose, bounds)
