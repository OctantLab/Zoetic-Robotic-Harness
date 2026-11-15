"""Declared hand-over between the tools and the executor (T2 step 9). Pure Python.

Until v0.4.27 composite tools told the line executor "go slower", "go to these stored joints" and "this is the table
height" by setting loose attributes on the session (line_speed_scale, line_goal_joints, line_table_z, table_plane). The
same three things now live in one object owned by the backend (``session.backend.motion``), with the same rules:

* ``table_plane``: resolved once when the line executor is installed (workstation.py); a depth estimate may replace it.
* ``speed_scale``: 1.0 unless a tool is inside ``slowed(...)``; restored to 1.0 when that block ends, as before.
* goal joints: one stored joint state per arm, consumed by the next single-arm move of that arm.
"""
from contextlib import contextmanager


class MotionOptions:
    def __init__(self):
        self.table_plane = None; self.speed_scale = 1.; self._goal_joints = {}

    @property
    def installed(self):
        """True once the line executor resolved its table plane (what ``hasattr(session, 'line_table_z')`` meant)."""
        return self.table_plane is not None

    @property
    def table_top_z_m(self):
        return None if self.table_plane is None else self.table_plane['table_top_z_m']

    def set_table_plane(self, plane):
        self.table_plane = plane

    @contextmanager
    def slowed(self, scale):
        self.speed_scale = scale
        try: yield self
        finally: self.speed_scale = 1.

    def set_goal_joints(self, arm, joints):
        self._goal_joints[arm] = joints

    def take_goal_joints(self, arm):
        return self._goal_joints.pop(arm, None)

    def clear_goal_joints(self, arm):
        self._goal_joints.pop(arm, None)

    def as_dict(self):
        return {'table_plane': self.table_plane, 'speed_scale': self.speed_scale, 'goal_joints_pending': sorted(self._goal_joints)}
