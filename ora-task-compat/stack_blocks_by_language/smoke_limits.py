"""Limits for an explicitly authorized CLI interface smoke, not task policy."""
import numpy as np
from scipy.spatial.transform import Rotation


class SmokeLimit:
    """At most one single-arm pose command within 5 mm of initial and current TCP."""
    def __init__(self,session):
        self.session=session;self.initial=session._proprioception()['end_effectors'];self.accepted=None

    def validate(self,action):
        if action.get('action')!='move_pose':raise ValueError('smoke permits only an empty-arm pose command')
        targets=action.get('arguments',{}).get('targets',{})
        if len(targets)!=1:raise ValueError('smoke permits only one arm')
        if self.accepted is not None and self.accepted!=action['action_id']:raise ValueError('smoke motion count exhausted')
        arm,target=next(iter(targets.items()))
        if arm not in self.initial:raise ValueError('unknown smoke arm')
        point=np.asarray(target['position_m'],float);quat=np.asarray(target['orientation_xyzw'],float)
        if point.shape!=(3,) or quat.shape!=(4,) or not np.isfinite(np.r_[point,quat]).all():raise ValueError('invalid smoke pose')
        if not .99<np.linalg.norm(quat)<1.01:raise ValueError('invalid smoke quaternion')
        current=self.session._proprioception()['end_effectors'][arm]
        for state in (self.initial[arm],current):
            pose=state['pose_xyz_xyzw']
            distance=float(np.linalg.norm(point-pose[:3]))
            angle=float((Rotation.from_quat(quat).inv()*Rotation.from_quat(pose[3:])).magnitude())
            if distance>.0050001 or angle>.005:raise ValueError('smoke displacement or rotation exceeds bound')
        self.accepted=action['action_id']


def bind(channel,session):
    limit=SmokeLimit(session);original=channel.execute
    def limited(action):
        # The original channel still validates replay identity and observation
        # binding. A repeat of the same ID never re-executes motion.
        limit.validate(action);return original(action)
    channel.execute=limited
    return limit
