"""Minimal URDF forward kinematics and Jacobian (NumPy + stdlib XML). Works for any serial chain."""
import xml.etree.ElementTree as ET
import numpy as np
from se3 import exp_so3, make_T


def _rpy(r, p, y):
    return exp_so3([0, 0, y]) @ exp_so3([0, p, 0]) @ exp_so3([r, 0, 0])


class Chain:
    def __init__(self, urdf_path, tip_link, base_link=None):
        root = ET.parse(urdf_path).getroot()
        by_child = {}
        for j in root.findall('joint'):
            o = j.find('origin'); xyz = [float(x) for x in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
            rpy = [float(x) for x in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
            ax = j.find('axis'); axis = np.array([float(x) for x in (ax.get('xyz') if ax is not None else '1 0 0').split()])
            lim = j.find('limit')
            by_child[j.find('child').get('link')] = {'name': j.get('name'), 'type': j.get('type'), 'parent': j.find('parent').get('link'),
                'T': make_T(_rpy(*rpy), xyz), 'axis': axis / max(np.linalg.norm(axis), 1e-12),
                'limits': (float(lim.get('lower', 'nan')), float(lim.get('upper', 'nan'))) if lim is not None else None}
        chain = []; link = tip_link
        while link in by_child and link != base_link:
            chain.append(by_child[link]); link = by_child[link]['parent']
        self.base_link = link; self.joints = chain[::-1]
        self.active = [j for j in self.joints if j['type'] in ('revolute', 'continuous', 'prismatic')]
        self.names = [j['name'] for j in self.active]

    def fk(self, q, joint_names=None):
        """T_base_tip for joint values q (ordered as self.names, or as joint_names)."""
        q = dict(zip(joint_names or self.names, np.asarray(q, float)))
        T = np.eye(4)
        for j in self.joints:
            T = T @ j['T']
            if j['type'] in ('revolute', 'continuous'): T = T @ make_T(exp_so3(j['axis'] * q.get(j['name'], 0.)), np.zeros(3))
            elif j['type'] == 'prismatic': T = T @ make_T(np.eye(3), j['axis'] * q.get(j['name'], 0.))
        return T

    def jacobian(self, q, joint_names=None):
        """6 x n geometric Jacobian in the base frame: rows = [linear velocity of the tip; angular velocity]."""
        names = joint_names or self.names; q = dict(zip(names, np.asarray(q, float)))
        T = np.eye(4); axes = {}
        for j in self.joints:
            T = T @ j['T']
            if j['type'] in ('revolute', 'continuous', 'prismatic'):
                axes[j['name']] = (j['type'], T[:3, :3] @ j['axis'], T[:3, 3].copy())
                if j['type'] == 'prismatic': T = T @ make_T(np.eye(3), j['axis'] * q.get(j['name'], 0.))
                else: T = T @ make_T(exp_so3(j['axis'] * q.get(j['name'], 0.)), np.zeros(3))
        tip = T[:3, 3]; J = np.zeros((6, len(names)))
        for k, nm in enumerate(names):
            if nm not in axes: continue
            kind, a, o = axes[nm]
            if kind == 'prismatic': J[:3, k] = a
            else: J[:3, k] = np.cross(a, tip - o); J[3:, k] = a
        return J


def fit_constant_transforms(T_tip_meas, T_fk):
    """Given measured tip poses and FK poses of the same instants, the base transform B with T_meas ~ B T_fk.

    Returns B (from the first pair, then checked) and the spread over all pairs (rotation deg, translation m)."""
    from se3 import inv_T, pose_diff
    Bs = [m @ inv_T(f) for m, f in zip(T_tip_meas, T_fk)]
    B = Bs[0]
    d = [pose_diff(b, B) for b in Bs]
    return B, {'max_rotation_deg': max(x['rotation_deg'] for x in d), 'max_translation_m': max(x['translation_m'] for x in d)}
