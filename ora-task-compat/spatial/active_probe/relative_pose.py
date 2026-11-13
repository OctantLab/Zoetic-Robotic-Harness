"""Relative camera pose between two RGB-D shots, optionally aided by IMU (NumPy only).

T_ab maps points in camera-b coordinates to camera-a coordinates (the pose of camera b seen from camera a).
Strategy: IMU -> rotation prior + gravity direction;  depth -> table plane (height, tilt), bird's-eye
correlation (horizontal shift, yaw), then point-to-plane ICP with the IMU rotation as a soft prior.
"""
import numpy as np
from se3 import exp_so3, make_T, inv_T, rot_angle, pose_diff, yaw_about
import registration as reg
import imu as imu_mod


def _gray(frame, px):
    if frame.rgb is None: return None
    c = frame.rgb[px[:, 0], px[:, 1]].astype(float)
    return (0.299 * c[:, 0] + 0.587 * c[:, 1] + 0.114 * c[:, 2]) / 255.


def _level(frame, rng, up_hint, ref, step=4):
    """Fit the supporting plane and express the view's points in its level frame."""
    P, px = frame.points_cam(step)
    fit = reg.fit_plane_ransac(P, rng, up_hint=up_hint)
    if fit is None: return None
    n, d, inl, rms = fit
    B = reg.level_basis(n, ref)
    PL = (P + d * n) @ B                       # origin = foot of the camera on the plane (-d n)
    T_cam_level = make_T(B, -d * n)
    return {'n': n, 'd': d, 'rms': rms, 'inlier_fraction': float(inl.mean()), 'PL': PL, 'px': px, 'T_cam_level': T_cam_level, 'basis': B}


def estimate_relative_pose(fa, fb, imu=None, t_a=None, t_b=None, noise=None, reference_T_ab=None, rng=None,
                           use_bev=True, yaw_search_deg=None, max_shift_m=None, icp_max_dist=0.03):
    """Estimate T_ab. Returns a dict; never raises on weak data, instead reports status and what limited it.

    imu / t_a / t_b / noise: IMU samples covering [t_a - 0.4 s, t_b + 0.4 s] with the camera at rest at both ends.
    reference_T_ab: an independent value to compare with (forward kinematics x hand-eye for a wrist camera).
    """
    rng = rng or np.random.default_rng(0)
    out = {'status': 'ok', 'steps': [], 'convention': 'T_ab maps camera-b points into camera-a coordinates'}
    # measured depth noise decides how far out the depth is worth using and how strict the checks are
    import copy
    noise_c = max(reg.depth_noise_coeff(fa), reg.depth_noise_coeff(fb))
    out['depth_noise'] = {'sigma_at_0p3m_mm': noise_c * 0.09 * 1e3, 'sigma_at_1m_mm': noise_c * 1e3}
    if noise_c > 1e-5:
        fa = copy.copy(fa); fb = copy.copy(fb)
        fa.max_range_m = fb.max_range_m = float(np.sqrt(0.006 / noise_c))          # keep depth with sigma <= 6 mm
        out['depth_noise']['used_range_m'] = fa.max_range_m
    prior = None
    if imu is not None and noise is not None and t_a is not None and t_b is not None:
        prior = imu_mod.rotation_prior(imu, t_a, t_b, noise)
        if prior is None: out['steps'].append('imu: not enough samples around the two shots; ignored')
        else:
            out['imu'] = {'rotation_deg': float(np.degrees(rot_angle(prior['R_ab']))), 'sigma_deg': np.degrees(prior['sigma_rad']).tolist(),
                          'sigma_gyro_only_deg': float(np.degrees(prior['sigma_gyro_only_rad'])), 'sigma_tilt_deg': float(np.degrees(prior['sigma_tilt_rad'])),
                          'tilt_correction_deg': prior['tilt_correction_deg'], 'static_at_both_shots': prior['static_ok'], 'interval_s': prior['interval_s']}
            if not prior['static_ok']: out['steps'].append('imu: camera not at rest at one of the shots; gravity and bias estimates are unreliable')
            dr = imu_mod.dead_reckon(imu, t_a, t_b)
            if dr is not None:
                Rci = imu.T_cam_imu[:3, :3]
                out['imu']['dead_reckoning_translation_cam_a'] = (Rci @ dr['displacement_imu_a']).tolist()
                out['imu']['dead_reckoning_zupt_translation_cam_a'] = (Rci @ dr['displacement_zupt_imu_a']).tolist()
    R0 = prior['R_ab'] if prior is not None else np.eye(3)
    rot_prior = (prior['R_ab'], np.linalg.inv(prior['cov_rad2'])) if prior is not None else None
    candidates = [('identity_translation', make_T(R0, np.zeros(3)))]

    # ---- bird's-eye initialisation over the supporting plane
    if use_bev:
        la = _level(fa, rng, prior['up_a'] if prior is not None else None, np.array([0., 0., 1.]))
        ref_b = (R0.T @ la['basis'][:, 0]) if la is not None else np.array([0., 0., 1.])
        lb = _level(fb, rng, prior['up_b'] if prior is not None else None, ref_b)
        if la is None or lb is None:
            out['steps'].append('plane: no supporting plane found in one of the views; bird\'s-eye initialisation skipped')
        else:
            out['plane'] = {'camera_height_a_m': la['d'], 'camera_height_b_m': lb['d'], 'rms_a_m': la['rms'], 'rms_b_m': lb['rms'],
                            'inlier_fraction_a': la['inlier_fraction'], 'inlier_fraction_b': lb['inlier_fraction']}
            if yaw_search_deg is None:
                yaw_search_deg = (max(1.5, 3 * float(np.degrees(prior['sigma_rad'].max()))), 0.5) if prior is not None else (180., 3.)
            span, stepd = yaw_search_deg
            yaws = np.radians(np.arange(-span, span - 1e-9 if span >= 180 else span + 1e-9, stepd))
            ga, gb = _gray(fa, la['px']), _gray(fb, lb['px'])
            bev = reg.bev_align(la['PL'], lb['PL'], ga, gb, yaws=yaws, max_shift=max_shift_m)
            if stepd > 0.75:                    # refine the yaw around the coarse winner
                fine = bev['yaw'] + np.radians(np.arange(-stepd, stepd + 1e-9, 0.5))
                bev = reg.bev_align(la['PL'], lb['PL'], ga, gb, yaws=fine, max_shift=max_shift_m)
            Tz = make_T(exp_so3([0, 0, bev['yaw']]), [bev['shift'][0], bev['shift'][1], 0.])
            T_bev = la['T_cam_level'] @ Tz @ inv_T(lb['T_cam_level'])
            out['bev'] = {'yaw_deg': float(np.degrees(bev['yaw'])), 'shift_m': bev['shift'].tolist(), 'score': bev['score'], 'runner_up': bev['runner_up'],
                          'yaw_search_deg': [float(span), float(stepd)]}
            if bev['score'] > 0.15: candidates.append(('bev', T_bev))
            else: out['steps'].append('bev: correlation peak too weak (little structure on the table in the shared area)')

    # ---- ICP from every candidate; keep the best explained one
    best = None
    for name, T0 in candidates:
        r = reg.icp_point_to_plane(fa, fb, T0, max_dist=icp_max_dist, rot_prior=rot_prior, noise_c=noise_c)
        r['init'] = name
        if r.get('converged'):
            c1 = reg.consistency(fa, fb, r['T'], noise_c=noise_c); c2 = reg.consistency(fb, fa, inv_T(r['T']), noise_c=noise_c)
            r['consistency'] = {k: 0.5 * (c1[k] + c2[k]) for k in c1}
            key = r['consistency']['agree_fraction'] - 2 * r['consistency']['contradict_fraction']
            if best is None or key > best[0]: best = (key, r)
        out['steps'].append(f"icp from {name}: converged={r.get('converged')} pairs={r['pairs']} overlap={r['overlap']:.2f} rms_mm={r['rms'] * 1e3:.2f}"
                            + (f" agree={r['consistency']['agree_fraction']:.3f} contradict={r['consistency']['contradict_fraction']:.3f}" if r.get('converged') else ''))
    if best is None:
        out['status'] = 'failed'
        out['reason'] = 'depth registration found too few matching points from every starting guess'
        out['T_ab'] = candidates[-1][1]; out['T_ab_source'] = candidates[-1][0] + ' (unrefined)'
    else:
        r = best[1]
        out['T_ab'] = r['T']; out['T_ab_source'] = 'icp from ' + r['init']
        info = reg.information_summary(r['H'], r['sigma2'], rot_prior)
        out['icp'] = {'rms_m': r['rms'], 'pairs': r['pairs'], 'overlap': r['overlap'], **r['consistency']}
        if r['consistency']['contradict_fraction'] > 0.03: out['status'] = 'inconsistent'
        out['uncertainty'] = {'rotation_sigma_deg': np.degrees(info['rot_sigma_rad']).tolist(), 'translation_sigma_m': info['trans_sigma_m'].tolist(),
                              'weak_translation_directions': info['weak_translation_directions'], 'well_conditioned': info['well_conditioned'],
                              'note': 'formal covariance from the fit; assumes independent pixel errors, so it is optimistic. Weak directions are not determined by depth.'}
        if r['overlap'] < 0.3: out['status'] = 'low_overlap'
        if not info['well_conditioned']: out['status'] = 'degenerate' if out['status'] == 'ok' else out['status']
    T = out['T_ab']
    out['rotation_deg'] = float(np.degrees(rot_angle(T[:3, :3]))); out['translation_m'] = T[:3, 3].tolist()
    if reference_T_ab is not None:
        out['vs_reference'] = pose_diff(T, reference_T_ab)
        if prior is not None:
            out['vs_reference']['imu_only_rotation_deg'] = float(np.degrees(rot_angle(reference_T_ab[:3, :3].T @ prior['R_ab'])))
            out['vs_reference']['gyro_only_rotation_deg'] = float(np.degrees(rot_angle(reference_T_ab[:3, :3].T @ prior['R_ab_gyro_only'])))
            if 'dead_reckoning_translation_cam_a' in out.get('imu', {}):
                out['vs_reference']['imu_dead_reckoning_translation_m'] = float(np.linalg.norm(np.array(out['imu']['dead_reckoning_translation_cam_a']) - reference_T_ab[:3, 3]))
                out['vs_reference']['imu_dead_reckoning_zupt_translation_m'] = float(np.linalg.norm(np.array(out['imu']['dead_reckoning_zupt_translation_cam_a']) - reference_T_ab[:3, 3]))
    return out
