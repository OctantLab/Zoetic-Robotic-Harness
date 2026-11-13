"""IMU handling (NumPy only): noise model, synthesis from a pose trajectory, gyro integration,
gravity direction, rotation prior with uncertainty, and accelerometer dead reckoning (to show its drift).

Conventions: gyro rad/s and accel m/s^2 in the IMU frame; accel is specific force (a resting sensor reads
+9.81 along "up").  R_ab maps frame-b vectors into frame a.
"""
from dataclasses import dataclass, field
import numpy as np
from se3 import exp_so3, log_so3, skew

G = 9.80665


@dataclass
class ImuNoise:
    """Continuous-time noise parameters. Every number carries its origin in `sources`; see imu_models.py."""
    name: str
    gyro_noise_density: float        # rad/s/sqrt(Hz)
    gyro_bias_walk: float            # rad/s^2/sqrt(Hz)
    gyro_turn_on_bias: float         # rad/s, 1 sigma, constant per power-up
    accel_noise_density: float       # m/s^2/sqrt(Hz)
    accel_bias_walk: float           # m/s^3/sqrt(Hz)
    accel_turn_on_bias: float        # m/s^2, 1 sigma, constant per power-up (after whatever calibration is assumed)
    gyro_rate_hz: float = 200.
    accel_rate_hz: float = 100.
    sources: dict = field(default_factory=dict)


# ---------------------------------------------------------------- trajectory -> clean IMU

def _clamped_spline(t, Y):
    """Cubic spline through (t, Y) with zero end slopes. Returns M (second derivatives at knots)."""
    t = np.asarray(t, float); Y = np.asarray(Y, float); n = len(t); h = np.diff(t)
    a = np.zeros(n); b = np.zeros(n); c = np.zeros(n); rhs = np.zeros((n, Y.shape[1]))
    b[0] = 2 * h[0]; c[0] = h[0]; rhs[0] = 6 * ((Y[1] - Y[0]) / h[0])
    a[-1] = h[-1]; b[-1] = 2 * h[-1]; rhs[-1] = 6 * (-(Y[-1] - Y[-2]) / h[-1])
    for i in range(1, n - 1):
        a[i] = h[i - 1]; b[i] = 2 * (h[i - 1] + h[i]); c[i] = h[i]
        rhs[i] = 6 * ((Y[i + 1] - Y[i]) / h[i] - (Y[i] - Y[i - 1]) / h[i - 1])
    for i in range(1, n):                       # Thomas algorithm
        w = a[i] / b[i - 1]; b[i] -= w * c[i - 1]; rhs[i] -= w * rhs[i - 1]
    M = np.zeros_like(rhs); M[-1] = rhs[-1] / b[-1]
    for i in range(n - 2, -1, -1): M[i] = (rhs[i] - c[i] * M[i + 1]) / b[i]
    return M


def _spline_eval(t, Y, M, tq):
    t = np.asarray(t, float); tq = np.asarray(tq, float)
    i = np.clip(np.searchsorted(t, tq) - 1, 0, len(t) - 2); h = (t[i + 1] - t[i])[:, None]
    A = ((t[i + 1] - tq)[:, None]) / h; B = 1 - A
    val = A * Y[i] + B * Y[i + 1] + ((A ** 3 - A) * M[i] + (B ** 3 - B) * M[i + 1]) * h * h / 6
    acc = A * M[i] + B * M[i + 1]
    return val, acc


def trajectory_to_imu(t, T_world_cam, T_cam_imu=None, rate_hz=400., static_pad_s=0.6, gravity=G):
    """Noise-free IMU readings of a sensor rigidly attached to a camera following the sampled trajectory.

    t (N,), T_world_cam (N,4,4): camera poses, world z up. The camera is assumed at rest before t[0] and after
    t[-1]; `static_pad_s` of rest is added at both ends (the "stop, shoot, move, stop, shoot" pattern).
    Returns dict(t, gyro, accel, R_world_imu, p_world_imu) on a uniform grid at rate_hz.
    """
    t = np.asarray(t, float); T = np.asarray(T_world_cam, float)
    X = np.eye(4) if T_cam_imu is None else np.asarray(T_cam_imu, float)
    Twi = T @ X
    P = Twi[:, :3, 3]
    R0 = Twi[0, :3, :3]
    W = np.array([log_so3(R0.T @ Twi[k, :3, :3]) for k in range(len(t))])
    for k in range(1, len(W)):                  # keep the rotation-vector path continuous
        th = np.linalg.norm(W[k])
        if th > 1e-9:
            ax = W[k] / th
            best = min((th + 2 * np.pi * j for j in (-1, 0, 1)), key=lambda a: np.linalg.norm(ax * a - W[k - 1]))
            W[k] = ax * best
    dt = 1. / rate_hz
    n_pad = int(round(static_pad_s * rate_hz))
    tm = t[0] + np.arange(0, int(np.floor((t[-1] - t[0]) * rate_hz)) + 1) * dt       # moving part
    Mp = _clamped_spline(t, P); Mw = _clamped_spline(t, W)
    pos, acc_w = _spline_eval(t, P, Mp, tm)
    rv, _ = _spline_eval(t, W, Mw, tm)
    # exact rest before the first and after the last sample
    tq = np.r_[tm[0] - dt * np.arange(n_pad, 0, -1), tm, tm[-1] + dt * np.arange(1, n_pad + 1)]
    pos = np.r_[np.repeat(P[:1], n_pad, 0), pos, np.repeat(P[-1:], n_pad, 0)]
    acc_w = np.r_[np.zeros((n_pad, 3)), acc_w, np.zeros((n_pad, 3))]
    rv = np.r_[np.repeat(W[:1], n_pad, 0), rv, np.repeat(W[-1:], n_pad, 0)]
    R = np.array([R0 @ exp_so3(w) for w in rv])
    mid = np.array([log_so3(R[i].T @ R[i + 1]) / dt for i in range(len(tq) - 1)])    # body rate at interval midpoints
    gyro = np.zeros((len(tq), 3)); gyro[1:-1] = 0.5 * (mid[:-1] + mid[1:])
    f_w = acc_w - np.array([0., 0., -gravity])
    accel = np.einsum('nji,nj->ni', R, f_w)
    return {'t': tq, 'gyro': gyro, 'accel': accel, 'R_world_imu': R, 'p_world_imu': pos}


def add_noise(clean, noise, rng, T_cam_imu=None, label=None):
    """Sample accel / gyro at the device rates and add white noise, turn-on bias and bias random walk."""
    from frames import ImuSeries
    out = {}
    for key, rate, nd, walk, b0 in (('gyro', noise.gyro_rate_hz, noise.gyro_noise_density, noise.gyro_bias_walk, noise.gyro_turn_on_bias),
                                    ('accel', noise.accel_rate_hz, noise.accel_noise_density, noise.accel_bias_walk, noise.accel_turn_on_bias)):
        tq = np.arange(clean['t'][0], clean['t'][-1], 1. / rate)
        y = np.stack([np.interp(tq, clean['t'], clean[key][:, k]) for k in range(3)], 1)
        dt = 1. / rate
        bias = rng.normal(0, b0, 3) + np.cumsum(rng.normal(0, walk * np.sqrt(dt), (len(tq), 3)), 0)
        out[key] = (tq, y + bias + rng.normal(0, nd * np.sqrt(rate), (len(tq), 3)))
    return ImuSeries(out['gyro'][0], out['gyro'][1], out['accel'][0], out['accel'][1],
                     np.eye(4) if T_cam_imu is None else np.asarray(T_cam_imu, float),
                     source=f'synthetic({label or noise.name})', clock='trajectory')


# ---------------------------------------------------------------- estimation

def static_window(imu, t0, t1):
    """Mean gyro (bias estimate) and mean accel (gravity, 'up' direction) while the sensor is at rest."""
    w = imu.window(t0, t1)
    if len(w.gyro) < 3 or len(w.accel) < 3: return None
    a = w.accel.mean(0)
    return {'gyro_bias': w.gyro.mean(0), 'gyro_std': w.gyro.std(0), 'accel_mean': a, 'accel_std': w.accel.std(0),
            'up_imu': a / np.linalg.norm(a), 'accel_norm': float(np.linalg.norm(a)), 'n_gyro': len(w.gyro), 'n_accel': len(w.accel),
            'is_static': bool(np.linalg.norm(w.gyro.std(0)) < 0.05 and np.linalg.norm(w.accel.std(0)) < 0.5)}


def integrate_gyro(imu, t0, t1, bias=None):
    """R_{imu(t0)}_{imu(t1)}: orientation of the IMU at t1 expressed in its frame at t0."""
    m = (imu.t_gyro >= t0) & (imu.t_gyro <= t1); tg = imu.t_gyro[m]; g = imu.gyro[m] - (0 if bias is None else bias)
    R = np.eye(3)
    if len(tg) < 2: return R
    for i in range(len(tg) - 1):
        R = R @ exp_so3(0.5 * (g[i] + g[i + 1]) * (tg[i + 1] - tg[i]))
    # edges: hold the first / last sample
    R = exp_so3(g[0] * (tg[0] - t0)) @ R @ exp_so3(g[-1] * (t1 - tg[-1]))
    return R


def rotation_prior(imu, t_a, t_b, noise, static_s=0.4, guard_s=0.05):
    """Relative rotation of the camera between two shots from IMU alone, with a 1-sigma estimate.

    Assumes the camera rests for `static_s` before t_a and after t_b (both shots taken standing still).
    Gyro integration gives all three axes; the two gravity readings then correct tilt (not yaw).
    Returns R_ab in the CAMERA frame, sigma (rad, 3 principal values), up vectors in each camera frame.
    """
    sa = static_window(imu, t_a - static_s - guard_s, t_a - guard_s); sb = static_window(imu, t_b + guard_s, t_b + guard_s + static_s)
    if sa is None or sb is None: return None
    Rci = imu.T_cam_imu[:3, :3]
    bias = 0.5 * (sa['gyro_bias'] + sb['gyro_bias'])
    Rg_imu = integrate_gyro(imu, t_a - guard_s, t_b + guard_s, bias)
    Rg = Rci @ Rg_imu @ Rci.T
    T = max(t_b - t_a, 1e-6)
    # gyro-only uncertainty: white noise random walk + residual bias (static-window estimate error, plus walk in between)
    sig_bias = np.hypot(noise.gyro_noise_density / np.sqrt(static_s) / np.sqrt(2), noise.gyro_bias_walk * np.sqrt(T / 3))
    sig_g = float(np.hypot(noise.gyro_noise_density * np.sqrt(T), sig_bias * T))
    up_a = Rci @ sa['up_imu']; up_b = Rci @ sb['up_imu']
    # tilt uncertainty of each gravity reading is dominated by accelerometer bias, not by white noise
    sig_tilt = float(np.hypot(noise.accel_turn_on_bias / G, noise.accel_noise_density / np.sqrt(static_s) / G))
    sig_u = np.sqrt(2) * sig_tilt
    # MAP: R = exp(delta) Rg, delta ~ N(0, sig_g^2 I); measurement up_a = exp(delta) Rg up_b
    r = Rg @ up_b; H = -skew(r)
    A = np.eye(3) / sig_g ** 2 + H.T @ H / sig_u ** 2
    delta = np.linalg.solve(A, H.T @ (up_a - r) / sig_u ** 2)
    R = exp_so3(delta) @ Rg
    cov = np.linalg.inv(A)
    return {'R_ab': R, 'R_ab_gyro_only': Rg, 'cov_rad2': cov, 'sigma_rad': np.sqrt(np.linalg.eigvalsh(cov)),
            'sigma_gyro_only_rad': sig_g, 'sigma_tilt_rad': sig_tilt, 'up_a': up_a, 'up_b': up_b,
            'gyro_bias_estimate': bias, 'static_ok': bool(sa['is_static'] and sb['is_static']),
            'tilt_correction_deg': float(np.degrees(np.linalg.norm(delta))), 'interval_s': float(T)}


def dead_reckon(imu, t_a, t_b, static_s=0.4, zupt=True, gravity=G, guard_s=0.05):
    """Displacement of the IMU between two shots from accelerometer double integration (IMU-only).

    Start orientation from gravity (yaw arbitrary), gyro propagates it, velocity starts at zero.  With zupt=True
    the known zero velocity at the end removes a linear velocity error.  Returned in the IMU frame at t_a.
    This is here to MEASURE how fast IMU-only translation drifts, not as a recommended estimator.
    """
    sa = static_window(imu, t_a - static_s - guard_s, t_a - guard_s); sb = static_window(imu, t_b + guard_s, t_b + guard_s + static_s)
    if sa is None or sb is None: return None
    t_a, t_b = t_a - guard_s, t_b + guard_s
    bias_g = 0.5 * (sa['gyro_bias'] + sb['gyro_bias'])
    g_meas = sa['accel_mean']                      # specific force at rest, IMU frame at t_a (includes accel bias)
    m = (imu.t_accel >= t_a) & (imu.t_accel <= t_b); ta = imu.t_accel[m]; acc = imu.accel[m]
    if len(ta) < 3: return None
    v = np.zeros(3); p = np.zeros(3); R = np.eye(3); tg_prev = t_a
    gi = np.searchsorted(imu.t_gyro, ta)
    a_prev = acc[0] - g_meas
    for i in range(1, len(ta)):
        for j in range(gi[i - 1], gi[i]):
            dtg = imu.t_gyro[j] - tg_prev
            if dtg > 0: R = R @ exp_so3((imu.gyro[j] - bias_g) * dtg); tg_prev = imu.t_gyro[j]
        dt = ta[i] - ta[i - 1]
        a0 = R @ acc[i] - g_meas                  # linear acceleration in the start frame
        p = p + v * dt + (2 * a_prev + a0) * dt * dt / 6; v = v + 0.5 * (a_prev + a0) * dt; a_prev = a0
    out = {'displacement_imu_a': p.copy(), 'end_velocity': v.copy(), 'interval_s': float(ta[-1] - ta[0])}
    if zupt:
        # velocity error assumed to grow linearly -> position correction = v_end * T / 2
        out['displacement_zupt_imu_a'] = p - v * (ta[-1] - ta[0]) / 2
    return out
