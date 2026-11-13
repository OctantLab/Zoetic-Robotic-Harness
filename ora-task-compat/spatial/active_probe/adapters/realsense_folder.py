"""Real-robot side: read a recording folder made with RealSense-class RGB-D cameras (with or without IMU).

NOT TESTED ON A REAL DEVICE.  Only a write -> read round trip with synthetic data has been run (tests/test_core.py).
What is unverified is listed in UNVERIFIED below.

Folder layout ("active-probe recording v1"):
  manifest.json
      {"format": "active-probe-recording-v1", "clock": "device_hw_ms" | "global_ms",
       "cameras": {"<name>": {"K": [[fx,0,cx],[0,fy,cy],[0,0,1]], "depth_scale_m": 0.001, "has_imu": true,
                              "T_cam_imu": 4x4 (IMU frame -> camera optical frame),
                              "mount": "fixed" | "wrist:<arm>" | "moving",
                              "T_world_cam": 4x4 (fixed cameras, from eye-to-hand calibration),
                              "T_link_cam": 4x4 (wrist cameras, from eye-in-hand calibration)}}}
  frames/<frame_id>/<camera>/depth.png     16-bit, value x depth_scale_m = metres along the optical axis, 0 = invalid
                                 color.png | color.jpg   aligned to depth (same size and intrinsics)
                                 meta.json  {"timestamp_ms": ..., "T_world_cam": 4x4 or null, "pose_source": "..."}
  imu/<camera>_gyro.csv,  imu/<camera>_accel.csv    header: timestamp_ms,x,y,z
  robot/joints.csv        optional; header: timestamp_ms,q1..qn,tau1..taun

Conventions taken from librealsense (read 2026-11-13; URLs in the analysis note):
  - motion streams RS2_STREAM_GYRO / RS2_STREAM_ACCEL, format MOTION_XYZ32F: three floats, gyro rad/s, accel m/s^2;
  - frame timestamps in milliseconds; IMU samples are stamped on the depth sensor's hardware clock;
  - IMU axes on D435i / D455: +x right, +y down, +z forward, shared with the depth sensor (an upright camera at rest
    reads about -9.8 m/s^2 on y), so T_cam_imu is close to identity with a small factory translation;
  - accel and gyro arrive at different rates (BMI055: 62.5 / 250 Hz and 200 / 400 Hz; BMI085: 100 / 200 Hz and 200 / 400 Hz);
  - `rs-convert -v` writes one CSV with header
    "Stream Type,F#,HW Timestamp (ms),Backend Timestamp(ms),Host Timestamp(ms),3DOF_x,3DOF_y,3DOF_z"; use import_rs_convert_csv().
"""
import csv, json
from pathlib import Path
import numpy as np
from frames import CameraFrame, ImuSeries

UNVERIFIED = [
    'reading frames and IMU from a physical camera (only synthetic round trip was run)',
    'that color is aligned to depth and both share the intrinsics in the manifest',
    'time offset between image timestamps and IMU timestamps on a real device (assumed zero: same hardware clock)',
    'the factory IMU-to-depth extrinsic and the accelerometer / gyroscope intrinsic calibration of the unit in use',
    'rolling-shutter and exposure-time effects while the camera moves (the method assumes shots are taken at rest)',
    'real depth noise, holes and edge artefacts (tests used a range-dependent Gaussian model only)',
    'hand-eye calibration error of wrist cameras and mounting pose error of fixed cameras',
    'RealProbeExecutor: no real robot back-end exists yet in this harness',
]


def _read_png16(path):
    from PIL import Image
    with Image.open(path) as im: return np.asarray(im).astype(np.uint16)


def _read_color(d):
    from PIL import Image
    for name in ('color.png', 'color.jpg'):
        if (d / name).is_file():
            with Image.open(d / name) as im: return np.asarray(im.convert('RGB'))
    return None


class RealSenseFolder:
    """FrameSource over a recording folder."""

    def __init__(self, root):
        self.root = Path(root); self.manifest = json.loads((self.root / 'manifest.json').read_text())
        if self.manifest.get('format') != 'active-probe-recording-v1': raise ValueError('unknown recording format')
        self.cams = self.manifest['cameras']

    def frame_ids(self):
        def stamp(d):
            metas = sorted(d.glob('*/meta.json'))
            return json.loads(metas[0].read_text())['timestamp_ms'] if metas else 0
        return [d.name for d in sorted((x for x in (self.root / 'frames').iterdir() if x.is_dir()), key=stamp)]

    def frames(self, frame_id, cameras=None):
        out = {}
        for name, cam in self.cams.items():
            if cameras and name not in cameras: continue
            d = self.root / 'frames' / frame_id / name
            if not (d / 'depth.png').is_file(): continue
            meta = json.loads((d / 'meta.json').read_text())
            raw = _read_png16(d / 'depth.png'); depth = raw.astype(np.float32) * float(cam['depth_scale_m']); depth[raw == 0] = np.nan
            T = meta.get('T_world_cam') or (cam.get('T_world_cam') if cam.get('mount') == 'fixed' else None)
            out[name] = CameraFrame(camera=name, depth=depth, K=np.asarray(cam['K'], float), rgb=_read_color(d),
                                    T_world_cam=np.asarray(T, float) if T is not None else None,
                                    pose_source=meta.get('pose_source') or ('fixed_mount_calibration' if T is not None else 'unknown'),
                                    t=float(meta['timestamp_ms']) / 1000., clock=self.manifest.get('clock', 'unknown'), frame_id=frame_id)
        return out

    def imu(self, camera):
        cam = self.cams[camera]
        if not cam.get('has_imu'): return None
        def load(kind):
            a = np.loadtxt(self.root / 'imu' / f'{camera}_{kind}.csv', delimiter=',', skiprows=1, ndmin=2)
            return a[:, 0] / 1000., a[:, 1:4]
        tg, g = load('gyro'); ta, a = load('accel')
        return ImuSeries(tg, g, ta, a, np.asarray(cam.get('T_cam_imu', np.eye(4)), float), source='device', clock=self.manifest.get('clock', 'unknown'))

    def robot_state(self, frame_id=None):
        p = self.root / 'robot' / 'joints.csv'
        if not p.is_file(): return {}
        with p.open() as f: rows = list(csv.reader(f))
        head = rows[0]; data = np.array(rows[1:], float)
        nq = sum(h.startswith('q') for h in head)
        return {'t': data[:, 0] / 1000., 'q': data[:, 1:1 + nq], 'tau': data[:, 1 + nq:] if data.shape[1] > 1 + nq else None}


def import_rs_convert_csv(csv_path, out_dir, camera):
    """Split an `rs-convert -v` IMU CSV into <camera>_gyro.csv / <camera>_accel.csv (hardware timestamps)."""
    rows = {'Gyro': [], 'Accel': []}
    with open(csv_path) as f:
        r = csv.reader(f); head = next(r)
        ti = head.index('HW Timestamp (ms)'); xi = head.index('3DOF_x')
        for row in r:
            if row and row[0] in rows: rows[row[0]].append((float(row[ti]), float(row[xi]), float(row[xi + 1]), float(row[xi + 2])))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for kind, name in (('Gyro', 'gyro'), ('Accel', 'accel')):
        np.savetxt(out / f'{camera}_{name}.csv', np.array(rows[kind]).reshape(-1, 4), delimiter=',', header='timestamp_ms,x,y,z', comments='', fmt='%.9g')
    return {k: len(v) for k, v in rows.items()}


def write_recording(root, cameras, shots, imu=None, clock='device_hw_ms'):
    """Write a recording (used by tests, and usable by a capture script). shots: {frame_id: {camera: CameraFrame}}."""
    from PIL import Image
    root = Path(root); (root / 'frames').mkdir(parents=True, exist_ok=True)
    (root / 'manifest.json').write_text(json.dumps({'format': 'active-probe-recording-v1', 'clock': clock, 'cameras': cameras}, indent=1))
    for fid, cams in shots.items():
        for name, f in cams.items():
            d = root / 'frames' / fid / name; d.mkdir(parents=True, exist_ok=True)
            scale = float(cameras[name]['depth_scale_m'])
            raw = np.where(np.isfinite(f.depth) & (f.depth > 0), np.rint(f.depth / scale), 0).clip(0, 65535).astype(np.uint16)
            Image.fromarray(raw).save(d / 'depth.png')
            if f.rgb is not None: Image.fromarray(f.rgb).save(d / 'color.png')
            (d / 'meta.json').write_text(json.dumps({'timestamp_ms': f.t * 1000., 'T_world_cam': f.T_world_cam.tolist() if f.T_world_cam is not None and cameras[name].get('mount') != 'moving' else None,
                                                     'pose_source': f.pose_source}))
    for name, s in (imu or {}).items():
        (root / 'imu').mkdir(exist_ok=True)
        np.savetxt(root / 'imu' / f'{name}_gyro.csv', np.c_[s.t_gyro * 1000., s.gyro], delimiter=',', header='timestamp_ms,x,y,z', comments='', fmt='%.9g')
        np.savetxt(root / 'imu' / f'{name}_accel.csv', np.c_[s.t_accel * 1000., s.accel], delimiter=',', header='timestamp_ms,x,y,z', comments='', fmt='%.9g')


class RealProbeExecutor:
    """Placeholder for the real-robot ProbeExecutor. Needs, at minimum: a joint-stream driver with emergency stop,
    watchdog and force / workspace limits; an operator confirmation before every probe; speed and effort limits
    enforced in the driver (the plan's max_speed_m_s and stop_effort_fraction); and a measured table plane."""

    def __init__(self, *a, **k): raise NotImplementedError('no real-robot back-end exists yet; see UNVERIFIED')
