"""Strict sensor boundary. No USD/Isaac imports or scene/query API exists here."""
from __future__ import annotations
import base64
import io
import json
import math
from pathlib import Path
import re
import time
import hashlib
import numpy as np
from PIL import Image
from audit import canonical
from depth_codec import decode_depth


def exact_keys(obj, keys):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError('Unapproved fields in sensor packet')


def finite_vector(value, length):
    if not isinstance(value, list) or len(value) != length or any(
            type(x) not in (float, int) or not math.isfinite(x) for x in value):
        raise ValueError('Invalid sensor vector')
    return value


class SensorStore:
    def __init__(self, directory, audit, *, switches=None, max_skew_ns=50_000_000):
        self.root = Path(directory).resolve()
        self.audit = audit
        self.switches = switches or {c: {'rgb': True, 'depth': True} for c in ('fixed', 'wrist')}
        self.max_skew_ns = max_skew_ns
        self.cache = {}
        self.seen = {}
        self.latest_timestamp = -1

    def _read(self, name, limit=32*1024*1024):
        if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Sensor file must remain inside the packet directory')
        path = (self.root/name).resolve()
        if not path.is_relative_to(self.root) or path.stat().st_size > limit:
            raise ValueError('Invalid sensor file')
        return path.read_bytes()

    def read(self, *, packet_file='latest.json'):
        # packet_file is an offline replay/calibration entry, never a broker RPC
        # argument. The same field/path/asset validation applies to both paths.
        packet = json.loads(self._read(packet_file, 65536))
        exact_keys(packet, ['observation_id', 'timestamp_ns', 'cameras', 'robot', 'calibration'])
        oid = packet['observation_id']
        if not isinstance(oid, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', oid):
            raise ValueError('Invalid observation identifier')
        if type(packet['timestamp_ns']) is not int or packet['timestamp_ns'] < 0:
            raise ValueError('Invalid timestamp')
        exact_keys(packet['cameras'], ['fixed', 'wrist'])
        exact_keys(packet['calibration'], ['status'])
        # Real independent calibration is a separate, operator-approved input.
        if packet['calibration']['status'] != 'unavailable':
            raise ValueError('Scene-derived camera extrinsics are not calibration')
        robot = packet['robot']
        exact_keys(robot, ['joint_positions', 'joint_velocities', 'measured_efforts',
                          'effort_units', 'gripper_opening_m', 'timestamp_ns'])
        for key in ('joint_positions', 'joint_velocities'):
            finite_vector(robot[key], 8)
        if robot['measured_efforts'] is not None:
            finite_vector(robot['measured_efforts'], 8)
        if robot['effort_units'] != ['Nm']*6+['N']*2:
            raise ValueError('Joint effort units must distinguish torque from finger force')
        finite_vector([robot['gripper_opening_m']], 1)
        stamps = [packet['timestamp_ns'], robot['timestamp_ns']]
        files, arrays, cameras = {}, {}, {}
        for name, camera in packet['cameras'].items():
            exact_keys(camera, ['rgb', 'depth', 'intrinsics', 'depth_unit', 'timestamp_ns'])
            exact_keys(camera['intrinsics'], ['fx', 'fy', 'cx', 'cy', 'width', 'height'])
            k = camera['intrinsics']; w, h = k['width'], k['height']
            if type(w) is not int or type(h) is not int or min(w,h)<1 or not 1 <= w*h <= 3840*2160:
                raise ValueError('Invalid image dimensions')
            finite_vector([k[x] for x in ('fx','fy','cx','cy')],4)
            if k['fx'] <= 0 or k['fy'] <= 0 or camera['depth_unit'] != 'm':
                raise ValueError('Invalid intrinsic/depth units')
            stamps.append(camera['timestamp_ns'])
            view = {'intrinsics': k, 'depth_unit': 'm', 'timestamp_ns': camera['timestamp_ns'],
                    'rgb': None, 'depth': None}
            arrays[name] = {}
            if self.switches[name]['rgb']:
                data = self._read(camera['rgb'])
                with Image.open(io.BytesIO(data)) as im:
                    if im.size != (w,h) or im.mode != 'RGB' or im.format not in ('PNG','JPEG'):
                        raise ValueError('Expected RGB PNG/JPEG camera image')
                    suffix = 'jpg' if im.format=='JPEG' else 'png'
                    arrays[name]['rgb'] = np.array(im)
                fname = f'observations/{oid}/{name}.{suffix}'
                files[fname] = data; view['rgb'] = fname
            if self.switches[name]['depth']:
                data = self._read(camera['depth'])
                depth = decode_depth(data,shape=(h,w))
                if depth.shape != (h,w) or depth.dtype.kind != 'f':
                    raise ValueError('Expected floating-point HxW depth')
                arrays[name]['depth'] = depth
                suffix='npz' if data.startswith(b'PK') else 'npy'
                fname = f'observations/{oid}/{name}.{suffix}'
                files[fname] = data; view['depth'] = fname
            cameras[name] = view
        if any(type(t) is not int or t < 0 for t in stamps) or max(stamps)-min(stamps)>self.max_skew_ns:
            raise ValueError('Unsynchronized camera/robot packet')
        public = dict(packet, cameras=cameras)
        fingerprint = canonical(public)
        digest=hashlib.sha256(fingerprint+b''.join(hashlib.sha256(v).digest() for v in files.values())).hexdigest()
        if oid in self.seen and self.seen[oid]!=digest:
            raise ValueError('Observation ID reused for changed sensor data')
        if oid in self.cache:
            old = self.cache[oid]
            if old['signature'] != fingerprint or old['files'] != files:
                raise ValueError('Observation ID reused for changed sensor data')
            return old
        if oid in self.seen or packet['timestamp_ns']<=self.latest_timestamp:
            raise ValueError('Replayed or nonmonotonic observation')
        # Durable exact RGB/depth evidence precedes exposure to programs or LLMs.
        for name, data in files.items():
            self.audit.record('sensor_asset', data, {'observation_id':oid, 'name':name})
        self.audit.record('sensor_packet', fingerprint, {'observation_id':oid})
        value = {'packet': public, 'arrays': arrays, 'files': files, 'signature':fingerprint,
                 'received_monotonic_ns':time.monotonic_ns()}
        self.cache[oid] = value
        self.seen[oid]=digest
        self.latest_timestamp=packet['timestamp_ns']
        # Disk audit retains history. Memory is bounded to recent frames.
        while len(self.cache)>16:
            self.cache.pop(next(iter(self.cache)))
        return value

    def rpc_observation(self):
        value = self.read()
        return {'packet': value['packet'], 'files': {
            k:base64.b64encode(v).decode('ascii') for k,v in value['files'].items()},
            'encoding':'base64 original JPEG/PNG / lossless NumPy NPZ (key depth), legacy NPY supported; nonfinite depth means unknown'}

    def depth_roi(self, camera, bbox, observation_id=None):
        value = self.read() if observation_id is None else self.cache[observation_id]
        if camera not in ('fixed','wrist') or not self.switches[camera]['depth'] or 'depth' not in value['arrays'][camera]:
            raise ValueError('Depth not enabled')
        d = value['arrays'][camera]['depth']
        if not isinstance(bbox,list) or len(bbox)!=4 or any(type(v) is not int for v in bbox):
            raise ValueError('bbox must contain integer x0,y0,x1,y1')
        x0,y0,x1,y1=bbox
        if not 0<=x0<x1<=d.shape[1] or not 0<=y0<y1<=d.shape[0]:
            raise ValueError('bbox outside depth image')
        crop=d[y0:y1,x0:x1]; good=crop[np.isfinite(crop)&(crop>0)]
        return {'observation_id':value['packet']['observation_id'], 'camera':camera,
                'bbox':bbox,'unit':'m','valid_fraction':float(good.size/crop.size),
                'median':float(np.median(good)) if good.size else None,
                'minimum':float(np.min(good)) if good.size else None,
                'maximum':float(np.max(good)) if good.size else None,
                'source':'camera_depth_pixels'}


def model_views(observation):
    """Two RGBs and depth previews + coarse grids; raw depth remains SDK-accessible."""
    from providers import ImageInput
    images=[]; grids={}
    for name, camera in observation['packet']['cameras'].items():
        if camera['rgb']:
            role = 'TOP GLOBAL 顶部全局' if name == 'fixed' else 'WRIST 腕部'
            images.append(ImageInput('image/jpeg' if camera['rgb'].endswith('.jpg') else 'image/png',observation['files'][camera['rgb']],f"{observation['packet']['observation_id']} / {name} ({role}): RGB"))
        if camera['depth']:
            d=observation['arrays'][name]['depth']; mask=np.isfinite(d)&(d>0)
            vals=d[mask]; lo,hi=(float(np.min(vals)),float(np.max(vals))) if vals.size else (0.,1.)
            gray=np.zeros(d.shape,dtype=np.uint8)
            gray[mask]=(1+254*np.clip((d[mask]-lo)/max(hi-lo,1e-9),0,1)).astype(np.uint8)
            out=io.BytesIO();Image.fromarray(gray).convert('RGB').save(out,format='PNG')
            role = 'TOP GLOBAL 顶部全局' if name == 'fixed' else 'WRIST 腕部'
            images.append(ImageInput('image/png',out.getvalue(),f"{observation['packet']['observation_id']} / {name} ({role}): depth preview; black=invalid, 1..255={lo}..{hi} m"))
            ys=np.linspace(0,d.shape[0]-1,min(24,d.shape[0])).astype(int)
            xs=np.linspace(0,d.shape[1]-1,min(32,d.shape[1])).astype(int)
            grids[name]={'source':'subsampled_camera_depth','x_pixels':xs.tolist(),'y_pixels':ys.tolist(),
                         'meters':[[float(d[y,x]) if np.isfinite(d[y,x]) and d[y,x]>0 else None for x in xs] for y in ys]}
    return images, grids
