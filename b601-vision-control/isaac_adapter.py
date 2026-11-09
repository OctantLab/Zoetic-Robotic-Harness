"""Privileged Isaac adapter: only sensors and robot commands cross its boundary.

Importing this module does not start Isaac. Scene access is confined to this
process; never mount it, its USD assets, or its private logs into an LLM worker.
The exported packet deliberately has no prim paths, object poses or extrinsics.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np


ROOT = Path('/srv/zrh')
RUNTIME = ROOT / 'ora-runtime/robodojo-runtime'
JOINT_NAMES = [f'joint{i}' for i in range(1, 7)] + ['joint_left', 'joint_right']
ROBOT_PATH = '/World/B601_RS'
WRIST_PATH = (ROBOT_PATH + '/Geometry/base_link/link1/link2/link3/link4/link5/link6/'
              'gripper_end/camera_mount_link/camera_link/camera_color_frame/'
              'camera_color_optical_frame/WristCamera')
FIXED_PATH = '/World/Cameras/Transfer'


def configure_fixed_camera(stage, config):
    """Privileged installation configuration, never exported as calibration."""
    from pxr import Gf, UsdGeom
    center=np.asarray(config['position_m'],dtype=float)
    half=float(config['housing_half_extent_m'])
    lo=np.asarray(config['enclosure_inner_min_m'],dtype=float)
    hi=np.asarray(config['enclosure_inner_max_m'],dtype=float)
    if (center.shape!=(3,) or not np.isfinite(center).all() or half<=0 or
            np.any(center-half<=lo) or np.any(center+half>=hi)):
        raise ValueError('Camera housing must fit strictly inside the enclosure')
    camera=UsdGeom.Camera.Define(stage,FIXED_PATH)
    camera.CreateFocalLengthAttr(config['focal_length_mm'])
    camera.CreateHorizontalApertureAttr(config['horizontal_aperture_mm'])
    camera.CreateVerticalApertureAttr(config['vertical_aperture_mm'])
    camera.CreateClippingRangeAttr(Gf.Vec2f(.005,100))
    UsdGeom.Xformable(camera).ClearXformOpOrder()
    camera.AddTransformOp().Set(Gf.Matrix4d(1).SetLookAt(
        Gf.Vec3d(*center),Gf.Vec3d(*config['look_at_m']),Gf.Vec3d(*config['up'])).GetInverse())
    return {'housing_to_enclosure_clearance_m':np.minimum(center-half-lo,hi-center-half).tolist()}


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, allow_nan=False, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def random_left_layout(seed):
    """Privileged reset data only. Never mounted in controller/LLM processes."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an unsigned 32-bit integer')
    rng = np.random.default_rng(seed)
    positions = []
    for _ in range(1000):
        point = np.array([rng.uniform(-.020, .180), rng.uniform(.260, .540), .068])
        if all(np.linalg.norm(point[:2]-other[:2]) > .10 for other in positions):
            positions.append(point)
        if len(positions) == 2:
            return positions
    raise RuntimeError('Could not create separated initial bottles')


def start_simulation(output: Path, *, headless: bool = True, scene: Path | None = None, seed=None):
    """Load existing cell and initialize only a robot home posture, never a pick."""
    import sys
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / 'ORA'))
    from ora.environment.backends.robodojo.graphics_compat import activate, verify_activation
    binding = activate(RUNTIME)
    privacy = output / 'privacy.toml'
    privacy.write_text('[privacy]\nperformance=false\npersonalization=false\nusage=false\n')
    # Independent writable Kit configuration for simultaneous seeded runs.
    portable_root = output / 'kit-runtime' if seed is not None else RUNTIME / 'kit'
    arguments = ['--portable-root', str(portable_root),
                 '--/log/file=' + str(output / 'kit.log'),
                 '--/app/window/title=Isaac Sim - B601 Vision Sensor Adapter',
                 '--/app/uploadDumpsOnStartup=false', '--/crashreporter/skipOldDumpUpload=true',
                 '--/crashreporter/url=', '--/privacy/usage=false',
                 '--/privacy/performance=false', '--/privacy/personalization=false',
                 '--/structuredLog/privacySettingsFile=' + str(privacy)]
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=headless, hide_ui=headless, active_gpu=0, physics_gpu=0,
                             multi_gpu=False, max_gpu_count=1, width=1280, height=720,
                             fast_shutdown=True, extra_args=arguments))
    try:
        sys.path.insert(0, str(ROOT / 'scripts'))
        from isaac_storage import configure
        configure(output)
        verify_activation(RUNTIME, binding)
        import omni.usd
        from pxr import Gf, UsdGeom, UsdPhysics
        from isaacsim.core.api import World
        from isaacsim.core.api.robots import Robot
        from isaacsim.core.utils.types import ArticulationAction
        data = Path(os.environ['ISAAC_DATA_ROOT'])
        source = scene or data / 'deliverables/b601-acrylic-cell-20261025/scene.usda'
        if not source.is_file():
            raise FileNotFoundError('Configured privileged scene bootstrap is missing')
        if not omni.usd.get_context().open_stage(str(source)):
            raise RuntimeError('Could not open privileged scene bootstrap')
        for _ in range(60):
            app.update()
            if omni.usd.get_context().get_stage_loading_status()[2] == 0:
                break
        stage = omni.usd.get_context().get_stage()
        if seed is not None:
            positions = random_left_layout(seed)
            # Upright top view: screen-left platform is robot-base negative Y.
            for position in positions: position[1] *= -1
            for index, position in enumerate(positions):
                prim = stage.GetPrimAtPath(f'/World/Line/Conveyor/Vials/TableVial_0_{index}')
                if not prim.IsValid():
                    raise RuntimeError('Seeded reset bottle is missing')
                local = Gf.Vec3d(.36-float(position[0]), -float(position[1]), float(position[2])+.82)
                ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
                next(op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate).Set(local)
                body = UsdPhysics.RigidBodyAPI(prim)
                body.CreateVelocityAttr(Gf.Vec3f(0))
                body.CreateAngularVelocityAttr(Gf.Vec3f(0))
            # Outside sensor_packets/controller mounts; only the host evaluator
            # may read this reset record. Nothing is teleported during execution.
            atomic_json(output/'private-reset.json', {'seed':seed,'left_initial_positions_m':[p.tolist() for p in positions]})
        world = World(stage_units_in_meters=1.0, backend='numpy', device='cpu',
                      physics_dt=1 / 120, rendering_dt=1 / 60)
        robot = world.scene.add(Robot(prim_path=ROBOT_PATH, name='b601_sensor_robot'))
        # The fixed camera setup is environment-side only; world transform is
        # never published as calibration. Intrinsics are camera configuration.
        # Inside the acrylic roof: an external camera sees through it in RGB,
        # but its first-hit depth reports the roof instead of the work surface.
        # Wide-angle optics retain both platforms from this lower viewpoint.
        fixed_config=json.loads(Path(__file__).with_name('fixed_camera.json').read_text())
        installation=configure_fixed_camera(stage,fixed_config)
        atomic_json(output/'private-camera-installation.json',dict(fixed_config,**installation))
        wrist_candidates = [str(p.GetPath()) for p in stage.Traverse()
                            if p.GetName() == 'WristCamera' and str(p.GetPath()).startswith(ROBOT_PATH + '/')]
        if len(wrist_candidates) != 1:
            raise RuntimeError('Expected one mounted wrist camera')
        wrist_path = wrist_candidates[0]
        from private_truth import PrivateTruthRecorder
        truth=PrivateTruthRecorder(stage,world,robot,output/"private_truth")
        world._b601_truth=truth
        world.reset()
        truth.attach()
        names = list(robot.dof_names)
        initial = robot.get_joint_positions().copy()
        for name in JOINT_NAMES:
            prim = stage.GetPrimAtPath(ROBOT_PATH + '/Physics/' + name)
            angular = name.startswith('joint') and name[5:].isdigit()
            target = UsdPhysics.DriveAPI(prim, 'angular' if angular else 'linear').GetTargetPositionAttr().Get()
            if target is None:
                raise RuntimeError('Robot home drive target missing')
            initial[names.index(name)] = math.radians(target) if angular else target
        robot.set_joint_positions(initial)
        robot.set_joint_velocities(np.zeros_like(initial))
        robot.set_joints_default_state(positions=initial, velocities=np.zeros_like(initial))
        robot.apply_action(ArticulationAction(joint_positions=initial))
        for _ in range(120):
            world.step(render=True)
        return app, world, robot, stage, {'fixed': FIXED_PATH, 'wrist': wrist_path}
    except BaseException:
        if 'truth' in locals():truth.close()
        app.close()
        raise


class IsaacSensorAdapter:
    """Capture fresh paired RGB-D; expose robot-owned measurements only."""

    def __init__(self, world, robot, stage, camera_paths: dict[str, str],
                 packet_dir: str | Path, resolution=(1280, 960)):
        import omni.replicator.core as rep
        self.rep, self.world, self.robot, self.stage = rep, world, robot, stage
        self.packet_dir = Path(packet_dir)
        self.packet_dir.mkdir(parents=True, exist_ok=True)
        self.width, self.height = map(int, resolution)
        self.camera_paths = dict(camera_paths)
        self.indices = [list(robot.dof_names).index(name) for name in JOINT_NAMES]
        self.cameras = {}
        self.sequence = 0
        self.last_timestamp = 0
        self.project_start_ns=int(os.environ.get("B601_PROJECT_START_NS",time.monotonic_ns()))
        self.effort_error = None
        self.set_channels({name: {'rgb': True, 'depth': True} for name in camera_paths})

    def set_channels(self, modes: dict[str, dict[str, bool]]) -> None:
        """Independent RGB/depth switches; detach products and discard old buffers."""
        if set(modes) - set(self.camera_paths):
            raise ValueError('Unknown camera')
        for name, channels in modes.items():
            if set(channels) != {'rgb', 'depth'} or any(type(value) is not bool for value in channels.values()):
                raise ValueError('Channel selection must contain exactly RGB/depth booleans')
            old = self.cameras.pop(name, None)
            if old:
                for annotator in old['annotators'].values():
                    annotator.detach()
                if old['product'] is not None:
                    old['product'].destroy()
            value = {'channels': dict(channels), 'annotators': {}, 'product': None}
            if any(channels.values()):
                value['product'] = self.rep.create.render_product(
                    self.camera_paths[name], (self.width, self.height), force_new=True,
                    name='SensorBoundary_' + name, render_vars=['LdrColor'])
                for channel, annotator_name in [('rgb', 'rgb'), ('depth', 'distance_to_image_plane')]:
                    if channels[channel]:
                        annotator = self.rep.AnnotatorRegistry.get_annotator(annotator_name, device='cpu')
                        annotator.attach(value['product'])
                        value['annotators'][channel] = annotator
            self.cameras[name] = value

    def _intrinsics(self, name: str) -> dict[str, float | int]:
        from pxr import UsdGeom
        camera = UsdGeom.Camera(self.stage.GetPrimAtPath(self.camera_paths[name]))
        focal = float(camera.GetFocalLengthAttr().Get())
        horizontal = float(camera.GetHorizontalApertureAttr().Get())
        vertical = float(camera.GetVerticalApertureAttr().Get())
        return {'fx': focal / horizontal * self.width, 'fy': focal / vertical * self.height,
                'cx': self.width / 2, 'cy': self.height / 2,
                'width': self.width, 'height': self.height}

    def _robot_feedback(self, timestamp: int) -> dict[str, Any]:
        q = np.asarray(self.robot.get_joint_positions(), dtype=float)[self.indices]
        qd = np.asarray(self.robot.get_joint_velocities(), dtype=float)[self.indices]
        if not np.isfinite(q).all() or not np.isfinite(qd).all():
            raise RuntimeError('Robot telemetry not finite')
        measured = None
        try:
            value = self.robot.get_measured_joint_efforts()
            if value is not None:
                values = np.asarray(value, dtype=float)[self.indices]
                if values.shape == (8,) and np.isfinite(values).all():
                    measured = values.tolist()
        except (AttributeError, RuntimeError, IndexError, TypeError) as exc:
            self.effort_error = type(exc).__name__
        return {'joint_positions': q.tolist(), 'joint_velocities': qd.tolist(),
                'measured_efforts': measured, 'effort_units': ['Nm'] * 6 + ['N'] * 2,
                'gripper_opening_m': float(q[-2] + q[-1]), 'timestamp_ns': timestamp}

    def capture(self, *, retries: int = 12) -> Path:
        """Atomically publish one packet; cameras share one paused simulation time.

        Timestamp is monotonic host acquisition time, not scene clock or a model
        object timestamp. No motion is commanded here. A frame is never reused.
        """
        from PIL import Image
        import omni.timeline
        timeline = omni.timeline.get_timeline_interface()
        was_playing = timeline.is_playing()
        timeline.pause()
        arrays = {}
        try:
            for _ in range(retries):
                self.rep.orchestrator.step(rt_subframes=4, pause_timeline=False, delta_time=0.0)
                arrays = {}
                valid = True
                for name, state in self.cameras.items():
                    buffers = {}
                    for channel, annotator in state['annotators'].items():
                        data = np.asarray(annotator.get_data())
                        if channel == 'rgb':
                            if data.shape[:2] != (self.height, self.width) or data.ndim != 3:
                                valid = False
                                continue
                            buffers[channel] = data[..., :3].astype(np.uint8, copy=True)
                        else:
                            data = np.asarray(data, dtype=np.float32).squeeze()
                            if data.shape != (self.height, self.width):
                                valid = False
                                continue
                            buffers[channel] = data.copy()
                    arrays[name] = buffers
                if valid:
                    break
            else:
                raise RuntimeError('Camera buffers not ready')
            timestamp = max(time.monotonic_ns(), self.last_timestamp + 1)
            observation_id = f'observation-{self.sequence:08d}'
            directory = self.packet_dir / observation_id
            directory.mkdir(exist_ok=False)
            packet = {'observation_id': observation_id, 'timestamp_ns': timestamp,
                      'cameras': {}, 'robot': self._robot_feedback(timestamp),
                      'calibration': {'status': 'unavailable'}}
            for name, buffers in arrays.items():
                camera = {'rgb': None, 'depth': None, 'intrinsics': self._intrinsics(name),
                          'depth_unit': 'm', 'timestamp_ns': timestamp}
                if 'rgb' in buffers:
                    from camera_footer import save_camera_jpeg
                    save_camera_jpeg(buffers['rgb'], directory / f'{name}-rgb.jpg', name,
                                     (timestamp-self.project_start_ns)/1e9,float(self.world.current_time))
                    camera['rgb'] = f'{name}-rgb.jpg' 
                if 'depth' in buffers:
                    from depth_codec import encode_depth
                    (directory / f'{name}-depth.npz').write_bytes(encode_depth(buffers['depth']))
                    camera['depth'] = f'{name}-depth.npz'
                packet['cameras'][name] = camera
            path = directory / 'observation.json'
            atomic_json(path, packet)
            # The broker mounts only packet_dir. latest.json paths are relative
            # to that mount, while the immutable per-observation file is local.
            latest = json.loads(json.dumps(packet))
            for camera in latest['cameras'].values():
                for channel in ('rgb', 'depth'):
                    if camera[channel] is not None:
                        camera[channel] = observation_id + '/' + camera[channel]
            atomic_json(self.packet_dir / 'latest.json', latest)
            truth=getattr(self.world,'_b601_truth',None)
            if truth:truth.observation(observation_id)
            self.sequence += 1
            self.last_timestamp = timestamp
            return path
        finally:
            if was_playing:
                timeline.play()

    def close(self):
        self.set_channels({name: {'rgb': False, 'depth': False} for name in self.camera_paths})


from robot_queue import RobotCommandQueue
