"""Self-contained Isaac Sim / RoboDojo backend for Zoetic v2 (M09/M10).

Zero imports from `ORA/` or `robodojo_generic/`. Keeps hot paths (250 Hz physics
step and >=10 Hz video frames) free of small-file disk I/O via a pre-allocated
NumPy float32 ring buffer and direct raw-frame FFmpeg pipes.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import contextlib
import fcntl
from functools import lru_cache
import hashlib
import importlib
import json
import zlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import types
from typing import Any, Iterator, Literal, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .raw_contacts import RawContacts, action_scope, copy_native_vector, native_header, speculative_only, verified_native_read
from .task_physics import ARMS, TASK_OBJECTS, TaskContacts, check_startup_contacts, discover_task_actors, startup_contact_fixture
from .asset_patches import install_asset_patches, run_settle_precheck
from .evaluator import FourWayEvaluator, collect_scene_visible_meshes
from .protocol import (
    CONTROL_PERIOD_S,
    PHYSICS_STEP_S,
    PHYSICS_STEPS_PER_TICK,
    ActionReceipt,
    EvalReadout,
    RobotBackend,
    RunConfig,
    SimInspector,
)
from .storage import (
    DATA_MOUNT,
    IPC_ROOT,
    RunDB,
    WORKSPACE_ROOT,
    allocate_ipc_dir,
    bind_shared_caches,
    verify_test_storage,
    write_atomic,
    write_json_atomic,
)

ROBO_ROOT = WORKSPACE_ROOT / "ora-runtime/robodojo-runtime/source/RoboDojo"
ASSET_ROOT = WORKSPACE_ROOT / "ora-runtime/robodojo-runtime/assets/Assets"
GRAPHICS_COMPAT_ROOT = WORKSPACE_ROOT / "ora-runtime/robodojo-runtime/graphics-compat"
B601_DIR = WORKSPACE_ROOT / "work/ora-b601-pickup/robot"
B601_USDC = B601_DIR / "b601-flat-v1.usdc"
VULKAN_CACHE_PATH = DATA_MOUNT / "shared-cache/vulkan-readback-v2.json"
KIT_LOCK_PATH = IPC_ROOT / "kit-init.lock"

FFMPEG_BIN = (
    str(WORKSPACE_ROOT / ".tools/cuda128/bin/ffmpeg")
    if (WORKSPACE_ROOT / ".tools/cuda128/bin/ffmpeg").is_file()
    else (shutil.which("ffmpeg") or "ffmpeg")
)

VULKAN_CAP = 0xFFE00000
VULKAN_PROFILE = "VP_ROBODOJO_RTX_ALLOCATION_COMPAT"
VULKAN_REV = "a400d0b10059b2cc3cd285475593eee79975a5c4"
VULKAN_PATCH_SHA256 = "4189d74dda895d78786dac467021f70084714c68cefc9826406225c797b6193e"

MOUNT_POS_M = np.array([-0.06, 0.0, 0.08], dtype=np.float64)
_Z = MOUNT_POS_M - np.array([-0.0075, 0.0, 0.0], dtype=np.float64)
_Z /= np.linalg.norm(_Z)
_X = np.array([0.0, 1.0, 0.0], dtype=np.float64)
MOUNT_ROT_MAT = np.column_stack([_X, np.cross(_Z, _X), _Z])

ORGANIZE_TABLE_SHA256 = "aceb298e78f3f39e4cf9a9f4c5a4f747b2c55f1a6006de2065e110a05f4295d6"
ORGANIZE_TABLE_4P_INSTRUCTION = (
    "Place the mouse on the mouse pad, position the keyboard over its marked frame, "
    "put the figurine on the stand, and place the alarm clock on top of the drawer unit."
)
B601_BASE_OFFSETS_M = {"left": [0.05, 0.05, 0.20], "right": [-0.05, 0.05, 0.20]}
CAMERAS = (("head", "cam_head"), ("left_wrist", "cam_left_wrist"), ("right_wrist", "cam_right_wrist"))


# ---------------------------------------------------------------------------
# Vulkan graphics-compat with shared readback cache & IPC lock
# ---------------------------------------------------------------------------

def _validate_graphics_compat() -> tuple[dict[str, Any], dict[str, Path]]:
    root = GRAPHICS_COMPAT_ROOT.resolve()
    receipt = json.loads((root / "installation.json").read_text(encoding="utf-8"))
    if receipt.get("schema") != "ora.robodojo-graphics-compat-installation.v1" or receipt.get("source_revision") != VULKAN_REV:
        raise RuntimeError("Vulkan compatibility installation revision drift")
    patches = receipt.get("patches", [])
    if len(patches) != 1 or patches[0].get("sha256") != VULKAN_PATCH_SHA256:
        raise RuntimeError("Vulkan compatibility patch drift")
    receipt["patch"] = patches[0]
    paths: dict[str, Path] = {}
    for role in ("layer", "profile", "manifest", "patch"):
        ref = receipt[role]
        p = (root / ref["path"]).resolve()
        if not p.is_relative_to(root) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != ref["sha256"]:
            raise RuntimeError(f"Vulkan compatibility {role} hash mismatch")
        paths[role] = p
    profile = json.loads(paths["profile"].read_text(encoding="utf-8"))
    caps = profile.get("capabilities", {})
    if list(caps.values()) != [{"properties": {"VkPhysicalDeviceMaintenance3Properties": {"maxMemoryAllocationSize": VULKAN_CAP}}}]:
        raise RuntimeError("Vulkan compatibility profile capability mismatch")
    return receipt, paths


def _apply_vulkan_env(paths: Mapping[str, Path], target_env: dict[str, str] | os._Environ[str] | None = None) -> None:
    env = os.environ if target_env is None else target_env
    env.update({
        "ROBODOJO_VULKAN_COMPAT_ENABLE": "1",
        "VK_KHRONOS_PROFILES_PROFILE_NAME": VULKAN_PROFILE,
        "VK_KHRONOS_PROFILES_PROFILE_DIRS": str(paths["profile"].parent),
        "VK_KHRONOS_PROFILES_SIMULATE_CAPABILITIES": "SIMULATE_PROPERTIES_BIT",
        "VK_KHRONOS_PROFILES_DEBUG_REPORTS": "DEBUG_REPORT_ERROR_BIT",
        "VK_KHRONOS_PROFILES_EMULATE_PORTABILITY": "false",
        "VK_ADD_IMPLICIT_LAYER_PATH": str(paths["manifest"].parent),
    })
    data_root = paths["manifest"].parent.parent.parent
    env["XDG_DATA_DIRS"] = f"{data_root}:{env.get('XDG_DATA_DIRS', '/usr/local/share:/usr/share')}"


def _probe_vulkan_readback_child(paths: Mapping[str, Path]) -> dict[str, Any]:
    code = f"""
import ctypes as c, json
from pathlib import Path
CAP = {VULKAN_CAP}
class App(c.Structure):
    _fields_ = [("sType", c.c_uint32), ("pNext", c.c_void_p), ("pApplicationName", c.c_char_p),
                ("applicationVersion", c.c_uint32), ("pEngineName", c.c_char_p), ("engineVersion", c.c_uint32), ("apiVersion", c.c_uint32)]
class Create(c.Structure):
    _fields_ = [("sType", c.c_uint32), ("pNext", c.c_void_p), ("flags", c.c_uint32), ("pApplicationInfo", c.c_void_p),
                ("enabledLayerCount", c.c_uint32), ("ppEnabledLayerNames", c.c_void_p), ("enabledExtensionCount", c.c_uint32), ("ppEnabledExtensionNames", c.c_void_p)]
class Props(c.Structure):
    _fields_ = [("apiVersion", c.c_uint32), ("driverVersion", c.c_uint32), ("vendorID", c.c_uint32), ("deviceID", c.c_uint32),
                ("deviceType", c.c_uint32), ("deviceName", c.c_char * 256), ("pipelineCacheUUID", c.c_uint8 * 16), ("rest", c.c_uint8 * 2048)]
class Props2(c.Structure):
    _fields_ = [("sType", c.c_uint32), ("pNext", c.c_void_p), ("properties", Props)]
class Maint3(c.Structure):
    _fields_ = [("sType", c.c_uint32), ("pNext", c.c_void_p), ("maxPerSetDescriptors", c.c_uint32), ("maxMemoryAllocationSize", c.c_uint64)]
class Id(c.Structure):
    _fields_ = [("sType", c.c_uint32), ("pNext", c.c_void_p), ("deviceUUID", c.c_uint8 * 16), ("driverUUID", c.c_uint8 * 16),
                ("deviceLUID", c.c_uint8 * 8), ("deviceNodeMask", c.c_uint32), ("deviceLUIDValid", c.c_uint32)]
def query(layer_path=None):
    vk = c.CDLL("libvulkan.so.1")
    vk.vkCreateInstance.argtypes, vk.vkCreateInstance.restype = [c.POINTER(Create), c.c_void_p, c.POINTER(c.c_void_p)], c.c_int32
    vk.vkEnumeratePhysicalDevices.argtypes, vk.vkEnumeratePhysicalDevices.restype = [c.c_void_p, c.POINTER(c.c_uint32), c.c_void_p], c.c_int32
    vk.vkGetPhysicalDeviceProperties2.argtypes, vk.vkGetPhysicalDeviceProperties2.restype = [c.c_void_p, c.POINTER(Props2)], None
    vk.vkDestroyInstance.argtypes, vk.vkDestroyInstance.restype = [c.c_void_p, c.c_void_p], None
    app = App(sType=0, pApplicationName=b"zoetic-vk-probe", apiVersion=(1 << 22) | (1 << 12))
    inst = c.c_void_p()
    assert vk.vkCreateInstance(c.byref(Create(sType=1, pApplicationInfo=c.c_void_p(c.addressof(app)))), None, c.byref(inst)) == 0
    rows = []
    try:
        cnt = c.c_uint32()
        assert vk.vkEnumeratePhysicalDevices(inst, c.byref(cnt), None) == 0 and cnt.value > 0
        devs = (c.c_void_p * cnt.value)()
        assert vk.vkEnumeratePhysicalDevices(inst, c.byref(cnt), devs) == 0
        for d in devs:
            ident = Id(sType=1000071004)
            m3 = Maint3(sType=1000168000, pNext=c.c_void_p(c.addressof(ident)))
            p2 = Props2(sType=1000059001, pNext=c.c_void_p(c.addressof(m3)))
            vk.vkGetPhysicalDeviceProperties2(d, c.byref(p2))
            if p2.properties.vendorID != 0x10DE: continue
            rows.append({{"device_uuid": bytes(ident.deviceUUID).hex(), "driver_version": int(p2.properties.driverVersion),
                          "max_memory_allocation_size": int(m3.maxMemoryAllocationSize)}})
        if layer_path:
            assert str(layer_path) in Path("/proc/self/maps").read_text(), "layer not loaded"
    finally:
        vk.vkDestroyInstance(inst, None)
    assert rows and all(r["max_memory_allocation_size"] == CAP for r in rows) if layer_path else bool(rows)
    return sorted(rows, key=lambda r: r["device_uuid"])
after = query({str(paths["layer"])!r})
print(json.dumps({{"after": after, "profile": {VULKAN_PROFILE!r}, "cap": CAP}}))
"""
    env = dict(os.environ)
    _apply_vulkan_env(paths, env)
    res = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, timeout=60, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Vulkan readback probe failed: {res.stderr.strip()}")
    return json.loads(res.stdout.strip().splitlines()[-1])


@contextlib.contextmanager
def _ipc_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def activate_vulkan_compat(*, cache_path: Path = VULKAN_CACHE_PATH, lock_path: Path = KIT_LOCK_PATH) -> tuple[dict[str, Any], dict[str, Path]]:
    """Activate Khronos Vulkan allocation limit using cached probe (0 subprocesses on hit)."""
    receipt, paths = _validate_graphics_compat()
    boot = Path("/proc/sys/kernel/random/boot_id")
    drv = Path("/proc/driver/nvidia/version")
    key_material = {
        "boot_id": boot.read_text().strip() if boot.is_file() else "unknown",
        "driver_sha256": hashlib.sha256(drv.read_bytes()).hexdigest() if drv.is_file() else "unknown",
        "files": {k: receipt[k]["sha256"] for k in ("layer", "profile", "manifest", "patch")},
        "python": sys.executable,
    }
    key = hashlib.sha256(json.dumps(key_material, sort_keys=True).encode()).hexdigest()

    def _read_cache() -> dict[str, Any] | None:
        try:
            rec = json.loads(cache_path.read_text(encoding="utf-8"))
            if rec.get("key") == key and all(r.get("max_memory_allocation_size") == VULKAN_CAP for r in rec.get("value", {}).get("after", [])):
                return rec
        except (OSError, ValueError):
            pass
        return None

    hit = _read_cache()
    if hit is not None:
        _apply_vulkan_env(paths)
        return {"cache": "hit", "key": key, **hit["value"], "files": {k: receipt[k] for k in paths}}, paths

    with _ipc_lock(lock_path):
        hit = _read_cache()
        if hit is not None:
            _apply_vulkan_env(paths)
            return {"cache": "hit_after_wait", "key": key, **hit["value"], "files": {k: receipt[k] for k in paths}}, paths
        val = _probe_vulkan_readback_child(paths)
        write_json_atomic(cache_path, {"key": key, "measured_unix_s": time.time(), "value": val})
        _apply_vulkan_env(paths)
        return {"cache": "measured", "key": key, **val, "files": {k: receipt[k] for k in paths}}, paths


# ---------------------------------------------------------------------------
# Lightweight CuRobo stub & B601_rs robot registration
# ---------------------------------------------------------------------------

class _NoopCuroboPlanner:
    """Lightweight placeholder avoiding multi-GiB CuRobo trajectory/IK warmup inside RoboDojo."""

    def __init__(self, robot_origin_pose: Any, active_joints_name: Sequence[str], all_joints: Sequence[str],
                 dt: float | None = None, yml_path: str | None = None, table_height: float = 0.74) -> None:
        import yaml

        self.robot_origin_pose = list(robot_origin_pose)
        self.active_joints_name = list(active_joints_name)
        self.all_joints = list(all_joints)
        self.dt = dt
        self.yml_path = yml_path
        self.frame_bias = [0.0, 0.0, 0.0]
        self.tool_frames = ["gripper_end"]
        self.ee_link = "gripper_end"
        if yml_path and Path(yml_path).is_file():
            data = yaml.safe_load(Path(yml_path).read_text(encoding="utf-8")) or {}
            self.frame_bias = list(data.get("planner", {}).get("frame_bias", [0.0, 0.0, 0.0]))
            kin = data.get("robot_cfg", {}).get("kinematics", {})
            self.tool_frames = list(kin.get("tool_frames") or ([kin["ee_link"]] if kin.get("ee_link") else ["gripper_end"]))
            self.ee_link = self.tool_frames[0]
        self.cspace_joint_names = list(self.active_joints_name)

    def _unsupported(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Zoetic v2 uses M08 external kinematics; RoboDojo internal CuRobo planner is disabled")

    plan_path = plan_joint = plan_batch = solve_ik_to_joint = _unsupported


def _install_curobo_stub() -> None:
    cmod = importlib.import_module("env.planner_manager.curobo_planner")
    cmod.CuroboPlanner = _NoopCuroboPlanner
    rm_mod = importlib.import_module("env.robot_manager.robot_manager")
    rm_mod.CuroboPlanner = _NoopCuroboPlanner


def _register_b601_robot(composed: Any) -> None:
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    import isaaclab.sim as su
    from env.camera_manager.capture import tiled_capture_manager as cap_mod
    from env.robot_manager import robot_manager as rm_mod

    if not B601_USDC.is_file():
        raise FileNotFoundError(f"Missing flattened B601 USD asset: {B601_USDC}")
    urdf_root = ET.parse(B601_DIR / "robot.urdf").getroot()
    effort = {f"joint{i}": float(urdf_root.find(f"joint[@name='joint{i}']/limit").get("effort")) for i in range(1, 7)}
    stiffness = {f"joint{i}": (4800.0 if i in (2, 3) else 1200.0) for i in range(1, 7)}
    damping = {f"joint{i}": (120.0 if i in (2, 3) else 60.0) for i in range(1, 7)}

    def spawn_with_contacts(prim_path: str, cfg: Any, **kwargs: Any) -> Any:
        from pxr import PhysxSchema, Usd, UsdPhysics

        prim = su.spawn_from_usd(prim_path, cfg, **kwargs)
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(child).CreateDisableGravityAttr().Set(False)
                PhysxSchema.PhysxContactReportAPI.Apply(child).CreateThresholdAttr().Set(0.0)
        return prim

    class B601:
        def __init__(self, cfg: Any) -> None:
            self.robot_type, self.robot_name, self.is_coupled = "arm", "b601_rs", False
            self.default_root_pos, self.default_root_rot = list(cfg.default_root_pos), list(cfg.default_root_rot)
            self.entity_origin_pose = self.default_root_pos + self.default_root_rot
            self.grasp_perfect_direction = cfg.grasp_perfect_direction
            self.SceneCfg = self.static_camera_list = None
            self.robot_file, self.urdf_path, self.srdf_path = str(B601_DIR), str(B601_DIR / "robot.urdf"), ""
            self.curobo_yml_path = str(B601_DIR / "curobo.yml")
            self.ee_joint_name, self.ee_link_name = "joint6", "gripper_end"
            self.arm_joints_name = [f"joint{i}" for i in range(1, 7)]
            self.gripper_joints_name = ["joint_left", "joint_right"]
            self.save_gripper_joints_name = self.arm_joints_name + self.gripper_joints_name
            self.gripper_move = {"base": "joint_left", "sign": 1.0, "mimic": ["joint_right", 1.0, 0.0]}
            self.gripper_scale, self.gripper_bias, self.base_link = [0.0, 0.05], 0.0, "base_link"
            self.delta_matrix = self.inv_delta_matrix = self.global_trans_matrix = np.eye(3)
            self.ee_type, self.rotate_lim, self.grasp_camera_reference_axis = "gripper", [-3.14, 3.14], [1, 0, 0]
            self.mesh_dir = str(B601_DIR)
            self.camera = [{"link": "B601SensorMount", "name": "cam_wrist", "type": "d435", "mesh": "pinhole", "pos": [0.0, 0.0, 0.0], "ori": [1.0, 0.0, 0.0, 0.0]}]

    def get_robot_config() -> ArticulationCfg:
        return ArticulationCfg(
            spawn=su.UsdFileCfg(
                usd_path=str(B601_USDC), func=spawn_with_contacts, activate_contact_sensors=False,
                rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
                articulation_props=su.ArticulationRootPropertiesCfg(enabled_self_collisions=True, solver_position_iteration_count=32, solver_velocity_iteration_count=4, fix_root_link=True),
            ),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos={"joint1": 0.0, "joint2": -1.0, "joint3": -1.2, "joint4": 0.0, "joint5": 0.0, "joint6": 0.0, "joint_left": 0.05, "joint_right": 0.05}),
            actuators={
                "arm": ImplicitActuatorCfg(joint_names_expr=["joint[1-6]"], effort_limit_sim=effort, velocity_limit_sim=2.0, stiffness=stiffness, damping=damping),
                "gripper": ImplicitActuatorCfg(joint_names_expr=["joint_left", "joint_right"], effort_limit_sim=30.0, velocity_limit_sim=0.1, stiffness=2300.0, damping=100.0),
            },
        )

    for sub, attrs in (("robot_class", {"B601": B601}), ("robot_config", {"get_robot_config": get_robot_config})):
        m = types.ModuleType(f"env.robot_manager.{sub}.b601_rs")
        m.__dict__.update(attrs)
        sys.modules[m.__name__] = m
    rm_mod.ROBOT_CLASS_REGISTRY["b601_rs"] = {"module": "b601_rs", "classes": ("B601",)}
    rm_mod.ROBOT_CONFIG_REGISTRY["b601_rs"] = "b601_rs"

    if not getattr(rm_mod.RobotManager._load_camera_cfg, "_zoetic_mount", False):
        orig_lcam = rm_mod.RobotManager._load_camera_cfg

        def _load_cam(manager: Any, cam_cfg: Any) -> Any:
            out = orig_lcam(manager, cam_cfg)
            if any(getattr(r, "robot_name", None) == "b601_rs" for r in manager.robot_list):
                from omegaconf import open_dict

                with open_dict(cam_cfg):
                    for arm in ("left", "right"):
                        cam_cfg[f"cam_{arm}_wrist"]["camera"]["mount_link"] = f"B601SensorMount_{arm}"
            return out

        _load_cam._zoetic_mount = True
        rm_mod.RobotManager._load_camera_cfg = _load_cam

    orig_cv = cap_mod.CameraView
    if not getattr(orig_cv, "_zoetic_preserve", False):
        class PreserveCameraView(orig_cv):
            _zoetic_preserve = True
            def __init__(self, paths: Any, *args: Any, **kwargs: Any) -> None:
                kwargs["reset_xform_properties"] = False
                super().__init__(paths, *args, **kwargs)
        cap_mod.CameraView = PreserveCameraView

    for robot in composed.robot.robots:
        robot.robot_name = "b601_rs"
        side = "left" if float(robot.default_root_pos[0]) < 0.0 else "right"
        robot.default_root_pos = [float(robot.default_root_pos[i]) + B601_BASE_OFFSETS_M[side][i] for i in range(3)]


# ---------------------------------------------------------------------------
# In-memory 250 Hz ring buffer & direct-piped 25 fps FFmpeg recorder
# ---------------------------------------------------------------------------

class PhysicsRingBuffer:
    """Zero-small-file pre-allocated float32 ring buffer flushing 5,000-step chunks into RunDB."""

    def __init__(self, db: RunDB, object_labels: Sequence[str], *, chunk_rows: int = 5000, tail_rows: int = 500, extra_columns: Sequence[str] = ()) -> None:
        self.db = db
        self.labels = list(object_labels)
        self.columns = ["step_idx", "sim_time_s", "left_gripper", "right_gripper", "robot_contact_peak_N"]
        for lbl in self.labels:
            self.columns.extend((f"{lbl}__x", f"{lbl}__y", f"{lbl}__z"))
        self.columns.extend(extra_columns)
        self.chunk_rows = int(chunk_rows)
        self.tail_rows = int(tail_rows)
        self._buf = np.zeros((self.chunk_rows, len(self.columns)), dtype=np.float32)
        self._cursor = 0
        self._step_start = 0
        self._tail: deque[np.ndarray] = deque(maxlen=self.tail_rows)
        self.total_steps = 0

    def append(self, row: Sequence[float]) -> None:
        arr = np.asarray(row, dtype=np.float32)
        if self._cursor == 0:
            self._step_start = int(arr[0])
        self._buf[self._cursor] = arr
        self._cursor += 1
        self._tail.append(arr.copy())
        self.total_steps += 1
        if self._cursor >= self.chunk_rows:
            self.flush()

    def flush(self) -> int:
        if self._cursor == 0:
            return 0
        n = self._cursor
        step_end = int(self._buf[n - 1, 0])
        self.db.append_physics_chunk(
            step_start=self._step_start, step_end=step_end, row_count=n,
            columns=self.columns, raw_float32_bytes=np.ascontiguousarray(self._buf[:n]).tobytes(),
        )
        self._cursor = 0
        return n

    def tail(self) -> tuple[np.ndarray | None, list[str]]:
        if not self._tail:
            return None, self.columns
        return np.vstack(list(self._tail)), self.columns

    def recorded(self):
        """Read all recorded physics steps at offline evaluation, including partial final chunk."""
        self.flush()
        chunks = []
        for cols, blob in self.db.conn.execute(
            "SELECT columns_json, zlib_f32_blob FROM physics_chunks ORDER BY chunk_idx"
        ):
            if json.loads(cols) != self.columns:
                raise ValueError("inconsistent physics columns")
            chunks.append(np.frombuffer(zlib.decompress(blob),dtype=np.float32).reshape(-1,len(self.columns)))
        return (np.concatenate(chunks) if chunks else None), self.columns


def _ffmpeg_env() -> dict[str, str]:
    lib_noble = str((WORKSPACE_ROOT / "claude-work/runtime/lib-noble").resolve())
    env = dict(os.environ)
    if "LD_LIBRARY_PATH" in env:
        kept = [
            p for p in env["LD_LIBRARY_PATH"].split(":")
            if p and "claude-work/runtime/lib-noble" not in p and str(Path(p).resolve()) != lib_noble
        ]
        if kept:
            env["LD_LIBRARY_PATH"] = ":".join(kept)
        else:
            env.pop("LD_LIBRARY_PATH", None)
    return env


class VideoPipeManager:
    """Pipes uint8 RGB frames directly to background H.264 CRF-18 25fps FFmpeg processes (zero temp frames)."""

    def __init__(self, videos_dir: Path, resolutions: Mapping[str, tuple[int, int]], *, fps: int = 25, crf: int = 18) -> None:
        self.videos_dir = Path(videos_dir)
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.fps, self.crf = int(fps), int(crf)
        self.resolutions = dict(resolutions)
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._frame_counts: dict[str, int] = {cam: 0 for cam in resolutions}
        self._last_rgb: dict[str, bytes] = {}
        self._last_capture_s: dict[str, float | None] = {}
        self._time_ranges = {cam: [] for cam in resolutions}
        self._paths: dict[str, Path] = {}
        self._motion_sim_s = 0.0
        self._closed = False
        child_env = _ffmpeg_env()
        for cam, (w, h) in self.resolutions.items():
            out_mp4 = self.videos_dir / f"{cam}.mp4"
            self._paths[cam] = out_mp4
            cmd = [
                FFMPEG_BIN, "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "pipe:0",
                "-an", "-vcodec", "libx264", "-crf", str(self.crf), "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
            ]
            self._procs[cam] = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=child_env)

    def cache_still_frames(self, frames_rgb: Mapping[str, np.ndarray], *, source_sim_s: float | None = None) -> None:
        if self._closed:
            return
        for cam in self._procs:
            if cam in frames_rgb and frames_rgb[cam] is not None:
                self._last_capture_s[cam] = source_sim_s
                self._last_rgb[cam] = np.ascontiguousarray(frames_rgb[cam][:, :, :3], dtype=np.uint8).tobytes()

    def _map_range(self, camera, start, stop, source_sim_s):
        if stop > start:
            self._time_ranges[camera].append({"first_frame": start, "end_frame_exclusive": stop,
                                              "captured_sim_s": source_sim_s})

    def push_frames(self, frames_rgb: Mapping[str, np.ndarray], *, dt_motion_s: float,
                    source_sim_s: float | None = None) -> None:
        if self._closed:
            return
        self._motion_sim_s += max(0.0, float(dt_motion_s))
        target_idx = round(self._motion_sim_s * self.fps)
        for cam, proc in self._procs.items():
            if cam not in frames_rgb or proc.stdin is None:
                continue
            raw = np.ascontiguousarray(frames_rgb[cam][:, :, :3], dtype=np.uint8).tobytes()
            cur_n = self._frame_counts[cam]
            prev = self._last_rgb.get(cam, raw)
            prev_s = self._last_capture_s.get(cam, source_sim_s)
            self._last_capture_s[cam] = source_sim_s
            self._last_rgb[cam] = raw
            if cur_n >= target_idx:
                continue
            self._map_range(cam, cur_n, target_idx - 1, prev_s)
            while cur_n < target_idx - 1:
                proc.stdin.write(prev)
                cur_n += 1
            proc.stdin.write(raw)
            self._map_range(cam, cur_n, cur_n + 1, source_sim_s)
            self._frame_counts[cam] = cur_n + 1

    def close(self) -> dict[str, Any]:
        if self._closed:
            return {cam: {"path": str(p), "frames": self._frame_counts[cam]} for cam, p in self._paths.items()}
        self._closed = True
        meta: dict[str, Any] = {}
        for cam, proc in self._procs.items():
            try:
                if proc.stdin is not None:
                    if self._frame_counts.get(cam, 0) == 0 and cam in self._last_rgb:
                        proc.stdin.write(self._last_rgb[cam])
                        self._map_range(cam, 0, 1, self._last_capture_s.get(cam))
                        self._frame_counts[cam] = 1
                    proc.stdin.flush()
                    proc.stdin.close()
                    proc.stdin = None
                _, err = proc.communicate(timeout=30)
                if proc.returncode != 0:
                    raise RuntimeError(f"FFmpeg {cam} exited {proc.returncode}: {err.decode(errors='replace')[-300:]}")
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise RuntimeError(f"FFmpeg {cam} timed out finalizing MP4")
            p = self._paths[cam]
            meta[cam] = {
                "path": str(p), "frames": self._frame_counts[cam], "fps": self.fps, "crf": self.crf,
                "size_bytes": p.stat().st_size if p.is_file() else 0,
            }
        from zoetic.storage import write_json_atomic
        write_json_atomic(self.videos_dir / "video-time-map.json", {
            "fps": self.fps, "time_mode": "motion_only", "frame_counts": self._frame_counts,
            "ranges": self._time_ranges,
        })
        return meta


# ---------------------------------------------------------------------------
# Backend + SimInspector implementations
# ---------------------------------------------------------------------------

def _to_np(val: Any, dtype: Any = np.float64) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    elif hasattr(val, "numpy"):
        val = val.numpy()
    return np.asarray(val, dtype=dtype)


def _gripper_norm(robot: Any, physical: float) -> float:
    lo, hi = robot.gripper_scale
    val = (physical - lo) / (hi - lo)
    return float(np.clip(val if robot.gripper_move["sign"] == 1 else (1.0 - val), 0.0, 1.0))


class SimRobodojoBackend:
    """Implements `protocol.RobotBackend` over direct RoboDojo + B601 simulator control."""

    def __init__(
        self, *, config: RunConfig, env: Any, app: Any, run_dir: Path, db: RunDB,
        robots: dict[str, Any], ring: PhysicsRingBuffer, video: VideoPipeManager | None,
        sync_wrist_fn: Any, sim_step_contact_peak: list[float], lock_handle: Any,
    ) -> None:
        self._cfg = config
        self._env = env
        self._app = app
        self._run_dir = Path(run_dir)
        self._db = db
        self._robots = robots
        self._ring = ring
        self._video = video
        self._sync_wrists = sync_wrist_fn
        self._contact_peak_holder = sim_step_contact_peak
        self._lock_handle = lock_handle
        self._closed = False
        self._action_seq = 0
        self._last_vid_sim_s = -1.0
        self._last_vid_capture_t = 0.0
        self._capabilities = self._build_capabilities()

    def _build_capabilities(self) -> frozenset[str]:
        caps = {"pause_between_actions", "stream_joint_targets", "hold_measured", "effort_feedback"}
        if self._cfg.depth_enabled:
            caps.add("depth_camera")
        if getattr(self._env, "interact", False):
            caps.add("scripted_opponent")
        if self._cfg.info_mode in ("spatial_open", "full_feasibility"):
            caps.add("scene_truth")
        return frozenset(caps)

    def capabilities(self) -> frozenset[str]:
        return self._capabilities

    def clock(self) -> dict[str, float | int]:
        step = int(self._env.sim.sim.current_time_step_index)
        return {
            "physics_step": step,
            "ticks": int(self._env.take_action_cnt[0]),
            "sim_seconds": step * PHYSICS_STEP_S,
            "wall_unix_s": time.time(),
        }

    def budget(self) -> dict[str, int | None]:
        used = int(self._env.take_action_cnt[0])
        orig = int(getattr(self._env, "_original_step_lim", self._env.step_lim))
        allowed = self._cfg.task_time_limit_ticks
        return {"ticks_used": used, "ticks_allowed": allowed, "original_ticks_allowed": orig}

    def task_instruction(self) -> str:
        return str(self._env.obs_manager.instruction[0])

    def read_proprio(self) -> dict[str, Any]:
        rm = self._env.robot_manager
        arms: dict[str, Any] = {}
        for arm, robot in self._robots.items():
            art = rm.robot_key[rm.robot_list.index(robot)]
            wxyz = _to_np(rm.get_real_endpose(robot, env_idx_list=[0])[0]).reshape(7)
            pose_xyzw = [float(wxyz[0]), float(wxyz[1]), float(wxyz[2]), float(wxyz[4]), float(wxyz[5]), float(wxyz[6]), float(wxyz[3])]
            q = _to_np(rm.get_joint(robot, env_idx_list=[0])[0]).reshape(-1)
            fg = _to_np(rm.get_end_effector_real_val(robot, env_idx_list=[0])[0]).reshape(-1)
            vel = _to_np(art.data.joint_vel[0, robot.arm_joint_indices]).reshape(-1)
            eff = _to_np(art.data.applied_torque[0, robot.arm_joint_indices]).reshape(-1)
            key = rm.process_name(robot.gripper_name)
            g_cmd = float(rm.control_manager.prev_control[0][key]["position"][0])
            arms[arm] = {
                "pose_xyz_xyzw": pose_xyzw,
                "joints_rad": q.tolist(),
                "joint_velocities_rad_s": vel.tolist(),
                "joint_efforts_nm": eff.tolist(),
                "finger_positions_m": fg.tolist(),
                "finger_gap_m": float(np.sum(fg[:2])),
                "gripper_normalized": (_gripper_norm(robot, float(fg[0])) + _gripper_norm(robot, float(fg[1]))) * 0.5,
                "gripper_directive": _gripper_norm(robot, g_cmd),
            }
        return {"end_effectors": arms, "measurement_source": "simulator_link_pose_and_joint_encoders"}

    def _read_raw_camera_rgb(self) -> dict[str, np.ndarray]:
        cm = self._env.capture_manager
        out: dict[str, np.ndarray] = {}
        for cam, src in CAMERAS:
            idx = self._env.camera_manager.camera_names[0].index(src)
            view = cm.tiled_cameras[idx]
            w, h = map(int, view.camera_resolution)
            raw = view._annotators["rgba"].get_data(device="cpu")
            buf = raw["data"] if isinstance(raw, dict) else raw
            arr = _to_np(buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()
            out[cam] = arr
        return out

    def _maybe_video_frame(self, *, force: bool = False) -> None:
        if self._video is None:
            return
        sim_s = int(self._env.sim.sim.current_time_step_index) * PHYSICS_STEP_S
        if not force and (sim_s - self._last_vid_sim_s) < 0.1 - 1e-9:
            return
        self._sync_wrists()
        self._env.render()  # Single fast RGB render; skips double-frame geometry gate and depth copies.
        dt_vid = 0.0 if self._last_vid_sim_s < 0 else (sim_s - self._last_vid_sim_s)
        self._video.push_frames(self._read_raw_camera_rgb(), dt_motion_s=dt_vid, source_sim_s=sim_s)
        self._last_vid_sim_s = sim_s

    def _physical_camera_pose_cv(self, camera: Any, origin: np.ndarray) -> np.ndarray:
        use_fabric = bool(getattr(self._env, "use_fabric", True))
        if use_fabric and self._cfg.robot == "b601":
            import usdrt

            hier = camera._prim_view._get_fabric_hierarchy()
            hier.update_world_xforms()
            pose = np.asarray(hier.get_world_xform(usdrt.Sdf.Path(camera.prim_path)), dtype=np.float64).T.copy()
        else:
            positions, orientations = camera._prim_view.get_world_poses(usd=not use_fabric)
            p, q = _to_np(positions[0]), _to_np(orientations[0])
            pose = np.eye(4, dtype=np.float64)
            pose[:3, 3] = p[:3]
            pose[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        pose[:3, 3] -= origin
        return pose @ np.diag([1.0, -1.0, -1.0, 1.0])

    @staticmethod
    def _rendered_camera_pose_cv(params: Mapping[str, Any], origin: np.ndarray) -> np.ndarray:
        view = np.asarray(params["cameraViewTransform"], dtype=np.float64).reshape(4, 4).T
        if not np.isfinite(view).all() or np.linalg.matrix_rank(view) != 4:
            raise ValueError("Invalid renderer camera view transform; check graphics plugin initialization")
        pose = np.linalg.inv(np.diag([1.0, -1.0, -1.0, 1.0]) @ view)
        pose[:3, 3] -= origin
        return pose

    @staticmethod
    def _rendered_intrinsics(params: Mapping[str, Any], resolution: tuple[int, int]) -> np.ndarray:
        w, h = resolution
        proj = np.asarray(params["cameraProjection"], dtype=np.float64).reshape(4, 4)
        if not np.isfinite(proj).all() or proj[0, 0] <= 0 or proj[1, 1] <= 0:
            raise ValueError("Invalid renderer camera focal length; check graphics initialization")
        return np.array([[proj[0, 0] * w / 2.0, 0.0, w / 2.0], [0.0, proj[1, 1] * h / 2.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def capture_rgbd(self, *, include_depth: bool = True) -> dict[str, Any]:
        """Synchronize cameras cleanly for model observation frames and read OpenCV RGB (+ metric depth)."""
        if self._closed:
            raise RuntimeError("Backend already closed")
        step0 = int(self._env.sim.sim.current_time_step_index)
        sim_t = float(self._env.sim.sim.current_time)
        cm = self._env.capture_manager
        cm_mgr = self._env.camera_manager
        origin = _to_np(self._env.sim.scene.env_origins[0]).reshape(3)
        cam_poses_cv: dict[str, np.ndarray] = {}
        cam_intrinsics: dict[str, np.ndarray] = {}

        synced = False
        for idx in range(8):
            self._sync_wrists()
            self._env.render()
            if int(self._env.sim.sim.current_time_step_index) != step0:
                raise RuntimeError("Render synchronization advanced physics")
            times, ref_frames, aligned = [], set(), True
            for cam, src in CAMERAS:
                ith = cm_mgr.camera_names[0].index(src)
                v = cm.tiled_cameras[ith]
                t_val = float(v._zoetic_sim_time.get_data()["simulationTime"])
                times.append(t_val)
                ref = v._zoetic_ref_time.get_data()
                ref_frames.add((int(ref["referenceTimeNumerator"]), int(ref["referenceTimeDenominator"])))
                params = v._zoetic_cam_params.get_data()
                rend_pose = self._rendered_camera_pose_cv(params, origin)
                phys_pose = self._physical_camera_pose_cv(cm_mgr.cameras[0][ith], origin)
                if not np.allclose(rend_pose, phys_pose, rtol=0.0, atol=1e-4):
                    aligned = False
                cam_poses_cv[cam] = rend_pose
                cam_intrinsics[cam] = self._rendered_intrinsics(params, tuple(map(int, v.camera_resolution)))
            if idx >= 1 and len(ref_frames) == 1 and aligned and all(np.isfinite(t) and abs(t - sim_t) <= 1e-5 for t in times):
                synced = True
                break
        if not synced:
            raise TimeoutError("Camera render products did not reach aligned current physics frame")

        obs = self._env.obs_manager.get_obs(env_idx_list=[0])[0]["vision"]
        cameras: dict[str, Any] = {}
        for cam, src in CAMERAS:
            v = obs[src]
            ith = cm_mgr.camera_names[0].index(src)
            orig_k = _to_np(cm_mgr.get_camera_intrinsics(ith, 0)).reshape(3, 3)
            if not np.allclose(cam_intrinsics[cam], orig_k, rtol=1e-5, atol=1e-4):
                raise RuntimeError(f"Camera {cam} render projection differs from RoboDojo calibration")
            entry: dict[str, Any] = {
                "rgb": np.ascontiguousarray(v["color"][:, :, :3], dtype=np.uint8),
                "intrinsic_3x3": cam_intrinsics[cam].tolist(),
                "cam2world_4x4": cam_poses_cv[cam].tolist(),
            }
            if include_depth and self._cfg.depth_enabled and "depth" in v:
                entry["depth_m"] = np.ascontiguousarray(v["depth"], dtype=np.float32)
            cameras[cam] = entry
        if self._video is not None:
            self._video.cache_still_frames({cam: entry["rgb"] for cam, entry in cameras.items()},
                                          source_sim_s=self.clock()["sim_seconds"])
        return {"cameras": cameras, "proprio": self.read_proprio(), "clock": self.clock()}

    @staticmethod
    def _clone_ctrl_val(val: Any) -> Any:
        if isinstance(val, list):
            return list(val)
        if isinstance(val, dict):
            return {k: SimRobodojoBackend._clone_ctrl_val(v) for k, v in val.items()}
        if isinstance(val, (int, float, str, bool, type(None), tuple)):
            return val
        if hasattr(val, "clone"):
            return val.clone()
        if hasattr(val, "copy"):
            return val.copy()
        return deepcopy(val)

    def _step_control_tick(self, control_cmd: Mapping[str, Any]) -> None:
        rm = self._env.robot_manager
        cm = rm.control_manager
        # Apply articulated self-weight feed-forward only to the B601 arm being
        # commanded. The initial settled pose and the other arm retain their
        # original drive targets. The position drive and its effort limit remain active.
        if self._cfg.robot == "b601":
            for robot in self._robots.values():
                if rm.process_name(robot.arm_name) in control_cmd:
                    art = rm.robot_key[rm.robot_list.index(robot)]
                    joints = robot.arm_joint_indices
                    gravity_efforts = art.root_physx_view.get_gravity_compensation_forces()[:, joints]
                    art.set_joint_effort_target(gravity_efforts, joint_ids=joints)
        clone = self._clone_ctrl_val
        base_cmd = dict(control_cmd)
        seq = [clone(base_cmd) for _ in range(PHYSICS_STEPS_PER_TICK)]
        for robot in rm.robot_list:
            if robot.type != "target" and hasattr(self._env, "support_arm_action"):
                for step in seq:
                    if self._env.support_arm_action[0]:
                        step.update(self._env.support_arm_action[0].pop(0))
        cm.push([0], [seq])
        self._env.take_action_cnt[0] += 1
        for requested in seq:
            prev = cm.prev_control[0]
            cmds = cm.pop([0])
            resolved = clone(cmds[0].get_action(rm, env_idx=0))
            for k, val in prev.items():
                if k not in requested:
                    resolved[k] = clone(val)
            cmds[0].get_action = (lambda r, env_idx=0, _res=resolved, _c=clone: _c(_res))
            cm.prev_control[0] = resolved
            self._env.step(meta_control_list=cmds)
            self._env.sim_step(render=False)
        if not self._cfg.egg_events_only:
            self._env.reward_manager.step(env_idx_list=[0])
        if getattr(self._env, "interact", False) and hasattr(self._env, "query_support_arm_traj"):
            self._env.query_support_arm_traj(env_idx=0)
            if hasattr(self._env, "check_support_arm_stable"):
                self._env.check_support_arm_stable(env_idx=0)

    def _peak_effort_nm(self, arm: str) -> float:
        rm = self._env.robot_manager
        robot = self._robots[arm]
        art = rm.robot_key[rm.robot_list.index(robot)]
        return float(np.max(np.abs(_to_np(art.data.applied_torque[0, robot.arm_joint_indices]))))

    @action_scope
    def stream_joint_path(
        self, arm: str, waypoints_q: Sequence[Sequence[float]], *,
        planned_path_kind: Literal["cartesian_line", "joint_interpolation"] = "cartesian_line",
        target_pose_xyz_xyzw: Sequence[float] | None = None,
        line_start_xyz: Sequence[float] | None = None, line_end_xyz: Sequence[float] | None = None,
        min_self_clearance_m: float | None = None, closest_link_pair: tuple[str, str] | None = None,
        min_inter_arm_clearance_m: float | None = None, max_ticks: int = 500,
    ) -> ActionReceipt:
        self._action_seq += 1
        aid = f"act-{self._action_seq:04d}"
        p0 = int(self._env.sim.sim.current_time_step_index)
        rm = self._env.robot_manager
        robot = self._robots[arm]
        arm_key = rm.process_name(robot.arm_name)
        peak_eff = 0.0
        max_dev = 0.0
        ticks = 0
        stop_reason: Any = "completed_trajectory"
        if not waypoints_q:
            stop_reason = "noop"
        else:
            exec_wps = list(waypoints_q[1:]) if len(waypoints_q) > 1 else list(waypoints_q)
            limit_ticks = int(max_ticks)
            if self._cfg.task_time_limit_ticks is not None:
                rem = max(0, int(self._cfg.task_time_limit_ticks) - int(self._env.take_action_cnt[0]))
                if rem == 0:
                    limit_ticks = 0
                    stop_reason = "tick_budget"
                else:
                    limit_ticks = min(limit_ticks, rem)

            def _update_line_dev(cur_xyz: Sequence[float]) -> None:
                nonlocal max_dev
                if line_start_xyz is not None and line_end_xyz is not None:
                    cur_p = np.asarray(cur_xyz, dtype=np.float64)
                    a, b = np.asarray(line_start_xyz, dtype=np.float64), np.asarray(line_end_xyz, dtype=np.float64)
                    ab = b - a; ln2 = float(np.dot(ab, ab))
                    t_proj = float(np.clip(np.dot(cur_p - a, ab) / ln2, 0.0, 1.0)) if ln2 > 1e-12 else 0.0
                    max_dev = max(max_dev, float(np.linalg.norm(cur_p - (a + t_proj * ab))))

            self._maybe_video_frame(force=True)
            for wp in exec_wps[:limit_ticks]:
                q_t = [float(x) for x in wp]
                self._step_control_tick({arm_key: {"position": q_t}})
                ticks += 1
                peak_eff = max(peak_eff, self._peak_effort_nm(arm))
                if line_start_xyz is not None and line_end_xyz is not None:
                    _update_line_dev(self.read_proprio()["end_effectors"][arm]["pose_xyz_xyzw"][:3])
                self._maybe_video_frame(force=False)
            if ticks < len(exec_wps) and stop_reason == "completed_trajectory":
                stop_reason = "tick_budget"
            if stop_reason == "completed_trajectory" and ticks > 0 and exec_wps:
                max_settle_rem = max(0, limit_ticks - ticks)
                if self._cfg.task_time_limit_ticks is not None:
                    ep_rem = max(0, int(self._cfg.task_time_limit_ticks) - int(self._env.take_action_cnt[0]))
                    max_settle_rem = min(max_settle_rem, ep_rem)
                q_final = [float(x) for x in exec_wps[-1]]
                q_prev = [float(x) for x in self.read_proprio()["end_effectors"][arm]["joints_rad"]]
                still_ticks = 0
                for _ in range(min(10, max_settle_rem)):
                    self._step_control_tick({arm_key: {"position": q_final}})
                    ticks += 1
                    peak_eff = max(peak_eff, self._peak_effort_nm(arm))
                    ee_now = self.read_proprio()["end_effectors"][arm]
                    q_now = [float(x) for x in ee_now["joints_rad"]]
                    cur_pose = ee_now["pose_xyz_xyzw"]
                    _update_line_dev(cur_pose[:3])
                    self._maybe_video_frame(force=False)
                    max_dq = max((abs(a - b) for a, b in zip(q_now, q_prev)), default=0.0)
                    still_ticks = (still_ticks + 1) if max_dq < 5e-4 else 0
                    q_prev = q_now
                    settled_pose = False
                    if target_pose_xyz_xyzw is not None and max_dq < 5e-4:
                        tp_xyz = np.asarray(target_pose_xyz_xyzw[:3], dtype=np.float64)
                        pos_err_now = float(np.linalg.norm(tp_xyz - np.asarray(cur_pose[:3], dtype=np.float64)))
                        settled_pose = pos_err_now <= 0.0005
                    if settled_pose or (target_pose_xyz_xyzw is None and still_ticks >= 2):
                        break
            self._maybe_video_frame(force=True)

        p1 = int(self._env.sim.sim.current_time_step_index)
        meas = self.read_proprio()["end_effectors"][arm]
        pos_err = orient_err = None
        if target_pose_xyz_xyzw is not None:
            tp = np.asarray(target_pose_xyz_xyzw, dtype=np.float64)
            mp = np.asarray(meas["pose_xyz_xyzw"], dtype=np.float64)
            pos_err = float(np.linalg.norm(tp[:3] - mp[:3]))
            orient_err = float(2.0 * math.acos(float(np.clip(abs(np.dot(tp[3:], mp[3:])), 0.0, 1.0))))
        return ActionReceipt(
            action_id=aid, tool="stream_joint_path", arm=arm, stop_reason=stop_reason,
            planned_path_kind=planned_path_kind, ticks_executed=ticks,
            sim_seconds=(p1 - p0) * PHYSICS_STEP_S, physics_step_start=p0, physics_step_end=p1,
            position_error_m=pos_err, max_line_deviation_m=(max_dev if line_start_xyz is not None else None),
            orientation_error_rad=orient_err, finger_gap_m=meas["finger_gap_m"],
            min_self_clearance_m=min_self_clearance_m, closest_link_pair=closest_link_pair,
            min_inter_arm_clearance_m=min_inter_arm_clearance_m, peak_joint_effort_nm=peak_eff,
            measured_pose_xyz_xyzw=meas["pose_xyz_xyzw"], measured_joints_rad=meas["joints_rad"],
            measurement_source="simulator_link_pose_and_joint_encoders",
        )

    @action_scope
    def drive_gripper(self, targets_width_m: Mapping[str, float], *, max_ticks: int = 25) -> ActionReceipt:
        self._action_seq += 1
        aid = f"act-{self._action_seq:04d}"
        p0 = int(self._env.sim.sim.current_time_step_index)
        rm = self._env.robot_manager
        cmd: dict[str, Any] = {}
        target_sum = 0.0
        arms = sorted(targets_width_m)
        for arm in arms:
            robot = self._robots[arm]
            lo, hi = float(robot.gripper_scale[0]), float(robot.gripper_scale[1])
            per_finger = float(np.clip(float(targets_width_m[arm]) * 0.5, lo, hi))
            mimic = per_finger * float(robot.gripper_move["mimic"][1]) + float(robot.gripper_move["mimic"][2])
            cmd[rm.process_name(robot.gripper_name)] = {"position": [per_finger, mimic]}
            target_sum = per_finger + mimic

        ticks = 0
        still_count = 0
        prev_gap: float | None = None
        stop_reason: Any = "completed_trajectory"
        self._maybe_video_frame(force=True)
        for _ in range(int(max_ticks)):
            self._step_control_tick(cmd)
            ticks += 1
            self._maybe_video_frame(force=False)
            cur_ee = self.read_proprio()["end_effectors"]
            cur_gap = float(np.mean([cur_ee[a]["finger_gap_m"] for a in arms]))
            if abs(cur_gap - target_sum) <= 0.0015:
                break
            still_count = (still_count + 1) if (prev_gap is not None and abs(cur_gap - prev_gap) < 0.0005) else 0
            prev_gap = cur_gap
            if ticks >= 4 and still_count >= 3:
                stop_reason = "stalled"
                break
        self._maybe_video_frame(force=True)
        p1 = int(self._env.sim.sim.current_time_step_index)
        arm_ref = arms[0] if len(arms) == 1 else "both"
        meas = self.read_proprio()["end_effectors"][arms[0]]
        return ActionReceipt(
            action_id=aid, tool="drive_gripper", arm=arm_ref, stop_reason=stop_reason,
            planned_path_kind="gripper", ticks_executed=ticks, sim_seconds=(p1 - p0) * PHYSICS_STEP_S,
            physics_step_start=p0, physics_step_end=p1, finger_gap_m=meas["finger_gap_m"],
            finger_target_sum_m=target_sum, finger_excess_over_target_m=meas["finger_gap_m"] - target_sum,
            measured_pose_xyz_xyzw=meas["pose_xyz_xyzw"], measured_joints_rad=meas["joints_rad"],
            measurement_source="simulator_link_pose_and_joint_encoders",
        )

    @action_scope
    def hold_steps(self, ticks: int) -> ActionReceipt:
        self._action_seq += 1
        aid = f"act-{self._action_seq:04d}"
        p0 = int(self._env.sim.sim.current_time_step_index)
        self._maybe_video_frame(force=True)
        for _ in range(int(ticks)):
            self._step_control_tick({})
            self._maybe_video_frame(force=False)
        self._maybe_video_frame(force=True)
        p1 = int(self._env.sim.sim.current_time_step_index)
        return ActionReceipt(
            action_id=aid, tool="hold_steps", arm="both", stop_reason="completed_trajectory",
            planned_path_kind="hold", ticks_executed=int(ticks), sim_seconds=(p1 - p0) * PHYSICS_STEP_S,
            physics_step_start=p0, physics_step_end=p1,
            measurement_source="simulator_link_pose_and_joint_encoders",
        )

    @action_scope
    def step_opponent_turn(self, max_ticks: int = 250) -> ActionReceipt:
        self._action_seq += 1
        aid = f"act-{self._action_seq:04d}"
        p0 = int(self._env.sim.sim.current_time_step_index)
        if hasattr(self._env, "query_support_arm_traj"):
            self._env.query_support_arm_traj(env_idx=0)
        q = getattr(self._env, "support_arm_action", [[]])
        ticks = 0
        self._maybe_video_frame(force=True)
        while q and q[0] and ticks < int(max_ticks):
            self._step_control_tick({})
            ticks += 1
            self._maybe_video_frame(force=False)
        self._maybe_video_frame(force=True)
        p1 = int(self._env.sim.sim.current_time_step_index)
        return ActionReceipt(
            action_id=aid, tool="step_opponent_turn", arm="opponent",
            stop_reason=("opponent_finished" if not (q and q[0]) else "tick_budget"),
            planned_path_kind="opponent", ticks_executed=ticks, sim_seconds=(p1 - p0) * PHYSICS_STEP_S,
            physics_step_start=p0, physics_step_end=p1,
            measurement_source="simulator_link_pose_and_joint_encoders",
        )

    def flush_recordings(self) -> dict[str, Any]:
        if self._cfg.task == "pour_liquid_into_cup":
            from .fluid_readback import capture as capture_fluid
            capture_fluid(self._env, self._run_dir, "final")
        raw_failure = None
        if getattr(self, "_raw_contacts", None) is not None:
            try:
                self._raw_contacts.flush()
            except (OSError, ValueError) as exc:
                raw_failure = exc
                self._db.set_meta("raw_contact_archive_error", repr(exc))
            self._db.set_meta("raw_contact_timing", self._raw_contacts.timings)
        eggs = getattr(self, "_egg_recorder", None)
        if eggs is not None and not eggs.stream.closed:
            eggs.flush()
        flushed_rows = self._ring.flush()
        vmeta = self._video.close() if self._video is not None else {}
        payload = {
            "physics_total_steps": self._ring.total_steps,
            "last_chunk_flushed_rows": flushed_rows,
            "videos": vmeta,
        }
        self._db.set_meta("recordings", payload)
        if raw_failure is not None:
            raise raw_failure
        return payload

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Flush ring buffer and close FFmpeg pipes cleanly.
        # Do NOT call self._app.close(): omni.syntheticdata.plugin deadlocks in C++ while holding
        # the GIL during plugin unload; __main__.py calls os._exit(code) after DB & stdout flush,
        # allowing the Linux kernel to reclaim CUDA/Vulkan contexts in <5ms with zero hang.
        try:
            self.flush_recordings()
        finally:
            try:
                if getattr(self, "_raw_contacts", None) is not None:
                    self._raw_contacts.close()
            except OSError as exc:
                self._db.set_meta("raw_contact_archive_error", repr(exc))
                raise
            finally:
                eggs = getattr(self, "_egg_recorder", None)
                if eggs is not None and not eggs.stream.closed:
                    eggs.stream.close()


class RobodojoSimInspector:
    """Implements `protocol.SimInspector`: host-private scene access & 4-way evaluation."""

    def __init__(self, *, env: Any, config: RunConfig, evaluator: FourWayEvaluator, backend: SimRobodojoBackend) -> None:
        self._env, self._cfg, self._eval, self._backend = env, config, evaluator, backend

    def scene_read(self) -> dict[str, Any]:
        from zoetic.scene_info import spatial_scene
        if self._cfg.info_mode not in ("spatial_open", "full_feasibility"):
            raise PermissionError("Spatial scene information is disabled")
        return spatial_scene(self._env, getattr(self._backend, "_robots", {}))

    def scene_export_all(self, dest_dir: Path) -> dict[str, Any]:
        if self._cfg.info_mode != "full_feasibility":
            raise PermissionError("Full feasibility information is disabled")
        import omni.usd
        from zoetic.scene_info import export_scene
        return export_scene(self._env, self._cfg.task, Path(dest_dir), ROBO_ROOT / "task/RoboDojo",
                            omni.usd.get_context().get_stage(), collect_scene_visible_meshes(self._env))

    def evaluate_four_way(self, *, model_declared_finished: bool, model_final_self_check: dict[str, Any] | None = None) -> EvalReadout:
        if self._cfg.egg_events_only:
            from .egg_event_archive import finish
            finish(self._backend._run_dir, self._backend._ring, self._backend._raw_contacts)
            return EvalReadout(
                original_reward=None, original_score=None, met_within_original_tick_limit=None,
                original_ticks_used=int(self._env.take_action_cnt[0]), original_ticks_limit=self._env._original_step_lim,
                unmet_original_conditions=[], without_arms_home_passed=None, arms_home_was_only_blocker=None,
                without_arms_home_unmet=[], physical_verification_passed=None, max_mesh_penetration_mm=None,
                open_gripper_support_ratio=None, physical_findings=[], model_declared_finished=model_declared_finished,
                model_final_self_check=model_final_self_check, self_check_matches_physical=None)
        return self._eval.evaluate(model_declared_finished=model_declared_finished, model_final_self_check=model_final_self_check, run_mode=self._cfg.mode)

    def flush_recordings(self) -> dict[str, Any]:
        return self._backend.flush_recordings()


# ---------------------------------------------------------------------------
# Public entrypoint: create_sim_session
# ---------------------------------------------------------------------------

def _check_tic_tac_toe_opponent(env: Any) -> None:
    rm = env.robot_manager
    opp = rm.get_robot_by_arm_name("support_arm0")
    art = rm.robot_key[rm.robot_list.index(opp)]
    arm_width = len(opp.arm_joint_indices)
    eef_width = len(opp.gripper_joint_indices)
    for ch, indices, declared in (("arm", opp.arm_joint_indices, opp.arm_joints_name), ("eef", opp.gripper_joint_indices, opp.gripper_joints_name)):
        bound = [art.joint_names[int(i)] for i in indices]
        if bound != list(declared) or len(set(bound)) != len(bound):
            raise RuntimeError(f"play_tic_tac_toe opponent {ch} joint binding mismatch: {bound} != {list(declared)}")
    grid = getattr(env, "traj", [])
    if len(grid) != 4 or any(len(r) != 9 for r in grid):
        raise RuntimeError("play_tic_tac_toe opponent trajectory table must be 4x9")
    for row in grid:
        for cmd in row:
            for ch, width in (("arm", arm_width), ("eef", eef_width)):
                for fld in ("position", "velocity"):
                    shape = tuple(cmd[ch][fld].shape)
                    if len(shape) != 2 or shape[0] <= 0 or shape[-1] != width:
                        raise RuntimeError(
                            f"play_tic_tac_toe opponent trajectory axis mismatch for {opp.robot_name}: "
                            f"expected {ch}.{fld}[T, {width}], got shape {shape}"
                        )


_LIVE_KIT_REFS: list[Any] = []


def create_sim_session(config: RunConfig, run_dir: Path, db: RunDB) -> tuple[RobotBackend, SimInspector, dict[str, Any]]:
    """Launch isolated headless Isaac Sim + RoboDojo session returning (RobotBackend, SimInspector, startup_meta)."""
    cfg = config.validated()
    run_dir = Path(run_dir).resolve()
    verify_test_storage()
    from zoetic.native_runtime import check_libraries
    check_libraries()
    from zoetic.cpu_affinity import apply_from_env
    affinity_info = apply_from_env()
    db.set_meta("cpu_affinity", affinity_info)
    rt_dir = run_dir / "runtime"
    env_vars = bind_shared_caches(rt_dir)
    ipc_dir = allocate_ipc_dir(run_dir.name)
    env_vars["XDG_RUNTIME_DIR"] = str(ipc_dir)
    os.environ.update(env_vars)
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

    omni_cfg = rt_dir / "config/omniverse"
    omni_cfg.mkdir(parents=True, exist_ok=True)
    os.environ["OMNI_CONFIG_PATH"] = str(omni_cfg)
    ov_paths = {k: str(rt_dir / sub) for k, sub in (("data_root", "data/ov"), ("cache_root", "cache/ov"), ("logs_root", "logs/ov"))}
    for p in ov_paths.values():
        Path(p).mkdir(parents=True, exist_ok=True)
    if not (omni_cfg / "omniverse.toml").exists():
        write_atomic(omni_cfg / "omniverse.toml", "[paths]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in ov_paths.items()))

    privacy_file = rt_dir / "crash-reporting-privacy.toml"
    write_atomic(privacy_file, "[privacy]\nperformance = false\npersonalization = false\nusage = false\n", mode=0o444)
    os.environ.update({"OMNI_CRASHREPORTER_URL": "", "OMNI_CRASHREPORTER_SKIPOLDDUMPUPLOAD": "1", "OMNI_CRASHREPORTER_PRESERVEDUMP": "1", "OMNI_CRASHREPORTER_ENABLED": "1"})

    vk_binding, vk_paths = activate_vulkan_compat()
    if str(ROBO_ROOT) not in sys.path:
        sys.path.insert(0, str(ROBO_ROOT))
    gcfg = importlib.import_module("env.global_configs")
    gcfg.ASSETS_PATH = str(ASSET_ROOT.resolve())
    gcfg.ROBOTS_PATH = str((ASSET_ROOT / "Robots").resolve())
    gcfg.OBJECTS_PATH = str((ASSET_ROOT / "Object/RoboDojo").resolve())

    from isaaclab.app import AppLauncher

    exp_file = ROBO_ROOT / "third_party/IsaacLab/apps/isaaclab.python.kit"
    startup_log = rt_dir / "kit-startup.log"
    kit_args = (
        f"--/renderer/activeGpu=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/maxGpuCount=1 "
        f"--/renderer/activeCudaGpus=0 --/renderer/useCudaDeviceOrder=true "
        f"--/crashreporter/url= --/crashreporter/enabled=true --/crashreporter/preserveDump=true "
        f"--/privacy/performance=false --/privacy/usage=false --/privacy/personalization=false "
        f"--/telemetry/enableAnonymousData=false --/app/uploadDumpsOnStartup=false "
        f"--/structuredLog/privacySettingsFile={privacy_file} --/log/file={startup_log} --portable-root {rt_dir / 'kit'}"
    )
    with _ipc_lock(KIT_LOCK_PATH):
        launcher = AppLauncher(headless=True, enable_cameras=True, fast_shutdown=True, device=cfg.physics_device, experience=str(exp_file), kit_args=kit_args)
        app = launcher.app
    _LIVE_KIT_REFS.append((launcher, app))
    raw = RawContacts(run_dir, cfg.physics_device)
    try:
        return _init_live_session(cfg=cfg, run_dir=run_dir, db=db, app=app, rt_dir=rt_dir,
                                  privacy_file=privacy_file, vk_binding=vk_binding, vk_paths=vk_paths, raw=raw)
    except BaseException:
        raw.close()
        raise


def _startup_settle(cfg: RunConfig, env: Any, db: RunDB) -> dict[str, Any]:
    if cfg.direct_start:
        # TaskEnv.reset and apply_saved_poses already loaded the scene and sensors.
        # The optional stability loop belongs to upstream EvalEnv, which we do not use.
        diag = {
            "status": "skipped", "policy": "direct", "passed": None, "steps": 0,
            "native_layout_stability": "skipped",
            "source_physics_step": int(env.sim.sim.current_time_step_index),
        }
        db.set_meta("settle_diagnostic", diag)
        return diag
    return run_settle_precheck(env, steps=500, task=cfg.task, eval_seed=cfg.eval_seed,
                               layout_id=cfg.layout_id, db=db)


def _init_live_session(
    *, cfg: RunConfig, run_dir: Path, db: RunDB, app: Any, rt_dir: Path, raw: RawContacts,
    privacy_file: Path, vk_binding: dict[str, Any], vk_paths: Mapping[str, Path],
) -> tuple[RobotBackend, SimInspector, dict[str, Any]]:
    if str(vk_paths["layer"]) not in Path("/proc/self/maps").read_text(encoding="utf-8"):
        raise RuntimeError("Isaac Sim launched without verified Vulkan profiles layer")

    import carb.settings
    import omni.structuredlog

    settings = carb.settings.get_settings()
    settings.set_string("/structuredLog/privacySettingsFile", str(privacy_file))
    omni.structuredlog.IStructuredLogSettings().load_privacy_settings()
    for cat in ("performance", "personalization", "usage"):
        settings.set_bool(f"/privacy/{cat}", False)
    # Silence PhysX warning floods (e.g. fasten_screws 20.25 GiB warning spam).
    settings.set_string("/log/channels/omni.physx.plugin/level", "Error")
    settings.set_string("/log/level", "Error")
    settings.set_bool("/log/flushStandardStreamOutput", False)
    settings.set_bool("/app/hangDetector/enabled", False)
    settings.set_bool("/physics/disableContactProcessing", False)
    settings.set_bool("/isaaclab/render/rtx_sensors", True)

    _install_curobo_stub()
    from omegaconf import OmegaConf
    from utils.pipeline_utils import process_config, process_randomization

    eval_cfg = OmegaConf.load(ROBO_ROOT / "env_cfg/arx_x5.yml")
    eval_cfg.update({"task_name": cfg.task, "seed": cfg.eval_seed, "num_envs": 1})
    composed = OmegaConf.create({k: OmegaConf.load(ROBO_ROOT / f"env_cfg/{k}/{eval_cfg.config[k]}.yml") for k in ("sim", "scene", "robot", "camera")})
    composed.task_env = OmegaConf.load(ROBO_ROOT / f"task/RoboDojo/config/{cfg.task}.yml")
    composed.eval_cfg = eval_cfg
    composed = process_randomization(composed)
    composed, _ = process_config(composed, task_name=cfg.task)
    composed.sim.scene.num_envs = 1
    from .cuda_joint_limits import install_cuda_joint_limits
    install_cuda_joint_limits(cfg.physics_device)
    composed.sim.device = cfg.physics_device
    composed.sim.seed = [0]
    composed.camera.default_frequency = 25
    composed.eval_cfg.observation.vision.update({"depth": cfg.depth_enabled, "approximate_depth": False, "intrinsic_matrix": True, "extrinsic_matrix": True})
    for _, cam_src in CAMERAS:
        if cfg.depth_enabled:
            composed.camera.annotator[cam_src].distance_to_image_plane_capture = {"type": "distance_to_image_plane", "device": "cpu"}
    if cfg.robot == "b601":
        _register_b601_robot(composed)

    task_cls = getattr(importlib.import_module(f"task.RoboDojo.tasks.{cfg.task}"), cfg.task)
    extra_bases: list[type] = []
    if cfg.task == "organize_table":
        ot_src = (ROBO_ROOT / "task/RoboDojo/tasks/organize_table.py").read_bytes()
        if hashlib.sha256(ot_src).hexdigest() != ORGANIZE_TABLE_SHA256:
            raise RuntimeError("organize_table upstream file hash mismatch")
        extra_bases.append(type("_OrganizeTable4P", (), {"gen_instruction": lambda self, env_idx: [ORGANIZE_TABLE_4P_INSTRUCTION]}))

    class _ZoeticTaskMixin:
        def setup_sim_cfg(self, sim_cfg: Any) -> None:
            super().setup_sim_cfg(sim_cfg)
            self.sim_cfg.wait_for_textures = False

    task_cls = type("ZoeticRoboDojoTask", (_ZoeticTaskMixin, *extra_bases, task_cls), {})
    env = task_cls(composed, app)
    from env.observation_manager.obs_manager import ObsManager
    from env.seed_manager.seed_manager import SeedManager

    env.eval_cfg = composed.eval_cfg
    env.task_name = cfg.task
    env.success, env.end_flag, env.take_action_cnt = [True], [False], [0]
    env.obs_manager = ObsManager(obs_config=deepcopy(composed.eval_cfg.observation), num_envs=1, dt=env.dt, task_name=cfg.task, description_cfg={"seen": 1}, seeds_per_env=env.env_seed_list)
    env.obs_manager.initialize(env)
    env.scene_manager.layout_manager.replay = True
    env.seed_manager = SeedManager(composed.eval_cfg); env.seed_manager.init_eval()
    patch_summary = install_asset_patches(env, config=cfg, run_dir=run_dir, db=db)

    # Contact reporting must be authored at spawn, before rigid/articulated bodies register with PhysX.
    explicit_targets = set(TASK_OBJECTS.get(cfg.task, ()))
    contact_roots: dict[str, str] = {}
    from pxr import PhysxSchema, Usd, UsdPhysics
    import omni.usd
    create_scene_object = env.scene_manager.create_scene_object

    def create_with_task_contact_report(env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
        obj = create_scene_object(env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)
        if obj is None or str(prim_path).startswith("/World/envs/env_0/robot"):
            return obj
        name = inst_cfg.get("label")
        phys_type = str((inst_cfg.get("physics") or {}).get("type") or "").lower()
        valid_name = isinstance(name, str) and bool(name) and not name.startswith("_")
        if valid_name and (name in explicit_targets or phys_type in ("rigid", "dynamic", "articulation")):
            root = omni.usd.get_context().get_stage().GetPrimAtPath(str(prim_path))
            if root and root.IsValid():
                applied = False
                if phys_type in ("rigid", "dynamic") or root.HasAPI(UsdPhysics.RigidBodyAPI):
                    api = PhysxSchema.PhysxContactReportAPI.Apply(root)
                    api.CreateThresholdAttr().Set(0.)
                    applied = True
                for child in Usd.PrimRange(root):
                    if child.HasAPI(UsdPhysics.RigidBodyAPI):
                        api = PhysxSchema.PhysxContactReportAPI.Apply(child)
                        api.CreateThresholdAttr().Set(0.)
                        applied = True
                if applied:
                    contact_roots[name] = str(prim_path)
        return obj

    env.scene_manager.create_scene_object = create_with_task_contact_report

    env.scene_manager.layout_manager.set_saved_layout(0, env.seed_manager.get_seed_scene_info(cfg.layout_id))
    if not cfg.direct_start and cfg.task == "pour_liquid_into_cup":
        from .fluid_readback import instrument_native_settle
        instrument_native_settle(env, run_dir)
    env.reset(seed=[cfg.layout_id])
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()
    if cfg.physics_device.startswith("cuda"):
        from .cuda_joint_limits import HostLayoutPoses
        parser = env.reward_manager.func_parser
        parser.layout_manager = HostLayoutPoses(parser.layout_manager)
    env.reward_manager.init_state()
    if not cfg.egg_events_only:
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
    env._original_step_lim = int(env.step_lim)
    if cfg.task_time_limit_ticks is not None:
        env.step_lim = int(cfg.task_time_limit_ticks)
    if not cfg.direct_start and cfg.task == "play_tic_tac_toe":
        _check_tic_tac_toe_opponent(env)

    # Set up camera clock annotators, single-env readback, texture wait, and in-memory wrist mount sync.
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, PhysicsSchemaTools, UsdGeom
    import usdrt

    stage = omni.usd.get_context().get_stage()
    robots: dict[str, Any] = {}
    for r in env.robot_manager.robot_list:
        if r.type != "target":
            continue
        arm_key = r.arm_name.split("_")[0]
        if arm_key == "arm":
            arm_key = "left" if float(r.default_root_pos[0]) < 0.0 else "right"
        robots[arm_key] = r
    fmt_map = {"rgb": ("rgba", 4, np.dtype("uint8")), "rgba": ("rgba", 4, np.dtype("uint8")),
               "depth": ("distance_to_image_plane", 1, np.dtype("float32")), "distance_to_image_plane": ("distance_to_image_plane", 1, np.dtype("float32"))}
    for view in env.capture_manager.tiled_cameras:
        for attr, reg_name in (("_zoetic_sim_time", "IsaacReadSimulationTime"), ("_zoetic_ref_time", "ReferenceTime"), ("_zoetic_cam_params", "CameraParams")):
            ann = rep.AnnotatorRegistry.get_annotator(reg_name)
            ann.attach([view._render_product_path])
            setattr(view, attr, ann)
        def _single_get_data(self_view: Any, annotator_type: str, *, tiled: bool = False, out: Any = None) -> tuple[np.ndarray, dict[str, Any]]:
            name, ch, dt = fmt_map[annotator_type]
            w, h = map(int, self_view.camera_resolution)
            raw = self_view._annotators[name].get_data(device="cpu")
            buf, info = (raw["data"], raw.get("info", {})) if isinstance(raw, dict) else (raw, {})
            vals = np.asarray(buf.numpy() if hasattr(buf, "numpy") else buf, dtype=dt)
            return vals.reshape(1, h, w, ch).copy(), info
        view.get_data = types.MethodType(_single_get_data, view)

    t0 = time.monotonic()
    for _ in range(1800):
        env.render()
        if not SimulationManager.assets_loading():
            break
        if time.monotonic() - t0 > 180.0:
            raise TimeoutError("Timed out waiting for headless render assets")

    rigs = []
    if cfg.robot == "b601":
        for arm, robot in robots.items():
            cam = env.camera_manager.cameras[0][env.camera_manager.camera_names[0].index(f"cam_{arm}_wrist")]
            rig = stage.GetPrimAtPath(cam.prim_path).GetParent()
            xf = UsdGeom.Xformable(rig)
            ops = {o.GetOpType(): o for o in xf.GetOrderedXformOps()}
            tr = ops.get(UsdGeom.XformOp.TypeTranslate) or xf.AddTranslateOp()
            ori = ops.get(UsdGeom.XformOp.TypeOrient) or xf.AddOrientOp()
            sc = ops.get(UsdGeom.XformOp.TypeScale) or xf.AddScaleOp()
            sc.Set(Gf.Vec3d(1, 1, 1)); xf.SetXformOpOrder([tr, ori, sc], resetXformStack=True)
            rigs.append((robot, cam, rig, tr, ori))

    def _sync_wrists() -> None:
        for robot, cam, rig, tr, ori in rigs:
            val = _to_np(env.robot_manager.get_real_endpose(robot, env_idx_list=[0], is_relative=False)[0]).reshape(7)
            world = np.eye(4)
            world[:3, :3] = Rotation.from_quat([val[4], val[5], val[6], val[3]]).as_matrix() @ MOUNT_ROT_MAT
            world[:3, 3] = val[:3] + Rotation.from_quat([val[4], val[5], val[6], val[3]]).as_matrix() @ MOUNT_POS_M
            q = Rotation.from_matrix(world[:3, :3]).as_quat()
            tr.Set(Gf.Vec3d(*world[:3, 3]))
            qcls = Gf.Quatf if ori.GetAttr().GetTypeName() == "quatf" else Gf.Quatd
            ori.Set(qcls(float(q[3]), *map(float, q[:3])))
            hier = cam._prim_view._get_fabric_hierarchy()
            hier.update_world_xforms()
            mat = usdrt.Gf.Matrix4d(*map(float, world.T.flatten()))
            hier.set_world_xform(usdrt.Sdf.Path(str(rig.GetPath())), mat)
            hier.set_world_xform(usdrt.Sdf.Path(cam.prim_path), mat)
            hier.update_world_xforms()

    _sync_wrists()

    lm = env.scene_manager.layout_manager
    obj_labels = [lbl for lbl in lm.get_labels_by_prefix(0, "") if not lbl.startswith("_")]
    records = {r["label"]: r for group in lm.object_records_by_type.values()
               for r in group.layout_records_by_env[0]
               if isinstance(r.get("label"), str) and r.get("label") and not r["label"].startswith("_")}
    targets, dynamic_targets, paths = discover_task_actors(
        cfg.task, records, getattr(lm, "instance_type_by_env", [{}])[0],
    )
    arm_paths = {arm: f"/World/envs/env_0/robot{env.robot_manager.robot_list.index(r)}" for arm, r in robots.items()}
    tracker = TaskContacts(cfg.task, paths, arm_paths, targets=targets, dynamic_targets=dynamic_targets)
    # Isaac Lab resets this switch while constructing SimulationContext; read it back after reset.
    setting_key = "/physics/disableContactProcessing"
    prior_disabled = settings.get_as_bool(setting_key)
    settings.set_bool(setting_key, False)
    contact_processing_enabled = not settings.get_as_bool(setting_key)
    if not contact_processing_enabled:
        raise RuntimeError(f"PhysX contact processing remained disabled after reset: {setting_key}")
    direct = TaskContacts(cfg.task, paths, arm_paths, targets=targets, dynamic_targets=dynamic_targets)
    counts = {"callback_headers":0, "direct_headers":0, "direct_steps":0, "direct_missing_steps":0}
    direct_error = None
    callback_setup_error = None
    contact_peak = [0.0]
    interface = None
    action_phase = 0

    path_cache: dict[int, str] = {}
    actor_cache: dict[int, tuple[str, bool, bool]] = {}
    tracked_roots = (*paths.values(), *arm_paths.values())

    def native_path(identifier):
        key = int(identifier)
        found = path_cache.get(key)
        if found is None:
            found = str(PhysicsSchemaTools.intToSdfPath(key))
            if len(path_cache) < 8192:
                path_cache[key] = found
        return found

    def actor_meta(identifier):
        key = int(identifier)
        found = actor_cache.get(key)
        if found is None:
            p = native_path(key)
            rel = any(p == root or p.startswith(root + "/") for root in tracked_roots)
            rob = "/robot" in p
            found = (p, rel, rob)
            if len(actor_cache) < 8192:
                actor_cache[key] = found
        return found

    # Carb's documented pickle state is a detached (x, y, z) float tuple.
    # Sequence iteration otherwise crosses the native boundary for each component.
    native_type = carb.Float3
    vec_state = native_type.__getstate__

    def copy_vector(value):
        return vec_state(value) if type(value) is native_type else tuple(value)

    def capture(headers, data, *, source_step=None, delivery_step=None, friction=None):
        channel = "direct" if source_step is not None else "callback"
        omit_cb_headers = channel == "callback" and interface is not None
        record = {"channel": channel, "source_step": source_step, "delivery_step": delivery_step,
                  "read_step": int(env.sim.sim.current_time_step_index), "action_phase": action_phase,
                  "native_header_count": len(headers), "headers": [], "available": True, "missing_reason": None}
        if omit_cb_headers:
            record["headers_omitted_for_direct"] = True
        try:
            started = time.perf_counter()
            data_len = len(data)
            record["native_point_count"] = data_len
            filtered_headers = filtered_points = spec_headers = spec_points = retained_count = 0
            retained = []
            detach_elapsed = 0.0
            agg_elapsed = 0.0
            for h in headers:
                p0, rel0, rob0 = actor_meta(h.actor0)
                p1, rel1, rob1 = actor_meta(h.actor1)
                count = int(h.num_contact_data)
                if not (rel0 or rel1):
                    filtered_headers += 1
                    filtered_points += count
                    continue
                t0 = time.perf_counter()
                start = int(h.contact_data_offset)
                if start < 0 or count < 0 or start + count > data_len:
                    raise ValueError("invalid contact-data interval")
                has_robot = rob0 or rob1
                h_type = str(getattr(h, "type", "unknown"))
                anchor_cnt = getattr(h, "num_friction_anchors_data", None)
                spec_ok = (not has_robot) and ("PERSIST" in h_type.upper()) and not anchor_cnt and count > 0
                pre_points = []
                for i in range(start, start + count):
                    pt = data[i]
                    imp_raw = pt.impulse
                    imp = vec_state(imp_raw) if type(imp_raw) is native_type else tuple(imp_raw)
                    raw_sep = getattr(pt, "separation", None)
                    sep = float(raw_sep) if raw_sep is not None else None
                    pre_points.append((imp, sep))
                    if spec_ok and not (
                        sep is not None and math.isfinite(sep) and sep > 0.0015
                        and imp[0] == 0.0 and imp[1] == 0.0 and imp[2] == 0.0
                    ):
                        spec_ok = False
                t1 = time.perf_counter()
                detach_elapsed += t1 - t0
                actors = (p0, p1)
                if channel == "direct":
                    direct.collect_points(pre_points, actors, None, source_step)
                else:
                    peak = tracker.collect_points(pre_points, actors, delivery_step, robot_peak=has_robot)
                    contact_peak[0] = max(contact_peak[0], peak / PHYSICS_STEP_S)
                t2 = time.perf_counter()
                agg_elapsed += t2 - t1
                if spec_ok:
                    spec_headers += 1
                    spec_points += count
                else:
                    retained_count += 1
                    if not omit_cb_headers:
                        copied = native_header(
                            h, data, native_path, friction,
                            copy_vector=copy_vector, compact_zero_impulse=True, pre_points=pre_points,
                        )
                        detach_elapsed += time.perf_counter() - t2
                        retained.append(copied)
            record["filtered_header_count"] = filtered_headers
            record["filtered_point_count"] = filtered_points
            record["speculative_header_count"] = spec_headers
            record["speculative_point_count"] = spec_points
            record["retained_header_count"] = retained_count
            record["headers"] = retained
            raw.timings["detach_native_s"] += detach_elapsed
            raw.timings["aggregate_s"] += agg_elapsed
            if channel == "direct" and source_step != int(env.sim.sim.current_time_step_index):
                raise ValueError("physics clock advanced during raw native copy")
            if not verified_native_read(cfg.physics_device, len(headers)):
                record.update(available=False, missing_reason="empty_native_read_on_cuda_unverified")
            if record["available"]:
                (direct if channel == "direct" else tracker).observed = True
        except Exception as exc:
            record.update(available=False, missing_reason=repr(exc))
            raise
        finally:
            raw.append(record)
        return record

    try:
        from omni.physx import get_physx_simulation_interface
        interface = get_physx_simulation_interface()

        def _on_contacts(headers: Any, data: Any) -> None:
            try:
                counts["callback_headers"] += len(headers)
                capture(headers, data, delivery_step=int(env.sim.sim.current_time_step_index))
            except Exception as exc:
                tracker.error = repr(exc)
        tracker.subscription = interface.subscribe_contact_report_events(_on_contacts)
    except Exception as exc:
        callback_setup_error = repr(exc)

    orientation_keys = [f"{label}__q{k}" for label in targets for k in "wxyz"]
    tcp_keys = [f"{arm}_tcp_{k}" for arm in ARMS for k in "xyz"]
    callback_cols = ["callback_"+c for c in tracker.columns]
    extra_columns = ["action_phase", *orientation_keys, *tcp_keys, *tracker.columns,
                     "direct_buffer_available", *callback_cols]
    if cfg.egg_events_only:
        extra_columns.extend(arm + "_mean_opening" for arm in ARMS)
    from .task_instruments import TASKS, TRAVEL_COLUMNS, ButtonTravel, capture_scene as capture_task_scene
    buttons = ButtonTravel(lm) if cfg.task == "press_by_number" else None
    if buttons is not None:
        extra_columns.extend(TRAVEL_COLUMNS)
    ring = PhysicsRingBuffer(db, obj_labels, extra_columns=extra_columns)
    egg_recorder = None
    if cfg.egg_events_only:
        from .egg_event_archive import prepare
        records = [r for g in lm.object_records_by_type.values() for r in g.layout_records_by_env[0]]
        prepare(run_dir, stage, records)
    elif cfg.task == 'fill_egg_holder':
        from .egg_physics import EggRecorder
        egg_recorder = EggRecorder(run_dir, stage, SimulationManager.get_physics_sim_view(),
                                   [r for g in lm.object_records_by_type.values() for r in g.layout_records_by_env[0]],
                                   cfg.physics_device,cfg.robot,cfg.egg_noise_calibration)
    orig_sim_step = env.sim_step
    action_phase = 0

    def _instrumented_sim_step(*, render: bool = True) -> Any:
        nonlocal direct_error
        contact_peak[0] = 0.
        before_step = int(env.sim.sim.current_time_step_index)
        tracker.reset()
        direct.reset()
        try:
            res = orig_sim_step(render=render)
        except BaseException as exc:
            raw.append({"channel":"direct", "source_step":None, "delivery_step":None,
                        "previous_step":before_step, "read_step":int(env.sim.sim.current_time_step_index),
                        "action_phase":action_phase, "available":False, "headers":[],
                        "missing_reason":f"native step interrupted: {type(exc).__name__}"})
            raise
        step_idx = int(env.sim.sim.current_time_step_index)
        direct_ok = False
        attempted_capture = False
        try:
            if interface is None or step_idx != before_step + 1:
                raise ValueError("single-step contact buffer unavailable")
            headers, data, *anchors = interface.get_contact_report()
            if int(env.sim.sim.current_time_step_index) != step_idx:
                raise ValueError("clock changed during contact buffer read")
            counts["direct_headers"] += len(headers)
            attempted_capture = True
            report = capture(headers, data, source_step=step_idx, friction=anchors[0] if anchors else None)
            if not report["available"]:
                raise ValueError(report["missing_reason"])
            direct.subscription = True
            direct_ok = True
            counts["direct_steps"] += 1
        except Exception as exc:
            direct_error = repr(exc)
            counts["direct_missing_steps"] += 1
            if not attempted_capture:
                raw.append({"channel":"direct", "source_step":None, "delivery_step":None,
                            "read_step":step_idx, "previous_step":before_step, "action_phase":action_phase,
                            "available":False, "missing_reason":direct_error, "headers":[]})
        opens, tcp, mean_openings = [], [], []
        for arm in ARMS:
            try:
                robot = robots[arm]
                fingers = _to_np(env.robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[0]).reshape(-1)
                finger_openings = [_gripper_norm(robot, float(val)) for val in fingers[:2]]
                opens.append(min(finger_openings))
                if cfg.egg_events_only:
                    mean_openings.append(float(np.mean(finger_openings)) if len(finger_openings) == 2 else np.nan)
            except Exception:
                opens.append(np.nan)
                mean_openings.append(np.nan)
            try:
                # Both TCPs and object roots are measured relative to the environment origin.
                pt = _to_np(env.robot_manager.get_real_endpose(robots[arm], env_idx_list=[0], is_relative=True)[0]).reshape(7)[:3]
                tcp.extend(pt)
            except Exception:
                tcp.extend([np.nan]*3)
        callback_ok = tracker.subscription is not None and not tracker.error and tracker.observed
        if not callback_ok:
            tracker.error = tracker.error or callback_setup_error or "no_verified_callback_delivery_this_step"
            raw.append(dict(channel="callback_coverage", source_step=None, delivery_step=None,
                            read_step=step_idx, available=False, action_phase=action_phase,
                            missing_reason=tracker.error, headers=[]))
        row = [float(step_idx), step_idx * PHYSICS_STEP_S, *opens, contact_peak[0] if callback_ok else np.nan]
        quaternions = {}
        for lbl in obj_labels:
            try:
                pos, quat = lm.get_instance_pose(0,label=lbl)
                p = _to_np(pos).reshape(3)
                quaternions[lbl] = _to_np(quat).reshape(4)
                row.extend(p)
            except Exception:
                row.extend([np.nan]*3)
        row.append(action_phase)
        for lbl in targets:
            row.extend(quaternions.get(lbl,[np.nan]*4))
        callback_values = tracker.values()
        measured = direct.values() if direct_ok else callback_values
        # Primary delivery clocks are actual callback stamps, independent of the direct read.
        if direct_ok:
            measured[:2] = callback_values[:2]
        ring.append([*row,*tcp,*measured,float(direct_ok),*callback_values, *(mean_openings if cfg.egg_events_only else []),
                     *(buttons.columns() if buttons is not None else [])])
        if egg_recorder is not None:
            egg_recorder.sample(step_idx, action_phase, lambda: int(env.sim.sim.current_time_step_index))
        return res

    env.sim_step = _instrumented_sim_step

    settle_diag = _startup_settle(cfg, env, db)
    if cfg.mode == "acceptance" and startup_contact_fixture(cfg.task, cfg.eval_seed, cfg.layout_id, cfg.robot, cfg.physics_device):
        db.set_meta("task_contact_precheck", check_startup_contacts(*ring.tail()))
    action_phase = 1
    if cfg.task == "pour_liquid_into_cup":
        from .fluid_readback import capture as capture_fluid
        capture_fluid(env, run_dir, "initial")
    if cfg.mode == "acceptance" and settle_diag["passed"] is not True:
        raise RuntimeError(f"Settle precheck unverified for {(cfg.task, cfg.eval_seed, cfg.layout_id)}: "
                           f"unstable={settle_diag['unstable_labels']}, missing={settle_diag['missing_pose_samples']}")

    if cfg.task in TASKS:
        from .egg_geometry import _fixed_basket, visible_mesh
        capture_task_scene(run_dir, env, cfg.task, lambda: int(env.sim.sim.current_time_step_index),
                           stage, visible_mesh, _fixed_basket, robots, buttons=buttons)
    res_map = {cam: tuple(map(int, env.capture_manager.tiled_cameras[env.camera_manager.camera_names[0].index(src)].camera_resolution)) for cam, src in CAMERAS}
    video = VideoPipeManager(run_dir / "videos", res_map) if cfg.record_video else None
    def offline_recording():
        db.set_meta("task_contact_recording", {
            "processing_disabled_before_setup":prior_disabled, "processing_enabled_after_setup":contact_processing_enabled,
            "registered_at_spawn":contact_roots, "task_actor_paths":paths, "arm_actor_paths":arm_paths,
            **counts, "callback_setup_error":callback_setup_error, "last_callback_step_error":tracker.error, "callback_error":tracker.error, "direct_read_error":direct_error,
            "raw_archive":"private-native-contacts/contacts.jsonl.gz", "raw_index":"private-native-contacts/members.jsonl",
            "sampling":"250 Hz; native post-single-step buffer and callback aggregates recorded separately",
        })
        return ring.recorded()
    evaluator = None if cfg.egg_events_only else FourWayEvaluator(env, original_tick_limit=env._original_step_lim, ring_tail_fn=offline_recording)
    from . import common_adapter
    if cfg.task in common_adapter.policy.TASKS:
        def common_evidence(rows, columns, meshes):
            return common_adapter.record(run_dir, cfg.task, rows, columns, meshes, paths, arm_paths, raw)
        evaluator.common_evidence = common_evidence
    backend = SimRobodojoBackend(
        config=cfg, env=env, app=app, run_dir=run_dir, db=db, robots=robots,
        ring=ring, video=video, sync_wrist_fn=_sync_wrists, sim_step_contact_peak=contact_peak, lock_handle=KIT_LOCK_PATH,
    )
    backend._raw_contacts = raw
    backend._egg_recorder = egg_recorder
    if egg_recorder is not None:
        def evaluate_eggs():
            raw.flush()
            return egg_recorder.evaluate()
        evaluator.egg_evidence = evaluate_eggs
    if video is not None:
        _sync_wrists()
        env.render()
        video.cache_still_frames(backend._read_raw_camera_rgb(), source_sim_s=backend.clock()["sim_seconds"])
    inspector = RobodojoSimInspector(env=env, config=cfg, evaluator=evaluator, backend=backend)
    meta = {
        "vulkan": vk_binding, "asset_patches": patch_summary, "settle_diagnostic": settle_diag,
        "original_step_lim": env._original_step_lim, "task_instruction": backend.task_instruction(),
    }
    db.set_meta("sim_startup", meta)
    return backend, inspector, meta
