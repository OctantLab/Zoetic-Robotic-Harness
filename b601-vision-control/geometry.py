"""ORA-style RGB-D geometry behind the existing approved sensor boundary.

Adapted interface/math from hao-ai-lab/ORA (Apache-2.0; see THIRD_PARTY.txt).
No ORA backend, simulator transform, environment model or object identifier is
imported. All output frames are explicitly camera optical or robot base_link.
"""
from __future__ import annotations

import hashlib
import math
import re
import numpy as np
from PIL import Image, ImageDraw
from audit import canonical


CAMERAS = ("fixed", "wrist")
OPTICAL = "x_right_y_down_z_forward"


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def finite(value, shape, label):
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Invalid " + label) from None
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise ValueError("Invalid " + label)
    return a


def rigid(value):
    t = finite(value, (4, 4), "rigid transform")
    r = t[:3, :3]
    if (not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0)
            or not math.isclose(float(np.linalg.det(r)), 1., abs_tol=1e-6)):
        raise ValueError("Transform must be proper SE(3), in metres")
    return t


def transform_points(t, points):
    return np.asarray(points) @ t[:3, :3].T + t[:3, 3]


def robot_pose(robot, q, link="gripper_end"):
    """URDF convention: T_parent_child = origin * joint_motion. Self FK only."""
    q = finite(q, (len(robot["joint_order"]),), "joint feedback")
    positions = dict(zip(robot["joint_order"], q))
    poses = {"base_link": np.eye(4)}
    pending = list(robot["joints"])
    while pending:
        progressed = False
        for joint in pending[:]:
            if joint["parent"] not in poses:
                continue
            roll, pitch, yaw = joint["origin"]["rpy"]
            cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                                     math.sin(pitch), math.cos(yaw), math.sin(yaw))
            origin = np.eye(4)
            origin[:3, :3] = [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                              [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                              [-sp, cp*sr, cp*cr]]
            origin[:3, 3] = joint["origin"]["xyz"]
            motion = np.eye(4)
            if joint["type"] != "fixed":
                axis = finite(joint["axis"], (3,), "joint axis")
                if np.linalg.norm(axis) < 1e-9:
                    raise ValueError("Zero robot joint axis")
                axis = axis / np.linalg.norm(axis)
                theta = positions[joint["name"]]
                if joint["type"] in ("revolute", "continuous"):
                    x, y, z = axis
                    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                    motion[:3, :3] = np.eye(3) + math.sin(theta)*skew + (1-math.cos(theta))*(skew@skew)
                elif joint["type"] == "prismatic":
                    motion[:3, 3] = axis * theta
                else:
                    raise ValueError("Unsupported self joint type")
            poses[joint["child"]] = poses[joint["parent"]] @ origin @ motion
            pending.remove(joint)
            progressed = True
        if not progressed:
            raise ValueError("Disconnected robot self kinematics")
    if link not in poses:
        raise ValueError("Unknown robot link")
    return poses[link]


def backproject(uv, z, k):
    uv = np.asarray(uv, dtype=float)
    z = np.asarray(z, dtype=float)
    return np.stack(((uv[..., 0]-k["cx"])*z/k["fx"],
                     (uv[..., 1]-k["cy"])*z/k["fy"], z), axis=-1)


def region_mask(region, shape):
    """Source-resolution box [x0,y0,x1,y1] or pixel polygon; no file paths."""
    h, w = shape
    if isinstance(region, list) and len(region) == 4 and all(type(v) is int for v in region):
        x0, y0, x1, y1 = region
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Region outside camera image")
        mask = np.zeros(shape, bool)
        mask[y0:y1, x0:x1] = True
        return mask
    if not isinstance(region, list) or not 3 <= len(region) <= 64:
        raise ValueError("Region must be a pixel box or polygon (3..64 vertices)")
    polygon = finite(region, (len(region), 2), "region polygon")
    if np.any(polygon < 0) or np.any(polygon[:, 0] > w-1) or np.any(polygon[:, 1] > h-1):
        raise ValueError("Polygon outside camera image")
    im = Image.new("1", (w, h))
    ImageDraw.Draw(im).polygon([tuple(p) for p in polygon], fill=1)
    mask = np.array(im, dtype=bool)
    if mask.sum() < 3:
        raise ValueError("Empty region polygon")
    return mask


def depth_stats(values):
    values = np.asarray(values)
    good = values[np.isfinite(values) & (values > 0)]
    result = {"valid_count": int(good.size), "pixel_count": int(values.size),
              "valid_fraction": float(good.size / max(1, values.size))}
    if good.size:
        median = float(np.median(good))
        result.update(depth_median_m=median, depth_min_m=float(good.min()),
                      depth_max_m=float(good.max()), depth_mad_m=float(np.median(abs(good-median))),
                      depth_p10_p90_m=np.quantile(good, [.1, .9]).tolist())
    return result


def point_measurement(depth, k, point, window_px=2):
    uv = finite(point, (2,), "source pixel")
    h, w = depth.shape
    if not (0 <= uv[0] <= w-1 and 0 <= uv[1] <= h-1):
        raise ValueError("Pixel outside camera image")
    if type(window_px) is not int or not 0 <= window_px <= 15:
        raise ValueError("window_px must be an integer in [0,15]")
    u, v = np.rint(uv).astype(int)
    patch = depth[max(0, v-window_px):min(h, v+window_px+1),
                  max(0, u-window_px):min(w, u+window_px+1)]
    stats = depth_stats(patch)
    result = {"pixel_uv": uv.tolist(), "window_px": window_px, "quality": stats,
              "camera_xyz_m": None, "base_xyz_m": None, "valid": bool(stats["valid_count"])}
    if not result["valid"]:
        result["status"] = "no_valid_depth"
        return result
    z = stats["depth_median_m"]
    xyz = backproject(uv, z, k)
    spread = stats["depth_p10_p90_m"][1] - stats["depth_p10_p90_m"][0]
    mixed = spread > max(.01, .02*z)
    center_valid = bool(np.isfinite(depth[v, u]) and depth[v, u] > 0)
    result.update(camera_xyz_m=xyz.tolist(), status="mixed_depth" if mixed else "measured",
                  center_depth_valid=center_valid, interpolated=not center_valid,
                  spread_and_pixel_uncertainty_m=float(
                      1.4826*stats["depth_mad_m"]*np.linalg.norm(xyz/z)
                      + .5*z*math.hypot(1/k["fx"], 1/k["fy"])))
    return result


def fit_plane(points, tolerance_m=.006):
    """Robust observed surface, never a modeled platform. Deterministic RANSAC."""
    points = np.asarray(points, dtype=float)
    if len(points) < 25:
        return None
    points = points[np.linspace(0, len(points)-1, min(len(points), 2048)).astype(int)]
    rng = np.random.default_rng(0)  # numerical sampling only, not a simulation seed
    best = np.zeros(len(points), bool)
    for _ in range(64):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        inliers = abs((points-a)@normal) <= tolerance_m
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 25:
        return None
    center = points[best].mean(axis=0)
    _, singular, vh = np.linalg.svd(points[best]-center, full_matrices=False)
    if singular[1] < .001 or singular[1]/max(singular[0], 1e-12) < .01:
        return None
    n = vh[-1]
    if n @ center > 0:
        n = -n
    residuals = abs((points-center)@n)
    inliers = residuals <= tolerance_m
    return {"normal": n.tolist(), "offset_m": float(-n@center),
            "centroid_m": center.tolist(), "inlier_fraction": float(inliers.mean()),
            "sample_count": int(len(points)),
            "inlier_rmse_m": float(np.sqrt(np.mean(residuals[inliers]**2))),
            "all_points_p95_residual_m": float(np.quantile(residuals, .95)),
            "tolerance_m": tolerance_m}


class Calibration:
    """Read-only, explicitly supplied independent calibration; not an LLM setter."""
    def __init__(self, document, robot):
        self.robot = robot
        self.document = document
        self.hash = digest(document) if document is not None else None
        self.cameras = {}
        if document is None:
            return
        expected = {"schema_version", "source", "robot_model_sha256", "cameras"}
        if not isinstance(document, dict) or set(document) != expected:
            raise ValueError("Invalid independent calibration schema")
        if (document["schema_version"] != 1
                or document["source"] != "independent_rgbd_robot_correspondences"
                or document["robot_model_sha256"] != digest(robot)):
            raise ValueError("Unapproved calibration provenance or robot model mismatch")
        cameras = document["cameras"]
        if not isinstance(cameras, dict) or not cameras or set(cameras)-set(CAMERAS):
            raise ValueError("Calibration only permits fixed and wrist")
        for name, item in cameras.items():
            if set(item) != {"version", "parent_frame", "T_parent_camera", "intrinsics",
                             "optical_frame", "depth_kind", "validation", "evidence_sha256"}:
                raise ValueError("Unapproved calibration fields")
            if (not isinstance(item["version"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", item["version"])
                    or not re.fullmatch(r"[a-f0-9]{64}", item["evidence_sha256"])
                    or item["parent_frame"] != ("base_link" if name == "fixed" else "gripper_end")
                    or item["optical_frame"] != OPTICAL or item["depth_kind"] != "optical_z_m"):
                raise ValueError("Invalid calibration frame/version/evidence")
            rigid(item["T_parent_camera"])
            validation = item["validation"]
            if set(validation) != {"fit_count", "holdout_count", "fit_rmse_m", "holdout_rmse_m", "max_error_m", "measurement_uncertainty_m"}:
                raise ValueError("Calibration needs independent held-out validation")
            if (type(validation["fit_count"]) is not int or validation["fit_count"] < 6
                    or type(validation["holdout_count"]) is not int or validation["holdout_count"] < 3):
                raise ValueError("Insufficient calibration evidence")
            vals = finite([validation[k] for k in ("fit_rmse_m", "holdout_rmse_m", "max_error_m", "measurement_uncertainty_m")], (4,), "calibration residuals")
            if np.any(vals < 0) or max(vals[:3]) > .01 or validation["max_error_m"] < max(vals[:2]):
                raise ValueError("Calibration residual exceeds 10 mm or is inconsistent")
            self.cameras[name] = item

    def resolve(self, camera, packet):
        item = self.cameras.get(camera)
        if item is None:
            return None, {"status": "unavailable", "base_coordinates_available": False}
        k = packet["cameras"][camera]["intrinsics"]
        if item["intrinsics"] != k:
            return None, {"status": "intrinsics_mismatch", "base_coordinates_available": False,
                          "calibration_sha256": self.hash}
        transform = rigid(item["T_parent_camera"])
        if camera == "wrist":
            transform = robot_pose(self.robot, packet["robot"]["joint_positions"]) @ transform
        return transform, {"status": "independently_calibrated", "base_coordinates_available": True,
                           "calibration_sha256": self.hash, "version": item["version"],
                           "parent_frame": item["parent_frame"], "validation": item["validation"],
                           "evidence_sha256": item["evidence_sha256"]}


class GeometryService:
    def __init__(self, sensors, robot, calibration=None):
        self.sensors = sensors
        self.calibration = Calibration(calibration, robot)
        self.recent = []

    def summary(self):
        return {"tools": ["geometry_query", "mark_point", "placement_query"],
                "cameras": list(CAMERAS), "unit": "m", "camera_frame": OPTICAL,
                "base_frame": "base_link", "calibrated_cameras": list(self.calibration.cameras),
                "calibration_sha256": self.calibration.hash,
                "depth_contract": "RGB-aligned, undistorted pinhole, optical_z_m; current sensor adapter",
                "recent_measurements": self.recent[-4:],
                "limitations": "Surface measurements, not object centers or grasp poses. Unknown depth is not free space. Calibration valid only while camera mounts remain unchanged."}

    def remember(self, result):
        # Called by Broker only AFTER durable tool_response recording succeeds.
        self.recent.append(result)
        self.recent = self.recent[-4:]

    def _source(self, camera, observation_id=None):
        if camera not in CAMERAS:
            raise ValueError("Only fixed and wrist RGB-D are permitted")
        if observation_id is None:
            value = self.sensors.read()
        else:
            if not isinstance(observation_id, str) or observation_id not in self.sensors.cache:
                raise ValueError("Observation expired or was never approved; observe again")
            value = self.sensors.cache[observation_id]
        if not self.sensors.switches[camera]["depth"] or "depth" not in value["arrays"][camera]:
            raise ValueError("Depth is disabled")
        packet = value["packet"]
        record = packet["cameras"][camera]
        transform, calibration = self.calibration.resolve(camera, packet)
        result = {"observation_id": packet["observation_id"], "timestamp_ns": record["timestamp_ns"],
                  "camera": camera, "camera_frame": OPTICAL, "base_frame": "base_link", "unit": "m",
                  "source": "approved_camera_depth_pixels_and_robot_self_feedback",
                  "depth_sha256": hashlib.sha256(value["files"][record["depth"]]).hexdigest(),
                  "rgb_sha256": hashlib.sha256(value["files"][record["rgb"]]).hexdigest() if record["rgb"] else None,
                  "intrinsics_sha256": digest(record["intrinsics"]),
                  "robot_feedback_sha256": digest(packet["robot"]), "calibration": calibration,
                  "uncertainty_note": "Depth spread/pixel quantization and calibration residuals are diagnostics, not certified bounds; transparent surfaces may return background depth."}
        depth=value["arrays"][camera]["depth"]
        if depth.shape == (960,1280):
            depth=depth.copy();depth[904:,:]=np.nan
            result['excluded_overlay_rows']=[904,959]
        return depth, record["intrinsics"], transform, result

    @staticmethod
    def _base(point, transform, calibration):
        if point["camera_xyz_m"] is not None and transform is not None:
            point["base_xyz_m"] = transform_points(transform, point["camera_xyz_m"]).tolist()
            v = calibration["validation"]
            point["calibration_residual_plus_measurement_m"] = v["max_error_m"] + v["measurement_uncertainty_m"]
        return point

    def geometry_query(self, camera, *, points=None, region=None, base_points_m=None,
                       window_px=2, observation_id=None):
        if sum(v is not None for v in (points, region, base_points_m)) != 1:
            raise ValueError("Provide exactly one of points, region or base_points_m")
        depth, k, transform, result = self._source(camera, observation_id)
        if points is not None:
            if not isinstance(points, list) or not 1 <= len(points) <= 32:
                raise ValueError("points must contain 1..32 source pixels")
            result["points"] = [self._base(point_measurement(depth, k, p, window_px), transform,
                                           result["calibration"]) for p in points]
        elif region is not None:
            mask = region_mask(region, depth.shape)
            valid = mask & np.isfinite(depth) & (depth > 0)
            y, x = np.nonzero(valid)
            xyz = backproject(np.stack((x, y), axis=-1), depth[valid], k)
            region_result = {"quality": depth_stats(depth[mask]), "surface_centroid_camera_m": None,
                             "surface_centroid_base_m": None, "plane_camera": fit_plane(xyz)}
            if len(xyz):
                center = np.median(xyz, axis=0)
                region_result["surface_centroid_camera_m"] = center.tolist()
                region_result["surface_p10_p90_camera_m"] = np.quantile(xyz, [.1, .9], axis=0).tolist()
                if transform is not None:
                    region_result["surface_centroid_base_m"] = transform_points(transform, center).tolist()
                    if region_result["plane_camera"]:
                        p = region_result["plane_camera"]
                        n = transform[:3, :3] @ np.array(p["normal"])
                        c = transform_points(transform, p["centroid_m"])
                        region_result["plane_base"] = dict(p, normal=n.tolist(), offset_m=float(-n@c), centroid_m=c.tolist())
            result["region"] = region
            result["region_result"] = region_result
        else:
            if not isinstance(base_points_m, list) or not 1 <= len(base_points_m) <= 32:
                raise ValueError("base_points_m must contain 1..32 points")
            points_array = finite(base_points_m, (len(base_points_m), 3), "base points")
            if transform is None:
                result.update(status="calibration_required", base_points=[])
                return result
            result["base_points"] = []
            for source, xyz in zip(points_array, transform_points(np.linalg.inv(transform), points_array)):
                record = {"base_xyz_m": source.tolist(), "camera_xyz_m": xyz.tolist(),
                          "in_front": bool(xyz[2] > 1e-9), "in_frame": False}
                if record["in_front"]:
                    uv = [float(k["fx"]*xyz[0]/xyz[2]+k["cx"]), float(k["fy"]*xyz[1]/xyz[2]+k["cy"])]
                    record.update(pixel_uv=uv, in_frame=0 <= uv[0] <= depth.shape[1]-1 and 0 <= uv[1] <= depth.shape[0]-1)
                result["base_points"].append(record)
        return result

    def mark_point(self, camera, point, name, *, window_px=2, observation_id=None):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError("Point name must be 1..64 ASCII letters/digits/_/-")
        result = self.geometry_query(camera, points=[point], window_px=window_px, observation_id=observation_id)
        result.update(name=name, tracking="snapshot_only; remeasure after motion; not a persistent object ID")
        return result

    def placement_query(self, camera, support_region, candidate_regions, footprint_radius_m,
                        *, clearance_m=.005, observation_id=None):
        for name, value, lo, hi in (("footprint_radius_m", footprint_radius_m, .001, .2),
                                    ("clearance_m", clearance_m, 0, .1)):
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError("Invalid " + name)
        if not isinstance(candidate_regions, list) or not 1 <= len(candidate_regions) <= 8:
            raise ValueError("Provide 1..8 candidate pixel regions")
        depth, k, transform, result = self._source(camera, observation_id)
        support = region_mask(support_region, depth.shape)
        valid = np.isfinite(depth) & (depth > 0)
        yy, xx = np.indices(depth.shape)
        rays = backproject(np.stack((xx, yy), axis=-1), np.ones(depth.shape), k)
        support_xyz = rays[support & valid] * depth[support & valid, None]
        plane = fit_plane(support_xyz)
        quality = depth_stats(depth[support])
        result.update(support_quality=quality, plane_camera=plane, candidates=[],
                      evidence_only=True, note="Observed surface clearance only; no collision/placement success claim. Reobserve before release.")
        if plane is None or plane["inlier_fraction"] < .95 or quality["valid_fraction"] < .95:
            result["status"] = "support_uncertain"
            return result
        n = np.array(plane["normal"])
        denom = rays @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            plane_z = -plane["offset_m"] / denom
        plane_valid = np.isfinite(plane_z) & (plane_z > 0) & (abs(denom) > .1)
        plane_xyz = rays * plane_z[..., None]
        radius = footprint_radius_m + clearance_m
        # Measured signed distance to the candidate support plane; both protrusions
        # and holes/behind-plane returns are disqualifying, invalid depth is unknown.
        observed_residual = abs(depth * denom + plane["offset_m"])
        for region in candidate_regions:
            mask = region_mask(region, depth.shape)
            y, x = np.nonzero(mask)
            center_uv = np.array([float(np.mean(x)), float(np.mean(y))])
            u, v = np.rint(center_uv).astype(int)
            record = {"region": region, "center_pixel_uv": center_uv.tolist(), "status": "unknown",
                      "camera_xyz_m": None, "base_xyz_m": None, "footprint_radius_with_clearance_m": radius}
            if not mask[v, u] or not plane_valid[v, u]:
                result["candidates"].append(record)
                continue
            center = plane_xyz[v, u]
            disk = plane_valid & (np.linalg.norm(plane_xyz-center, axis=-1) <= radius)
            # Project the complete rim, including off-image areas, rather than
            # interpreting a clipped footprint at an image edge as a small bottle.
            axis = np.eye(3)[int(np.argmin(abs(n)))]
            a = np.cross(n, axis); a /= np.linalg.norm(a)
            b = np.cross(n, a)
            angles = np.linspace(0, 2*np.pi, 128, endpoint=False)
            rim = center + radius*(np.cos(angles)[:, None]*a + np.sin(angles)[:, None]*b)
            rim_uv = np.stack((k["fx"]*rim[:, 0]/rim[:, 2]+k["cx"],
                               k["fy"]*rim[:, 1]/rim[:, 2]+k["cy"]), axis=-1)
            fits_image = (np.all(rim[:, 2] > 0) and np.all(rim_uv >= 0)
                          and np.all(rim_uv[:, 0] <= depth.shape[1]-1) and np.all(rim_uv[:, 1] <= depth.shape[0]-1))
            fits_region = bool(disk.sum() >= 9 and not np.any(disk & ~mask))
            rim_indices = np.rint(rim_uv).astype(int)
            if fits_image:
                fits_region = fits_region and bool(np.all(mask[rim_indices[:, 1], rim_indices[:, 0]]))
            record.update(camera_xyz_m=center.tolist(), valid_fraction=float(valid[disk].mean()) if disk.any() else 0.,
                          footprint_pixels=int(disk.sum()), fits_region=bool(fits_image and fits_region),
                          off_plane_pixels=int(np.sum(disk & valid & (observed_residual > .008))))
            if transform is not None:
                record["base_xyz_m"] = transform_points(transform, center).tolist()
            if not record["fits_region"]:
                record["status"] = "insufficient_clearance"
            elif record["valid_fraction"] < .98:
                record["status"] = "unknown_depth"
            elif record["off_plane_pixels"]:
                record["status"] = "occupied_or_nonplanar"
            else:
                record["status"] = "observed_clear"
            result["candidates"].append(record)
        result["status"] = "measured"
        return result
