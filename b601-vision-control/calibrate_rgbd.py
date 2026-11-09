"""Fit independent camera calibration from RGB-D marker observations and self FK.

This offline operator tool never reads a USD, scene transform, simulator API or
object pose. Marker coordinates must come from a manufacturer measurement or an
independent physical survey, NOT the simulation's construction constants.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import numpy as np
from audit import AuditLog, canonical
from broker import atomic_json
from geometry import (Calibration, OPTICAL, digest, finite, point_measurement,
                      robot_pose, transform_points)
from observations import SensorStore


def rigid_fit(source, destination):
    source = np.asarray(source, dtype=float)
    destination = np.asarray(destination, dtype=float)
    center_a, center_b = source.mean(axis=0), destination.mean(axis=0)
    a, b = source-center_a, destination-center_b
    for samples in (a, b):
        singular = np.linalg.svd(samples, compute_uv=False)
        if singular[1] < .02 or singular[1]/max(singular[0], 1e-12) < .05:
            raise ValueError("Calibration samples lack non-collinear spatial coverage")
    u, _, vt = np.linalg.svd(a.T@b)
    sign = np.eye(3)
    sign[2, 2] = np.linalg.det(vt.T@u.T)
    r = vt.T@sign@u.T
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = center_b-r@center_a
    return t


def fit_calibration(spec, observations, robot):
    """observations are SensorStore-validated snapshots, keyed by observation_id."""
    if not isinstance(spec, dict) or set(spec) != {"camera", "version", "reference", "measurement_uncertainty_m", "samples"}:
        raise ValueError("Invalid calibration input fields")
    camera = spec["camera"]
    if camera not in ("fixed", "wrist"):
        raise ValueError("Only the two approved cameras may be calibrated")
    reference = spec["reference"]
    if (set(reference) != {"frame", "point_m", "provenance", "reference_id"}
            or reference["frame"] != ("gripper_end" if camera == "fixed" else "base_link")
            or reference["provenance"] not in ("manufacturer_measurement", "independent_measurement")
            or not isinstance(reference["reference_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", reference["reference_id"])):
        raise ValueError("Reference must be an independently measured visible marker")
    reference_point = finite(reference["point_m"], (3,), "measured reference point")
    uncertainty = spec["measurement_uncertainty_m"]
    if type(uncertainty) not in (int, float) or not np.isfinite(uncertainty) or not 0 < uncertainty <= .01:
        raise ValueError("Declare positive measurement uncertainty up to 10 mm")
    samples = spec["samples"]
    if not isinstance(samples, list) or not 9 <= len(samples) <= 1000:
        raise ValueError("Need at least six fit samples plus three independent holdouts")
    used = set()
    source, destination, fit, evidence = [], [], [], []
    intrinsics = None
    for sample in samples:
        if set(sample) != {"observation_id", "pixel_uv", "split"} or sample["split"] not in ("fit", "holdout"):
            raise ValueError("Each sample needs a pixel, observation ID and fit/holdout split")
        oid = sample["observation_id"]
        if oid in used:
            raise ValueError("Fit and holdout must use different observations")
        used.add(oid)
        obs = observations[oid]
        packet = obs["packet"]
        record = packet["cameras"][camera]
        k = record["intrinsics"]
        if intrinsics is not None and intrinsics != k:
            raise ValueError("Camera intrinsics changed during calibration")
        intrinsics = k
        measurement = point_measurement(obs["arrays"][camera]["depth"], k, sample["pixel_uv"], 0)
        if not measurement["valid"]:
            raise ValueError("Marker depth is missing; do not fill from neighboring background")
        self_pose = robot_pose(robot, packet["robot"]["joint_positions"])
        # Top: moving tool marker known in tool frame, measured in top camera.
        # Wrist: fixed surveyed marker known in base, measured in moving wrist.
        expected = transform_points(self_pose if camera == "fixed" else np.linalg.inv(self_pose), reference_point)
        source.append(measurement["camera_xyz_m"])
        destination.append(expected)
        fit.append(sample["split"] == "fit")
        import hashlib
        evidence.append({"sample": sample, "packet_sha256": digest(packet),
                         "depth_sha256": hashlib.sha256(obs["files"][record["depth"]]).hexdigest(),
                         "rgb_sha256": hashlib.sha256(obs["files"][record["rgb"]]).hexdigest() if record["rgb"] else None,
                         "camera_xyz_m": measurement["camera_xyz_m"], "reference_parent_xyz_m": expected.tolist()})
    source, destination, fit = np.array(source), np.array(destination), np.array(fit)
    if fit.sum() < 6 or (~fit).sum() < 3:
        raise ValueError("Need at least six fit and three holdout observations")
    t = rigid_fit(source[fit], destination[fit])
    residual = np.linalg.norm(transform_points(t, source)-destination, axis=1)
    validation = {"fit_count": int(fit.sum()), "holdout_count": int((~fit).sum()),
                  "fit_rmse_m": float(np.sqrt(np.mean(residual[fit]**2))),
                  "holdout_rmse_m": float(np.sqrt(np.mean(residual[~fit]**2))),
                  "max_error_m": float(residual.max()), "measurement_uncertainty_m": uncertainty}
    evidence_record = {"spec": spec, "samples": evidence, "residuals_m": residual.tolist(),
                       "robot_model_sha256": digest(robot)}
    document = {"schema_version": 1, "source": "independent_rgbd_robot_correspondences",
                "robot_model_sha256": digest(robot), "cameras": {camera: {
                    "version": spec["version"], "parent_frame": "base_link" if camera == "fixed" else "gripper_end",
                    "T_parent_camera": t.tolist(), "intrinsics": intrinsics, "optical_frame": OPTICAL,
                    "depth_kind": "optical_z_m", "validation": validation, "evidence_sha256": digest(evidence_record)}}}
    Calibration(document, robot)  # rejects >10 mm residual, bad rigid/frame/schema
    return document, evidence_record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sensor-dir", required=True, type=Path, help="Approved sensor packet archive only")
    p.add_argument("--samples", required=True, type=Path, help="Pixel annotations + independent marker measurement")
    p.add_argument("--robot", type=Path, default=Path(__file__).with_name("robot.json"))
    p.add_argument("--output", required=True, type=Path, help="New empty directory")
    p.add_argument("--merge", type=Path, help="Existing independent calibration for the other camera")
    p.add_argument("--mount-record", type=Path, help="Host-only record captured during independent data collection")
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Use a new empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    audit = AuditLog(args.output/"audit")
    robot = json.loads(args.robot.read_bytes())
    spec = json.loads(args.samples.read_bytes())
    observations = {}
    for sample in spec["samples"]:
        oid = sample["observation_id"]
        if not isinstance(oid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", oid):
            raise ValueError("Invalid observation ID")
        directory = (args.sensor_dir/oid).resolve()
        if not directory.is_relative_to(args.sensor_dir.resolve()):
            raise ValueError("Observation escaped sensor directory")
        observations[oid] = SensorStore(directory, audit).read(packet_file="observation.json")
        if observations[oid]["packet"]["observation_id"] != oid:
            raise ValueError("Observation ID mismatch")
    document, evidence = fit_calibration(spec, observations, robot)
    if args.merge:
        if args.mount_record:
            from calibration_binding import validate_bound_calibration
            validate_bound_calibration(args.merge)
        previous = json.loads(args.merge.read_bytes())
        Calibration(previous, robot)
        if set(previous["cameras"]) & set(document["cameras"]):
            raise ValueError("Merge must add a different camera; do not overwrite silently")
        document["cameras"].update(previous["cameras"])
    audit.record("independent_calibration_evidence", canonical(evidence), {})
    audit.record("independent_calibration", canonical(document), {})
    atomic_json(args.output/"evidence.json", evidence)
    atomic_json(args.output/"calibration.json", document)
    if args.mount_record:
        from calibration_binding import bind_calibration
        bind_calibration(args.output/'calibration.json',args.mount_record)
    print(json.dumps({"status": "fit_and_holdout_passed", "cameras": list(document["cameras"]),
                      "calibration_sha256": digest(document)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
