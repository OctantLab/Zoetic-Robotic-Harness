"""Sensor/robot RPC client available inside the generated-code sandbox.

Only this module and explicitly approved files are supplied to generated programs.
The parent broker remains authoritative about permitted data and commands.
"""
from __future__ import annotations

import json
import sys
import threading

PREFIX = "@@B601_RPC@@"
_lock = threading.Lock()
_sequence = 0


class BrokerError(RuntimeError):
    def __init__(self,detail):
        self.detail=detail
        super().__init__(detail.get("code","broker_error") if isinstance(detail,dict) else detail)


def _call(operation: str, **arguments):
    global _sequence
    with _lock:
        _sequence += 1
        request_id = _sequence
        request = {"id": request_id, "operation": operation, "arguments": arguments}
        sys.stdout.write(PREFIX + json.dumps(request, allow_nan=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        line = sys.stdin.readline()
        if not line.startswith(PREFIX):
            raise BrokerError("Broker disconnected or returned an invalid envelope")
        response = json.loads(line[len(PREFIX):])
        if response.get("id") != request_id:
            raise BrokerError("Broker response ID does not match the request")
        if not response.get("ok", False):
            raise BrokerError(response.get("error", "Broker rejected the request"))
        return response.get("result")


def observe(**options):
    """Get a current approved observation; data encoding is defined by the broker."""
    return _call("observe", **options)


def move_joints(positions, duration_s: float = 1.0, **options):
    """Request motion using robot joint positions; broker validates all arguments."""
    return _call("move_joints", positions=list(positions), duration_s=duration_s, **options)


def gripper(opening_m: float, duration_s: float = 1.0, **options):
    return _call("gripper", opening_m=opening_m, duration_s=duration_s, **options)


def stop(reason: str = "generated program requested stop"):
    return _call("stop", reason=reason)


def progress(message: str, **details):
    return _call("progress", message=message, **details)


def depth_roi(camera: str, bbox, observation_id: str | None = None, **options):
    """Request image-derived depth statistics, never a scene/object query."""
    args = {"camera": camera, "bbox": list(bbox), **options}
    if observation_id is not None:
        args["observation_id"] = observation_id
    return _call("depth_roi", **args)


def geometry_query(camera: str, *, points=None, region=None, base_points_m=None,
                   window_px=2, observation_id=None):
    """Pixel/region -> optical camera XYZ and calibrated base XYZ, or reverse projection.

    Choose exactly one: points=[[u,v]], region=box/polygon, base_points_m=[[x,y,z]].
    Missing calibration returns base_xyz_m=None; never interprets camera XYZ as base.
    """
    return _call("geometry_query", camera=camera, points=points, region=region,
                 base_points_m=base_points_m, window_px=window_px, observation_id=observation_id)


def mark_point(camera: str, point, name: str, *, window_px=2, observation_id=None):
    """Name an audited pixel measurement for this observation; not an object tracker."""
    return _call("mark_point", camera=camera, point=list(point), name=name,
                 window_px=window_px, observation_id=observation_id)


def placement_query(camera: str, support_region, candidate_regions, footprint_radius_m,
                    *, clearance_m=.005, observation_id=None):
    """Fit an observed support plane and check circular footprint clearance.

    Returns evidence only. Invalid/missing depth cannot establish empty space.
    Radius must be estimated from images or independent measurements, not scene assets.
    """
    return _call("placement_query", camera=camera, support_region=support_region,
                 candidate_regions=candidate_regions, footprint_radius_m=footprint_radius_m,
                 clearance_m=clearance_m, observation_id=observation_id)


def command_status(request_id):
    return _call("command_status",request_id=request_id)

def wait_command(request_id,timeout_s=120.):
    """One blocking query, no busy RPC polling. Nonterminal result is not success."""
    return _call('wait_command',request_id=request_id,timeout_s=timeout_s)

def cancel_command(request_id):
    return _call("cancel_command",request_id=request_id)
