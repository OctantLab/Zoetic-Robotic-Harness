"""Interfaces every backend (simulation or real robot) implements for this package.

FrameSource   gives RGB-D frames, IMU samples and the robot's own readings.  Sensor data only.
ProbeExecutor carries out ProbePlan steps through the system's own execution channel and safety checks.
"""
from typing import Protocol, Sequence


class FrameSource(Protocol):
    def frame_ids(self) -> Sequence[str]: ...
    def frames(self, frame_id: str, cameras: Sequence[str] = None) -> dict: ...        # camera -> CameraFrame
    def imu(self, camera: str): ...                                                    # ImuSeries or None when the camera has none
    def robot_state(self, frame_id: str) -> dict: ...                                  # joints, efforts, gripper; {} when unavailable


class ProbeExecutor(Protocol):
    def observe(self, tag: str) -> str: ...                                            # returns a frame_id
    def run_step(self, step: dict) -> dict: ...                                        # returns the channel's own receipt
    def park(self) -> dict: ...
    def abort(self, reason: str) -> dict: ...
