"""Active probing and IMU-aided relative pose (prototype, branch spatial-active-probe).

Core modules import NumPy only: se3, frames, imu, registration, relative_pose, kinematics, blobs,
probe_plan, probe_analyze, synthetic.  Nothing in the core imports Isaac, ORA or any simulator module.
adapters/   thin I/O layers (recorded harness run, live harness tools, RealSense-style folder).
host_eval/  host-private comparison against simulator internal state; never imported by the core or adapters.
"""
