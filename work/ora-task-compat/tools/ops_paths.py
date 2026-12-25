"""Shared locations for the harness operations tools (v0.3). State lives in the Test data container, not in /tmp."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GENERIC = ROOT/'.isaac-test-data/work/ora-task-compat/generic'
OPS = ROOT/'.isaac-test-data/work/ora-task-compat/_ops'          # queue files, logs, monitors
PY = ROOT/'ora-runtime/robodojo-runtime/env/bin/python'
LAUNCH = ROOT/'work/ora-task-compat/robodojo_generic/launch_formal.py'
PROFILES = ROOT/'work/ora-task-compat/robodojo_generic/robots'
FFMPEG = ROOT/'.tools/cuda128/bin/ffmpeg'


def ops_dir():
    if not (ROOT/'.isaac-test-data').is_mount(): raise SystemExit('Test data container is not mounted (python3 work/isaac_storage.py)')
    OPS.mkdir(parents=True, exist_ok=True)
    return OPS
