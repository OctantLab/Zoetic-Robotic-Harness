"""Initialize the ELF loader before Kit or its graphics plugins start."""
import ctypes
import os
from pathlib import Path
import sys

from zoetic.storage import WORKSPACE_ROOT

LIBRARY_DIR = WORKSPACE_ROOT / "claude-work/runtime/lib-noble"
LIBRARIES = ("libGLU.so.1", "libicudata.so.74", "libicuuc.so.74", "libxml2.so.2")


def check_libraries():
    for name in LIBRARIES:
        path = LIBRARY_DIR / name
        if not path.is_file():
            raise RuntimeError(f"Isaac compatibility library missing: {path}")
        try:
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            raise RuntimeError(f"Failed to load Isaac compatibility library {path}: {exc}") from exc


def prepare_cli(tokens, *, is_process_entry: bool = True):
    if is_process_entry:
        paths = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
        if not paths or paths[0] != str(LIBRARY_DIR):
            env = dict(os.environ)
            env["LD_LIBRARY_PATH"] = ":".join([str(LIBRARY_DIR), *(p for p in paths if p != str(LIBRARY_DIR))])
            os.execve(sys.executable, [sys.executable, "-B", "-m", "zoetic", *tokens], env)
    check_libraries()
