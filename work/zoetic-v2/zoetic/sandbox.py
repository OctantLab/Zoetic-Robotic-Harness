"""Shared OS isolation and numeric runtime for native CLI and generated programs."""
from pathlib import Path

BWRAP_BINARY = Path("/usr/bin/bwrap")
SKILLS_SOURCE = Path(__file__).resolve().parent / "sandbox_skills/skills.py"
NUMERIC_ROOT = Path(__file__).resolve().parents[3] / "ora-runtime/robodojo-runtime"
NUMERIC_PACKAGES = ("numpy", "numpy.libs", "PIL", "pillow.libs", "scipy", "scipy.libs", "cv2", "opencv_python_headless.libs")

def public_sandbox(public_dir: Path, *, include_skills_lib: bool = False) -> tuple[list[str], str, str]:
    cmd = [str(BWRAP_BINARY), "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--hostname", "zoetic-sandbox", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin"]
    for link, target in (("/lib64", "usr/lib64"), ("/sbin", "usr/sbin")):
        if Path("/" + target).exists():
            cmd += ["--symlink", target, link]
    cmd += ["--tmpfs", "/lib"]
    for sub in ("x86_64-linux-gnu", "locale"):
        if Path(f"/usr/lib/{sub}").exists():
            cmd += ["--symlink", f"/usr/lib/{sub}", f"/lib/{sub}"]
    if include_skills_lib:
        cmd += ["--ro-bind", str(SKILLS_SOURCE), "/lib/skills.py"]
    cmd += ["--remount-ro", "/lib"]

    path_env = "/usr/bin:/bin"
    py_parts = ["/lib"] if include_skills_lib else []
    cpython_dir, site_pkgs = NUMERIC_ROOT / "python/cpython-3.11-linux-x86_64-gnu", NUMERIC_ROOT / "env/lib/python3.11/site-packages"
    if cpython_dir.exists() and site_pkgs.is_dir():
        cmd += ["--ro-bind", str(cpython_dir.resolve()), "/opt/python", "--tmpfs", "/opt/packages"]
        for pkg in NUMERIC_PACKAGES:
            if (p := site_pkgs / pkg).exists():
                cmd += ["--ro-bind", str(p.resolve()), f"/opt/packages/{pkg}"]
        cmd += ["--remount-ro", "/opt/packages"]
        path_env = f"/opt/python/bin:{path_env}"
        py_parts.append("/opt/packages")
    py_path_env = ":".join(py_parts)
    cmd += [
        "--proc", "/proc", "--dev", "/dev", "--size", "268435456", "--tmpfs", "/tmp",
        "--ro-bind", str(public_dir), "/public", "--symlink", "public/observations", "/observations",
        "--symlink", "public/robot", "/robot", "--symlink", "public/task", "/task",
        "--bind", str(public_dir / "work"), "/work", "--bind", str(public_dir / "memory"), "/memory",
    ]
    return cmd, path_env, py_path_env
