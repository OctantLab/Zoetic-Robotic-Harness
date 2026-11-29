"""Host-only CPU PhysX A/B replay of recorded B601 servo targets, with fresh Kit per trial."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GENERIC = HERE.parent / "robodojo_generic"
sys.path[:0] = [str(GENERIC), str(ROOT / "work/ora-b601-pickup"), str(ROOT / "work")]
SOURCE = (
    ROOT
    / ".isaac-test-data/work/ora-task-compat/generic/press_by_number/formal-bca892cf"
)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def launch(variant):
    from gpu_lease import LOCK_PATH
    from isaac_storage import ensure_storage, new_run
    from runtime_dependencies import worker_environment

    ensure_storage(min_free_gib=8)
    run = new_run("ora-task-compat/_ops/press-contact-repair", variant)
    runtime = run / "runtime"
    (runtime / "tmp").mkdir()
    (runtime / "graphics-compat").symlink_to(
        ROOT / "ora-runtime/robodojo-runtime/graphics-compat", target_is_directory=True
    )
    cfg = json.loads((SOURCE / "config.json").read_text())
    if (
        cfg["task"] != "press_by_number"
        or int(cfg["layout_id"]) != 63
        or cfg["physics_device"] != "cpu"
    ):
        raise ValueError("Expected calibrated layout 63 CPU PhysX source")
    cfg.update(
        runtime_directory=str(runtime),
        output_root=str(run),
        execution_capture={"enabled": False},
    )
    save(run / "config.json", cfg)
    save(
        run / "request.json",
        {
            "variant": variant,
            "source": str(SOURCE),
            "model_calls": 0,
            "physics_device": cfg["physics_device"],
        },
    )
    raw = subprocess.check_output(
        [
            "bash",
            "-c",
            'source "$1"; env -0',
            "_",
            str(ROOT / "claude-work/runtime/no-wrapper-environment.sh"),
        ]
    )
    env = worker_environment(
        dict(x.decode().split("=", 1) for x in raw.split(b"\0") if x)
    )
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="0",
        PYTHONPATH=os.pathsep.join(
            map(
                str,
                [
                    HERE,
                    GENERIC,
                    ROOT / "work/ora-b601-pickup",
                    ROOT / "ORA",
                    ROOT / "work",
                ],
            )
        ),
        ISAAC_EXPERIMENT_RUN_ROOT=str(run),
        TORCH_EXTENSIONS_DIR=str(runtime / "cache/torch-extensions"),
        TMPDIR=str(runtime / "tmp"),
        B601_GPU_LOCK_PATH=str(LOCK_PATH),
    )
    print("WAIT", run, flush=True)
    with LOCK_PATH.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ensure_storage(min_free_gib=8)
        env.update(
            B601_TASK_GPU_LOCK_OWNER=run.name, B601_TASK_GPU_LOCK_FD=str(lock.fileno())
        )
        with (run / "worker.log").open("w") as log:
            child = subprocess.Popen(
                [
                    str(ROOT / "ora-runtime/robodojo-runtime/env/bin/python"),
                    "-B",
                    __file__,
                    "--worker",
                    str(run),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
            )
            while child.poll() is None:
                completed = run / "private-drive-diagnostics/completion.json"
                if (
                    completed.is_file()
                    and (run / "results.json").is_file()
                    and time.time() - completed.stat().st_mtime > 30
                ):
                    child.kill()
                    child.wait()
                    save(
                        run / "teardown.json",
                        {
                            "physics_complete": True,
                            "shutdown_grace_seconds": 30,
                            "worker_returncode": child.returncode,
                        },
                    )
                    break
                time.sleep(1)
    print("EXIT", child.returncode, run, flush=True)
    return 0 if (run / "teardown.json").is_file() else child.returncode


def experimental_housing_stop(stage):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    records = []
    joints = [
        p
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.PrismaticJoint)
        and p.GetName() == "PrismaticJoint_orangeswitch_up"
        and "/articulation/SpringButton/" in str(p.GetPath())
    ]
    if not joints:
        raise ValueError("press_by_number SpringButton prismatic joint missing")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for p in joints:
            joint = UsdPhysics.PrismaticJoint(p)
            (base,) = joint.GetBody0Rel().GetTargets()
            (cap,) = joint.GetBody1Rel().GetTargets()
            if (
                base.name != "E_body_16"
                or cap.name != "E_button_01_13"
                or joint.GetAxisAttr().Get() != "Z"
            ):
                raise ValueError(f"Unknown SpringButton linkage at {p.GetPath()}")
            pos0, pos1 = joint.GetLocalPos0Attr().Get(), joint.GetLocalPos1Attr().Get()
            lo = joint.GetLowerLimitAttr().Get()
            for rotation in (
                joint.GetLocalRot0Attr().Get(),
                joint.GetLocalRot1Attr().Get(),
            ):
                if rotation.GetImaginary().GetLength() > 1e-6:
                    raise ValueError(
                        f"Unexpected SpringButton joint frame at {p.GetPath()}"
                    )
            # These stock caps have a solid flat center at z=+0.009 mm. Recess the
            # support under that face, and keep it inside its measured flat radius.
            radius, height = 0.015, 0.002
            top = pos0[2] - pos1[2] + lo - 0.00005
            stop = UsdGeom.Cylinder.Define(stage, base.AppendChild("HousingLoadStop"))
            stop.CreateAxisAttr("Z")
            stop.CreateRadiusAttr(radius)
            stop.CreateHeightAttr(height)
            stop.MakeInvisible()
            xf = UsdGeom.XformCommonAPI(stop.GetPrim())
            xf.SetTranslate(
                Gf.Vec3d(pos0[0] - pos1[0], pos0[1] - pos1[1], top - height / 2)
            )
            UsdPhysics.CollisionAPI.Apply(stop.GetPrim()).CreateCollisionEnabledAttr(
                True
            )
            collider = PhysxSchema.PhysxCollisionAPI.Apply(stop.GetPrim())
            collider.CreateContactOffsetAttr(0.001)
            collider.CreateRestOffsetAttr(0.0)
            UsdPhysics.FilteredPairsAPI.Apply(
                stop.GetPrim()
            ).CreateFilteredPairsRel().AddTarget(cap)
            records.append(
                {
                    "cap": str(cap),
                    "support": str(stop.GetPath()),
                    "radius_m": radius,
                    "top_in_base_m": top,
                    "joint_lower_limit_m": float(lo),
                }
            )
    return records


def inspect_cooked_meshes(run, paths):
    """Ask the stage cooker for the collider vertices, after measured motion has ended."""
    import numpy as np
    import omni.usd
    from omni.physx import get_physx_cooking_interface
    from pxr import PhysicsSchemaTools

    shapes = {
        f"finger_{side}_{finger}": f"/World/envs/env_0/robot{side}/Geometry/gripper_{finger}/gripper_{finger}/gripper_{finger}"
        for side in range(2)
        for finger in ("left", "right")
    }
    for i, root in enumerate(paths):
        for leaf in ("P_457ecac1bfb05df0", "Cylinder"):
            shapes[f"cap_{i}_{leaf}"] = f"{root}/E_button_01_13/{leaf}"
    vertices = {}
    statuses = {}
    for key, path in shapes.items():

        def collect(result, pieces):
            statuses[key] = {"path": path, "result": str(result), "pieces": len(pieces)}
            if pieces:
                vertices[key] = np.asarray(
                    [list(v) for hull in pieces for v in hull.vertices], dtype="f4"
                )

        get_physx_cooking_interface().request_convex_collision_representation(
            stage_id=omni.usd.get_context().get_stage_id(),
            collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),
            run_asynchronously=False,
            on_result=collect,
        )
    np.savez_compressed(run / "cooked-vertices.npz", **vertices)
    save(run / "cooked.json", statuses)


def replay(run):
    import numpy as np
    import torch
    from ora.environment.backends.robodojo import start_gate
    from ora.environment.backends.robodojo.bridge import EvaluationLifecycle
    from adapter import make_session
    from isaac_storage import ensure_storage

    cfg = json.loads((run / "config.json").read_text())
    request = json.loads((run / "request.json").read_text())
    variant = request["variant"]
    cache = run / "runtime/cache/start-gate"
    cache.mkdir(parents=True, exist_ok=True)
    start_gate.root = lambda: cache
    from importlib.util import find_spec
    from unittest.mock import patch

    if variant != "integrated" and find_spec("contact_repairs") is not None:
        # Restrict the A/B switch to this no-model worker. Formal startup has no override.
        patch("contact_repairs.for_config", return_value=None).start()
    original = EvaluationLifecycle._post_setup_scene

    def after_setup(self, sim):
        original(self, sim)
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        if variant in ("iterations", "calibrated"):
            from pxr import PhysxSchema, Usd, UsdPhysics

            changed = []
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                for root in stage.Traverse():
                    if "/articulation/SpringButton/" in str(
                        root.GetPath()
                    ) and root.HasAPI(UsdPhysics.ArticulationRootAPI):
                        api = PhysxSchema.PhysxArticulationAPI.Apply(root)
                        api.CreateSolverPositionIterationCountAttr(128)
                        api.CreateSolverVelocityIterationCountAttr(8)
                        changed.append(str(root.GetPath()))
            if len(changed) != 3:
                raise ValueError(changed)
            if variant == "calibrated":
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    for shape in stage.Traverse():
                        path = str(shape.GetPath())
                        if (
                            "/articulation/SpringButton/" in path
                            and "/E_button_01_13/" in path
                            and shape.HasAPI(UsdPhysics.CollisionAPI)
                        ):
                            PhysxSchema.PhysxCollisionAPI.Apply(
                                shape
                            ).CreateRestOffsetAttr(-0.00255)
                            changed.append(path)
            save(run / "applied.json", changed)
        elif variant != "baseline":
            from button_press_physics import apply

            if variant == "refined":
                from button_press_physics import _fit_meshes

                applied = _fit_meshes(
                    stage,
                    surface_margin_m=0.0,
                    position_iterations=128,
                    velocity_iterations=8,
                )
            elif variant == "hardstop":
                applied = experimental_housing_stop(stage)
            else:
                applied = apply(stage)
            save(run / "applied.json", applied)
        elif any(p.GetName() == "HousingLoadStop" for p in stage.Traverse()):
            raise RuntimeError("Unexpected contact fix in baseline")

    if variant != "integrated":
        EvaluationLifecycle._post_setup_scene = after_setup
    session = make_session(cfg, run)
    session.start()
    if variant == "integrated":
        import omni.usd
        from pxr import UsdPhysics

        stage = omni.usd.get_context().get_stage()
        edits = json.loads((run / "task-contact-physics.json").read_text())[
            "corrections"
        ]["buttons"]
        if len(set(edits)) != 10:
            raise RuntimeError(f"Invalid formal stage edit record {edits}")
        fitted = [
            path
            for path in edits
            if stage.GetPrimAtPath(path)
            .GetAttribute("physxConvexDecompositionCollision:shrinkWrap")
            .Get()
            and not path.endswith("/Cylinder")
        ]
        sleeves = {
            path: list(stage.GetPrimAtPath(path).GetAttribute("xformOp:scale").Get())
            for path in edits
            if path.endswith("/Cylinder")
        }
        if len(sleeves) != 3 or any(
            abs(scale[0] - 0.03) > 0.00001 for scale in sleeves.values()
        ):
            raise RuntimeError(f"Unexpected inner collider radius {sleeves}")
        roots = [
            p
            for p in stage.Traverse()
            if "/articulation/SpringButton/" in str(p.GetPath())
            and p.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        iterations = [
            [
                p.GetAttribute(f"physxArticulation:solver{kind}IterationCount").Get()
                for kind in ("Position", "Velocity")
            ]
            for p in roots
        ]
        if len(fitted) != 7 or iterations != [[192, 4]] * 3:
            raise RuntimeError(f"Missing production hook {fitted}, {iterations}")
        save(
            run / "integrated-readback.json",
            {
                "fitted_meshes": fitted,
                "button_solver": iterations,
                "interior_scale": sleeves,
            },
        )
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    env = session.environment
    index = json.loads((SOURCE / "public/task/scene_read_all/index.json").read_text())
    labels = ["button0", "button1", "button2"]
    paths = [index["objects"][k]["root_prim"] for k in labels]
    caps = {
        x.usd_prim_path: x for x in env.scene_manager._articulation_objects[0].values()
    }
    caps = [caps[path] for path in paths]
    base = [c.get_link_pose("E_body_16").tolist() for c in caps]
    geom = {}
    for side, robot in session.robots.items():
        art = env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
        geom[side] = (
            art,
            [art.body_names.index(f"gripper_{j}") for j in ["left", "right"]],
        )
    trace = SOURCE / "private-drive-diagnostics/physics.jsonl.gz"
    steps, targets = [], []
    for l in gzip.open(trace, "rt"):
        row = json.loads(l)
        if row["kind"] == "physics":
            steps.append(row["physics_step"])
            targets.append([row["arms"][side]["target"] for side in ["left", "right"]])
    assert list(range(steps[0], steps[-1] + 1)) == steps
    ts = torch.tensor(targets, dtype=torch.float32)
    n = len(steps)
    ready = session._clock()
    holding = steps[0] - 1 - ready
    if holding < 0 or holding > 200:
        raise ValueError(
            f"Startup clock {ready} cannot align with archived tick {steps[0] - 1}"
        )
    for _ in range(holding):
        env.sim_step(render=False)
    initial_q = [float(b.get_joint_positions()[0]) for b in caps]
    if any(abs(pos - 0.005) > 0.0001 for pos in initial_q):
        raise ValueError(f"Cap not fully returned at playback start: {initial_q}")
    save(
        run / "start-clock.json",
        {
            "after_initialization": ready,
            "holding_steps": holding,
            "before_first_command": session._clock(),
            "resting_button_joint_m": initial_q,
        },
    )
    q = np.zeros((n, 3), dtype="f4")
    fingers = np.zeros((n, 2, 2, 7), dtype="f4")
    sep = np.full((n, 3, 2), np.nan, "f4")
    i = 0
    pathid = {}

    def path(index):
        if index not in pathid:
            pathid[index] = str(PhysicsSchemaTools.intToSdfPath(index))
        return pathid[index]

    def contacts(headers, data):
        for h in headers:
            actors = (path(h.actor0), path(h.actor1))
            if not any("/gripper_" in a for a in actors):
                continue
            cols = (path(h.collider0), path(h.collider1))
            for k, root in enumerate(paths):
                if not any(x.startswith(root + "/") for x in actors):
                    continue
                typ = 1 if any("HousingLoadStop" in x for x in cols) else 0
                if typ == 0 and not any(x.endswith("/E_button_01_13") for x in actors):
                    continue
                for c in data[
                    h.contact_data_offset : h.contact_data_offset + h.num_contact_data
                ]:
                    v = float(c.separation)
                    if np.isnan(sep[i, k, typ]) or sep[i, k, typ] > v:
                        sep[i, k, typ] = v

    subscription = get_physx_simulation_interface().subscribe_contact_report_events(
        contacts
    )
    for i in range(n):
        if i % 500 == 0:
            ensure_storage(min_free_gib=8)
        for ai, side in enumerate(["left", "right"]):
            art, _ = geom[side]
            art.set_joint_position_target(ts[i, ai : ai + 1])
        env.sim_step(render=False)
        for ai, side in enumerate(["left", "right"]):
            art, ids = geom[side]
            fingers[i, ai, :, :3] = art.data.body_link_pos_w[0, ids].cpu().numpy()
            fingers[i, ai, :, 3:] = art.data.body_link_quat_w[0, ids].cpu().numpy()
        q[i] = [float(b.get_joint_positions()[0]) for b in caps]
    if session._clock() != steps[-1]:
        raise ValueError("Playback lost physics steps")
    np.savez_compressed(
        run / "measurements.npz",
        source_steps=np.array(steps),
        joint_m=q,
        finger_world_xyz_wxyz=fingers,
        minimum_separation_m=sep,
        button_base_xyz_wxyz=base,
    )
    summary = {
        "variant": variant,
        "physics_steps": n,
        "source_steps": [steps[0], steps[-1]],
        "paths": paths,
        "dt_s": float(env.sim.sim.get_physics_dt()),
        "target_sha256": hashlib.sha256(ts.numpy().tobytes()).hexdigest(),
        "q_limits_measured_mm": [
            (q[:, k].min() * 1000.0, q[:, k].max() * 1000.0) for k in range(3)
        ],
        "min_sep_mm": [
            [
                None
                if np.isnan(sep[:, k, j]).all()
                else float(np.nanmin(sep[:, k, j]) * 1000.0)
                for j in range(2)
            ]
            for k in range(3)
        ],
    }
    save(run / "results.json", summary)
    if variant in ("calibrated", "refined", "refined-margin"):
        try:
            inspect_cooked_meshes(run, paths)
        except Exception:
            (run / "cook-inspection-error.txt").write_text(traceback.format_exc())
    session.drive_diagnostics.close()
    session.app.close(skip_cleanup=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "variant",
        nargs="?",
        choices=[
            "baseline",
            "hardstop",
            "iterations",
            "refined",
            "refined-margin",
            "integrated",
            "calibrated",
        ],
    )
    ap.add_argument("--worker", type=Path)
    args = ap.parse_args()
    if args.worker:
        try:
            code = replay(args.worker)
        except BaseException:
            traceback.print_exc()
            code = 1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    raise SystemExit(launch(args.variant))
