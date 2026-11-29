"""Build and attest this harness's four-placement language variant from its frozen RoboDojo task."""

import ast
import hashlib
from pathlib import Path

UPSTREAM_SHA256 = "aceb298e78f3f39e4cf9a9f4c5a4f747b2c55f1a6006de2065e110a05f4295d6"
OLD = "Place the mouse on the mouse pad, push the keyboard into the frame, put the figurine on the stand, place the alarm clock on the drawer, then open the drawer and put all remaining miscellaneous items inside."
INSTRUCTION = "Place the mouse on the mouse pad, position the keyboard over its marked frame, put the figurine on the stand, and place the alarm clock on top of the drawer unit."
TASK = "organize_table"


def upstream_root():
    return (
        Path(__file__).resolve().parents[3]
        / "ora-runtime/robodojo-runtime/source/RoboDojo/task/RoboDojo"
    )


def prepare(output_root, *, source_root=None):
    """Publish only the exact effective module and native task YAML into this run's host-private subtree."""
    from isaac_storage import atomic_write_bytes

    root = Path(source_root) if source_root else upstream_root()
    target = Path(output_root) / "private-task-definition"
    name = Path("tasks/organize_table.py")
    config = Path("config/organize_table.yml")
    baseline = (root / name).read_bytes()
    if (
        hashlib.sha256(baseline).hexdigest() != UPSTREAM_SHA256
        or baseline.count(OLD.encode()) != 1
    ):
        raise ValueError(
            "organize_table upstream changed; review the scope against the new task source"
        )
    effective = baseline.replace(OLD.encode(), INSTRUCTION.encode(), 1)
    yaml = (root / config).read_bytes()
    for relative, data in ((name, effective), (config, yaml)):
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(dest, data)

    # Compile the exact method exported to the full-information model. All native scoring
    # and lifecycle behaviour stays on the registry-selected original class in the MRO.
    tree = ast.parse(effective, filename=str(target / name))
    common = next(
        c
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == "OrganizeTableCommon"
    )
    method = next(
        f
        for f in common.body
        if isinstance(f, ast.FunctionDef) and f.name == "gen_instruction"
    )
    ns = {}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(target / name), "exec"),
        ns,
    )

    def wrap(native):
        return type(
            "OrganizeTableFourPlacements",
            (native,),
            {"gen_instruction": ns["gen_instruction"]},
        )

    record = dict(
        task=TASK,
        variant="four_placements_v1",
        instruction=INSTRUCTION,
        reporting_scope_zh="鼠标放在鼠标垫、键盘摆在标线框上、摆件放在底座、闹钟放在抽屉柜顶。",
        upstream_task_sha256=UPSTREAM_SHA256,
        effective_task_sha256=hashlib.sha256(effective).hexdigest(),
        effective_task_file=str(name),
        unchanged_task_config_sha256=hashlib.sha256(yaml).hexdigest(),
        definition_source="run-local variant of upstream gen_instruction",
        score_implementation="unchanged native four-item placement score",
        official_upstream_instruction=False,
        drawer_operation_in_scope=False,
    )
    return target, record, wrap
