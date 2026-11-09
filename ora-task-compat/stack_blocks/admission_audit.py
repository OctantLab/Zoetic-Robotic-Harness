"""CPU-only admission diagnostics; does not change the production tool surface."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/'work'), str(ROOT/'ORA'), str(ROOT/'work/ora-codex-cli/runtime')]
from isaac_storage import require_data_path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = require_data_path(args.run)
    # The compute worker deliberately clears PYTHONPATH; use the package root.
    os.chdir(ROOT/'ORA')
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    from ora.agent.tools.compute import RestrictedComputeRuntime
    from ora.agent.tools.robot import ToolError
    from ora.agent.composition.tool_surface import resolve_tool_surface
    from native_codex import sandbox_command
    import numpy as np

    compute = RestrictedComputeRuntime()
    cases = [
        ('numeric_positive', 'result = 3.0**2 + 4.0**2', False),
        ('file_read_denied', "result = open('/no-file')", True),
        ('numpy_load_denied', "result = np.load('/no-file')", True),
        ('dynamic_import_denied', "result = __import__('os')", True),
        ('import_statement_denied', 'import os\nresult = 1', True),
        ('dunder_access_denied', 'result = np.__class__', True),
    ]
    rows = []
    try:
        for name, source, expect_denied in cases:
            try:
                value = compute.evaluate(source, outputs=['result'])
                scalar = next((x.get('value') for x in value.get('outputs', [])
                               if x.get('name') == 'result'), None)
                row = dict(name=name, denied=False, result=value,
                           passed=not expect_denied and scalar == 25)
            except ToolError as exc:
                detail = exc.as_dict()
                row = dict(name=name, denied=True, error=detail,
                           passed=expect_denied and detail.get('code') == 'invalid_arguments')
            rows.append(row)
    finally:
        compute.close()

    surface = resolve_tool_surface('robodojo_placement_closed_skills_v2')
    names = sorted(x['name'] for x in surface.definitions)
    target = {'observe', 'mark_point', 'geometry_query', 'compute', 'artifact_read',
              'set_gripper', 'move_to', 'move_pose', 'rotate_wrist', 'rotate_pitch',
              'recover_pose', 'wait_ticks', 'align_plan', 'report_issue', 'finish_episode'}
    banned = {'vision_ground', 'vision_segment', 'grasp_plan', 'grasp_execute', 'check_task'}
    command = sandbox_command(run/'cli-preflight/runtime/unused-workspace',
                              Path(f'/run/user/{os.getuid()}/unused-probe.sock'), 'placeholder-only')
    mounts = []
    for i, item in enumerate(command):
        if item in ('--bind', '--ro-bind'):
            mounts.append(dict(mode=item, destination=command[i+2]))

    depth_rows = []
    for path in sorted((run/'observations').rglob('depth-m.npy')):
        array = np.load(path, allow_pickle=False)
        depth_rows.append(dict(path=str(path.relative_to(run)), shape=list(array.shape),
                               dtype=str(array.dtype), finite_fraction=float(np.isfinite(array).mean()),
                               passed=array.dtype == np.float32 and array.shape == (480, 640)))

    old = json.loads((run/'task-source-hashes.json').read_text())
    source_rows = [dict(path=str(HERE/name), before=sha, after=digest(HERE/name),
                        unchanged=sha == digest(HERE/name)) for name, sha in old.items()]
    common = json.loads((run/'cpu-source-audit.json').read_text())['loaded_adapter_files']
    source_rows += [dict(path=path, before=sha, after=digest(path), unchanged=sha == digest(path))
                   for path, sha in common.items()]
    provenance_paths = [HERE/'admission_audit.py', ROOT/'work/ora-b601-pickup/run_trial.py',
        ROOT/'work/ora-codex-cli/cli_gateway.py', ROOT/'work/ora-codex-cli/qualify_cli.py',
        ROOT/'work/ora-codex-cli/runtime/native_codex.py', ROOT/'work/b601-vision-control/run_access.py',
        ROOT/'ORA/ora/agent/tools/runtime/core.py', ROOT/'ORA/ora/agent/tools/robot.py',
        ROOT/'ORA/ora/agent/tools/compute.py', ROOT/'ORA/ora/environment/backends/robodojo/bridge.py',
        ROOT/'ORA/ora/environment/backends/robodojo/session.py',
        ROOT/'ORA/ora/environment/backends/robodojo/sparse_motion.py']
    value = dict(host_only=True, not_policy_memory=True, additional_simulator_runs=0,
        model_calls=0, compute=dict(passed=all(x['passed'] for x in rows), cases=rows,
                                   scope='actual CPU runtime; representative negative tests, not exhaustive security proof'),
        current_surface=dict(profile=surface.profile_id, composition_sha256=surface.composition_sha256,
            names=names, prohibited_for_this_task=sorted(banned.intersection(names)),
            extra_vs_target=sorted(set(names)-target), missing_target=sorted(target-set(names)),
            mutation_tools_rejected_by_naive_target_allowlist=sorted(set(surface.mutation_tools)-target),
            full_runtime_instantiated=False, model_services_called=False),
        default_cli_sandbox=dict(evidence_kind='construction of actual sandbox argv; not a second live isolation test',
            run_root_supplied=False, mounts=mounts,
            expected_task_mounts_absent=[name for name in ('/task','/robot','/calibration','/observations','/history','/work','/memory')
                                         if name not in {x['destination'] for x in mounts}]),
        original_depth=dict(count=len(depth_rows), passed=bool(depth_rows) and all(x['passed'] for x in depth_rows), files=depth_rows),
        existing_sources=dict(passed=all(x['unchanged'] for x in source_rows), files=source_rows),
        inspected_source_hashes={str(p):digest(p) for p in provenance_paths},
        formal_cli_ready=False)
    (run/'admission-audit.json').write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in value.items() if k not in ('original_depth','existing_sources','inspected_source_hashes')}, indent=2))
    print(json.dumps({'depth_count':len(depth_rows),'depth_passed':value['original_depth']['passed'],
                      'existing_sources_unchanged':value['existing_sources']['passed']}))


if __name__ == '__main__':
    main()
