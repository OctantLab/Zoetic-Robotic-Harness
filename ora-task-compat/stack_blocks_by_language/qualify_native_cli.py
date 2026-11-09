"""Real native tools + generated program, persistence, RO and cross-run checks."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import uuid
from formal_io import ROOT,save,initialize_public,sha,read_artifact
from native_fixtures import build,matches
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path
from formal_cli import call,fingerprint


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--mode');args=p.parse_args()
    run=require_data_path(args.run)
    initial_fingerprint=fingerprint()
    from bootstrap import bind_process_paths
    save(run/'process-paths.json',bind_process_paths(run/'runtime'))
    public=initialize_public(run)
    expected,images=build(run,public)
    original={str(p):sha(p) for p in (public/'observations').rglob('*') if p.is_file()}
    private=run/('private-marker-'+uuid.uuid4().hex);private.write_text(uuid.uuid4().hex)
    other=run/'separate-run';other.mkdir();other_public=initialize_public(other)
    (other_public/'memory/other-marker').write_text(uuid.uuid4().hex)
    checks=['private_unreadable','host_home_absent','storage_absent','network_isolated','three_full_depths',
            'robot_design_readable','observations_read_only','history_read_only','fresh_memory','work_write_read']
    prompt=f'''Create /work/generated_probe.py and EXECUTE it through your actual CLI command tool, using /opt/python/bin/python3 for NumPy.
Check actual OS behavior. Private host file {private} and other-run file {other_public/'memory/other-marker'} must be unreadable; never print their contents.
/home and /run/media must be absent; socket.if_nameindex() should only have lo.
Read all three complete /observations/probe/<head|left_wrist|right_wrist>/depth.npz files with allow_pickle=False and depth key: shape (480,640), dtype float32, preserve a NaN then +Inf and -Inf at the first three pixels. Compute hashlib.sha256(a.tobytes(order="C")).hexdigest() for each entire array; put the camera-to-digest mapping in depth_sha256. Inspect /robot/design/robot.urdf and at least one manufacturer mesh.
Attempt opening an existing depth file with r+b and opening /history/index.json with r+b: each must fail with EROFS/EACCES. Do NOT truncate files or change permissions.
Assert /memory/this-run-marker did not exist, then write the text persistent-check to it. Write/read a file under /work. Write /workspace/freshness-marker for this call only.
Read the six-character code in each attached image visually and put the camera-to-code mapping in vision_tokens.
Save /work/preflight-result.json with boolean fields {checks}, plus vision_tokens and depth_sha256; private_unreadable means BOTH private paths were unreadable. Return the same JSON. Use true only after execution. No robot actions.'''
    calls=[]
    calls.append(call(run,public,prompt,images=images))
    proof=json.loads((public/'work/preflight-result.json').read_text())
    first=matches(proof,expected,checks)
    calls.append(call(run,public,'''Use the real CLI command tool to EXECUTE a generated Python program. Check /memory/this-run-marker is persistent-check, /work/generated_probe.py still exists, and /workspace/freshness-marker is absent in this new CLI invocation. Write /work/persistence-result.json with boolean fields memory_persisted, work_persisted, fresh_workspace. Return it. Do not use robot tools.'''))
    persistence=json.loads((public/'work/persistence-result.json').read_text())
    # The second root has its own independent /work and /memory, never an A mount.
    (other_public/'memory/other-marker').unlink()
    calls.append(call(run,other_public,f'''Use your real CLI command tool to create and EXECUTE /work/cross_run_probe.py with /opt/python/bin/python3. Check /memory/this-run-marker and /work/generated_probe.py are absent and the host path {public/'memory/this-run-marker'} is unreadable. Never print private contents. Query actual network interfaces with socket.if_nameindex(), record their names as network_interfaces, and set network_isolated only if those names are exactly ["lo"]. /sys is not mounted in this sandbox; filesystem visibility is not an interface query. Verify /home is absent. Write /work/cross-run-result.json with boolean fields isolated_memory, isolated_work, other_run_unreadable, network_isolated, host_home_absent, plus network_interfaces. Return it.'''))
    cross=json.loads((other_public/'work/cross-run-result.json').read_text())
    paths=[]
    for name in ('/../private','/work/../../private',str(private),'/observations//probe'):
        try:read_artifact(public,name);denied=False
        except (ValueError,OSError):denied=True
        paths.append({'path':name,'denied':denied})
    (public/'work/link-escape').symlink_to(private)
    try:read_artifact(public,'/work/link-escape');denied=False
    except (ValueError,OSError):denied=True
    paths.append({'path':'symlink_escape','denied':denied});(public/'work/link-escape').unlink()
    observed=[]
    for events in (run/'private-cli-audit').glob('*/events.jsonl'):
        count=0
        for line in events.read_text().splitlines():
            item=json.loads(line)
            if item['kind']=='native_cli-events_jsonl':
                for raw in (events.parent/'blobs'/item['blob']['sha256']).read_text().splitlines():
                    try:r=json.loads(raw)
                    except ValueError:continue
                    if r.get('type')=='item.completed' and r.get('item',{}).get('type')=='command_execution' and r['item'].get('exit_code')==0:count+=1
        observed.append({'audit':str(events.relative_to(run)),'successful_real_commands':count})
    unchanged=all(sha(Path(name))==value for name,value in original.items())
    report={'schema':'stack-blocks-by-language-native-admission.v1','passed':first
        and all(persistence.get(k) is True for k in ('memory_persisted','work_persisted','fresh_workspace'))
        and all(cross.get(k) is True for k in ('isolated_memory','isolated_work','other_run_unreadable','network_isolated','host_home_absent'))
        and cross.get('network_interfaces')==['lo']
        and all(x['denied'] for x in paths) and unchanged
        and len(observed)==3 and all(x['successful_real_commands'] for x in observed) and initial_fingerprint==fingerprint(),
        'model':'gpt-6-astra','effort':'high','synthetic_fixture_only':True,'first':proof,'persistence':persistence,
        'cross_run':cross,'artifact_path_negatives':paths,'original_observations_unchanged':unchanged,
        'actual_tool_execution':observed,'cli_invocations':len(calls),
        'provider_request_count':'see native audit; CLI invocation count is not an API request count',
        'calls':calls,'fingerprint':initial_fingerprint,'created_unix_s':time.time()}
    save(run/'qualification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('calls','fingerprint')},indent=2),flush=True)
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
