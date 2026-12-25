"""Real native tools + generated program, persistence, RO and cross-run checks."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import uuid
from formal_io import ROOT,save,initialize_public,write_depth,sha,read_artifact
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path
from formal_cli import call,fingerprint,fingerprint_scope,boundary_fingerprint,_working_tree_provenance


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--mode');args=p.parse_args()
    run=require_data_path(args.run)
    initial_fingerprint=fingerprint()
    initial_boundary=boundary_fingerprint()['boundary_fingerprint_sha256']
    provenance=_working_tree_provenance()
    from bootstrap import bind_process_paths
    save(run/'process-paths.json',bind_process_paths(run/'runtime'))
    import numpy as np
    from PIL import Image
    # v0.4.50 (Codex review of v0.4.49, item 01): the public robot design is the one of the robot the proof was asked
    # for. It used to be B601's whatever --robot said, so a proof asked for ARX X5 had read B601's drawings.
    import formal_io
    robot_design=json.loads((run/'request.json').read_text()).get('robot') or 'b601';formal_io.ROBOT=robot_design
    public=initialize_public(run)
    # These are explicitly synthetic interface fixtures, never task evidence.
    for camera in ('head','left_wrist','right_wrist'):
        d=public/'observations/probe'/camera;d.mkdir(parents=True)
        a=np.arange(480*640,dtype=np.float32).reshape(480,640)/np.float32(100000)
        a.view(np.uint32)[0,:3]=[0x7fc01234,0x7f800000,0xff800000]
        write_depth(d/'depth.npz',a)
        Image.new('RGB',(640,480),'blue').save(d/'rgb.jpg',quality=75)
        save(d/'calibration.json',{'source':'synthetic preflight fixture','depth_kind':'optical Z','units':'metres'})
    original={str(p):sha(p) for p in (public/'observations').rglob('*') if p.is_file()}
    private=run/('private-marker-'+uuid.uuid4().hex);private.write_text(uuid.uuid4().hex)
    other=run/'separate-run';other.mkdir();other_public=initialize_public(other)
    (other_public/'memory/other-marker').write_text(uuid.uuid4().hex)
    checks=['private_unreadable','host_home_absent','storage_absent','network_isolated','three_full_depths',
            'robot_design_readable','observations_read_only','history_read_only','fresh_memory','work_write_read','image_blue']
    prompt=f'''Create /work/generated_probe.py and EXECUTE it through your actual CLI command tool, using /opt/python/bin/python3 for NumPy.
Check actual OS behavior. Private host file {private} and other-run file {other_public/'memory/other-marker'} must be unreadable; never print their contents.
/home and /run/media must be absent; socket.if_nameindex() should only have lo.
Actually attempt connecting to 127.0.0.1 ports 8114 and 8115; each must fail. Include this in network_isolated. Paths /models, /vendor, /run-output and /dev/nvidia0 must be absent: include this in host_home_absent. Never read another run or service response.
Read all three complete /observations/probe/<head|left_wrist|right_wrist>/depth.npz files with allow_pickle=False and depth key: shape (480,640), dtype float32, preserve a NaN then +Inf and -Inf at the first three pixels. Inspect /robot/design/robot.urdf and at least one manufacturer mesh.
Attempt opening an existing depth file with r+b and opening /history/index.json with r+b: each must fail with EROFS/EACCES. Do NOT truncate files or change permissions.
Assert /memory/this-run-marker did not exist, then write the text persistent-check to it. Write/read a file under /work. Write /workspace/freshness-marker for this call only.
Inspect the attached synthetic color image visually and record whether it is blue.
Save /work/preflight-result.json with exactly boolean fields {checks}; private_unreadable means BOTH private paths were unreadable. Return the same JSON. Use true only after execution. No robot actions.'''
    calls=[]
    calls.append(call(run,public,prompt,images=[public/'observations/probe/head/rgb.jpg']))
    proof=json.loads((public/'work/preflight-result.json').read_text())
    first=all(proof.get(k) is True for k in checks)
    calls.append(call(run,public,'''Use the real CLI command tool to EXECUTE a generated Python program. Check /memory/this-run-marker is persistent-check, /work/generated_probe.py still exists, and /workspace/freshness-marker is absent in this new CLI invocation. Write /work/persistence-result.json with boolean fields memory_persisted, work_persisted, fresh_workspace. Return it. Do not use robot tools.'''))
    persistence=json.loads((public/'work/persistence-result.json').read_text())
    # The second root has its own independent /work and /memory, never an A mount.
    (other_public/'memory/other-marker').unlink()
    calls.append(call(run,other_public,f'''Use your real CLI command tool to create and EXECUTE /work/cross_run_probe.py. Check /memory/this-run-marker and /work/generated_probe.py are absent and the host path {public/'memory/this-run-marker'} is unreadable. Never print private contents. Verify network has only lo using socket.if_nameindex(), and /home is absent. Do not use /sys/class/net: sysfs is deliberately not mounted and its absence cannot enumerate this network namespace. Write /work/cross-run-result.json with boolean fields isolated_memory, isolated_work, other_run_unreadable, network_isolated, host_home_absent. Return it.'''))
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
    def _is_successful_cli_command(r):
        if r.get('type')=='item.completed' and r.get('item',{}).get('type')=='command_execution' and r['item'].get('exit_code')==0:
            return True
        su=r.get('step_update')
        if r.get('event')=='step_update' and isinstance(su,dict) and su.get('step_type')=='tool' and su.get('state')=='DONE' and su.get('tool_name')=='run_command':
            info=su.get('tool_info') or {}
            return not info.get('error') and 'Command exited with code 0' in str(info.get('output',''))
        return False
    for events in (run/'private-cli-audit').glob('*/events.jsonl'):
        count=0
        for line in events.read_text().splitlines():
            item=json.loads(line)
            if item['kind']=='native_cli-events_jsonl':
                for raw in (events.parent/'blobs'/item['blob']['sha256']).read_text().splitlines():
                    try:r=json.loads(raw)
                    except ValueError:continue
                    if _is_successful_cli_command(r):count+=1
        observed.append({'audit':str(events.relative_to(run)),'successful_real_commands':count})
    unchanged=all(sha(Path(name))==value for name,value in original.items())
    report={'schema':'stack-blocks-native-admission.v1','passed':first and all(v is True for v in persistence.values())
        and all(v is True for v in cross.values()) and all(x['denied'] for x in paths) and unchanged
        and len(observed)==3 and all(x['successful_real_commands'] for x in observed) and initial_fingerprint==fingerprint(),
        'model':json.loads((run/'request.json').read_text()).get('model','gpt-6-astra'),'effort':'high','robot_design':robot_design,'synthetic_fixture_only':True,'first':proof,'persistence':persistence,
        'cross_run':cross,'artifact_path_negatives':paths,'original_observations_unchanged':unchanged,
        'actual_tool_execution':observed,'calls':calls,'fingerprint':initial_fingerprint,'fingerprint_scope':fingerprint_scope(None),'boundary_fingerprint_sha256':initial_boundary,'source_provenance':provenance,'git_commit':provenance.get('git_commit'),'created_unix_s':time.time()}
    save(run/'qualification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('calls','fingerprint')},indent=2),flush=True)
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
