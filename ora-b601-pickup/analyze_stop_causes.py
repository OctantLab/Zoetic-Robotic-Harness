"""Offline per-action diagnosis; historical missing telemetry remains unknown."""
import argparse
from collections import Counter
from collections import defaultdict
import gzip
import json
from pathlib import Path
from drive_diagnostics import explain


def analyze(run):
    live={}
    path=run/'private-drive-diagnostics/actions.jsonl'
    if path.exists():
        live={v['action_id']:v for v in map(json.loads,path.read_text().splitlines())}
    samples=defaultdict(list);contacts=defaultdict(list)
    telemetry=run/'private-drive-diagnostics/physics.jsonl.gz'
    if telemetry.exists():
        with gzip.open(telemetry,'rt') as stream:
            for line in stream:
                row=json.loads(line)
                (samples if row['kind']=='physics' else contacts)[row['action_id']].append(row)
    rows=[]
    for path in sorted((run/'receipts').glob('action-*.json')):
        receipt=json.loads(path.read_text())
        row=live.get(receipt['action_id'],explain(receipt))
        aid=receipt['action_id']
        if samples[aid] or contacts[aid]:
            row=explain(receipt,samples[aid],contacts[aid],contact_available=row.get('contact_reporting_active',False))
            row['contact_callback_association_note']='Callbacks may arrive after a segment; last_segment_unverified is not an exact contact timestamp or causal label.'
        row.update(receipt_file=str(path),native_actions=receipt.get('native_actions'),
                   simulation_seconds=(receipt.get('physics_steps',0)*.004),
                   execution_status=receipt.get('execution_status'),failure_code=receipt.get('failure_code'),
                   target_arms=receipt.get('target_arms'),
                   telemetry_available=receipt['action_id'] in live)
        rows.append(row)
    return {'run':str(run.resolve()),'host_only':True,'do_not_feed_to_policy':True,
            'failure_counts':dict(Counter(v['failure_code'] or v['execution_status'] for v in rows)),
            'set_gripper_actions':sum(v['action']=='set_gripper' for v in rows),'actions':rows}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(analyze(args.run),ensure_ascii=False,indent=2))
