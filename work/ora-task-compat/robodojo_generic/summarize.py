"""CPU-only final inventory of this task's compatibility evidence."""
from pathlib import Path
import argparse
import gzip
import json
import sys
from collections import Counter
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('runs',type=Path,nargs='+');args=p.parse_args()
    out=require_data_path(args.output);reports=[]
    for supplied in args.runs:
        run=require_data_path(supplied);result=read(run/'result.json',{})
        config=read(run/'config.json',{});workspace=read(run/'workspace-summary.json',{})
        coverage=workspace.get('coverage',[])
        blocks=[x for x in coverage if x['site'].startswith('block_')]
        stacks={}
        for row in coverage:
            if row['site'].startswith('empty_stack_'):
                key=row['site'].rsplit('_level_',1)[0]
                stacks.setdefault(key,[]).append(row)
        physical_contacts=read(run/'private-block-contact-samples.json',[])
        pairs=Counter((x['actor0'],x['actor1']) for x in physical_contacts)
        forces=[c['normal_force_N'] for x in physical_contacts for c in x['contacts']]
        snap=read(run/'initial-snapshot.json',{})
        all_links=snap.get('all_link_fabric_vs_physx',[])
        robot_contact_min=None;robot_contact_count=0
        path=run/'private-drive-diagnostics/physics.jsonl.gz'
        if path.exists():
            with gzip.open(path,'rt') as stream:
                for line in stream:
                    row=json.loads(line)
                    if row.get('kind')=='contact':
                        for contact in row.get('contacts',[]):
                            sep=contact.get('separation_m')
                            if sep is not None:
                                robot_contact_min=sep if robot_contact_min is None else min(robot_contact_min,sep)
                                robot_contact_count+=1
        reports.append({'run':str(run),'layout_id':config.get('layout_id',0),'quick':config.get('compat_quick',False),
            'profile':{key:config.get(key) for key in ('correct_table_proxy','support_base_contact')},
            'launch':read(run/'launch-status.json'),'completed':result.get('completed',False),
            'checks':result.get('checks',{}),'errors':result.get('errors',[]),
            'task_workspace_necessary_coverage':{'all_block_contact_and_80mm_hover_sites_have_admitted_arm':all(row['admitted_path_arms'] for row in blocks) if blocks else None,
                'complete_three_level_stack_regions':[key for key,rows in stacks.items() if len(rows)==6 and all(row['admitted_path_arms'] for row in rows)],
                'probe_count_arm_site_height':workspace.get('probe_count'),
                'coverage_row_count':len(coverage),
                'scope':'same-run private IK and existing robot path screens, including virtual hover staging where recorded; no physical grasp or loaded execution'},
            'all_link_fabric_vs_physx':{'link_count':len(all_links),'passed':all(x['passed'] for x in all_links) if all_links else None,
                'max_position_error_m':max((x['position_error_m'] for x in all_links),default=None),
                'max_rotation_error_rad':max((x['rotation_error_rad'] for x in all_links),default=None)},
            'block_contact_pairs':[{'actor0':pair[0],'actor1':pair[1],'events':count} for pair,count in pairs.items()],
            'reported_block_normal_force_range_N':[min(forces),max(forces)] if forces else None,
            'robot_contact_sample_count':robot_contact_count,'robot_minimum_reported_separation_m':robot_contact_min,
            'model_exclusion':read(run/'model-exclusion.json'),'video_manifest_exists':(run/'video-manifest.json').exists(),
            'source':read(run/'source-manifest.json',{})})
    value={'host_only':True,'not_policy_memory':True,'task':'stack_blocks','runs':reports,
        'formal_cli_ready':False,'task_success_evaluated':False,
        'limits':['only eval_seed 0 layouts 0, 2, 8 received live GPU scene tests; 165 source layouts received CPU audit',
            'initial fixed-midheight workspace probes can fail; later contact-height/tilt and virtual hover-staging probes are separate runs, not overwritten results',
            'planning table top matches physical table only in runs whose planning_table_proxy check passed',
            'fixed-base/table exception applies only to table-only world cost; all original spheres remain in self/inter-arm screening',
            'frozen-open planning fingers are not live contact geometry',
            'no complete scene or carried-object collision model and no continuous collision certificate',
            'native compatibility RGB-D is 640x480; formal project 1280x960 sensor/output contract is not qualified by these runs',
            'physical grasp, loaded transfer, release and stack stability not executed',
            'formal native tool and private marker isolation preflight not run',
            'contact samples do not certify continuous collision or unobserved pairs']}
    temp=out/'compatibility-report.json.tmp';temp.write_text(json.dumps(value,indent=2,ensure_ascii=False));temp.replace(out/'compatibility-report.json')
    print(json.dumps([{k:r[k] for k in ('run','layout_id','completed','task_workspace_necessary_coverage','all_link_fabric_vs_physx','reported_block_normal_force_range_N','robot_minimum_reported_separation_m')} for r in reports],indent=2))


if __name__=='__main__':main()
