"""Scope physical-proof reuse explicitly; new full integration is tested by smoke."""
import argparse,ast,json,os,subprocess,sys,time
from pathlib import Path
from formal_io import HERE,ROOT,sha,save
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA')]
from isaac_storage import new_run
from storage_paths import install
install()
from bootstrap import bind_process_paths
from formal_cli import fingerprint


def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--models',type=Path,required=True);a=p.parse_args()
    r=new_run('ora-task-compat/stack_blocks_by_language','integration-qualification');paths=bind_process_paths(r/'runtime')
    baseline=json.loads(a.baseline.read_text());models=json.loads(a.models.read_text());current=fingerprint()
    allowed={str(HERE/n) for n in ('POLICY_MANUAL.txt','formal_cli.py','formal_tools.py','formal_worker.py','launch_formal.py','qualify_native_cli.py')}
    changed=[k for k,v in baseline['fingerprint'].items() if current.get(k)!=v]
    tests=[]
    test_paths=[HERE/name for name in ('test_repairs.py','test_admission.py','test_reference_profile.py','test_native_fixtures.py','test_controller_metadata.py','test_model_standoff.py')]
    test_paths.append(ROOT/'work/ora-b601-pickup/test_b601_topdown.py')
    test_env=dict(os.environ)
    test_env['PYTHONPATH']=os.pathsep.join((str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup'),str(HERE),test_env.get('PYTHONPATH','')))
    for path in test_paths:
        with (r/(path.name+'.log')).open('w') as log:ret=subprocess.run([sys.executable,'-B',str(path)],stdout=log,stderr=subprocess.STDOUT,env=test_env)
        tests.append({'script':str(path),'exit_code':ret.returncode,'sha256':sha(path)})
    for path in HERE.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    checks={'previous_physical_acceptance':baseline['passed'] is True,'all_motion_sensor_and_isolation_sources_unchanged':set(changed)<=allowed,
        'new_model_inference_and_boundary':models['passed'] is True,'model_sources_current':all(sha(Path(n))==v for n,v in models['sources'].items()),
        'unit_regressions':all(x['exit_code']==0 for x in tests)}
    proof={'passed':all(checks.values()),'checks':checks,'tests':tests,'fingerprint':current,'changed_prior_files':changed,
        'baseline':str(a.baseline.resolve()),'model_proof':str(a.models.resolve()),'storage_paths':paths,
        'scope':'unchanged physical controller plus unit/model-process checks; integrated current tools require next real CLI simulator smoke',
        'formal_ready':False,'created_unix':time.time()}
    save(r/'qualification.json',proof);print(r,flush=True);print(json.dumps(checks),flush=True)
    if not proof['passed']:raise SystemExit(1)


if __name__=='__main__':main()
