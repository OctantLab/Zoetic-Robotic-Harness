"""Host-only unit regression proof for stack_blocks_by_language (reproduces the qa-* format)."""
import ast,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path('/srv/zrh');HERE=ROOT/'work/ora-task-compat/stack_blocks_by_language'
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import new_run
from bootstrap import bind_process_paths
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=new_run('ora-task-compat/stack_blocks_by_language','qa');paths=bind_process_paths(r/'runtime')
env=dict(os.environ);env['PYTHONPATH']=os.pathsep.join((str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup'),str(HERE),str(ROOT/'work')))
tests=[]
for name in ('test_repairs.py','test_admission.py','test_reference_profile.py','test_native_fixtures.py','test_controller_metadata.py','test_model_standoff.py'):
    path=HERE/name;log=r/(name+'.log')
    with log.open('w') as f:ret=subprocess.run([sys.executable,'-B',str(path)],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=str(HERE))
    tests.append({'script':str(path),'sha256':sha(path),'exit_code':ret.returncode,'log':str(log)})
syntax=True
for p in HERE.glob('*.py'):
    try:ast.parse(p.read_text(),filename=str(p))
    except SyntaxError:syntax=False
shutil.copyfile(__file__,r/'runner-lang_unit_qa.py')
proof={'passed':syntax and all(t['exit_code']==0 for t in tests),'syntax_all_passed':syntax,'tests':tests,'llm_called':False,
       'storage_paths':paths,'runner':str(r/'runner-lang_unit_qa.py')}
tmp=r/'qualification.json.tmp';tmp.write_text(json.dumps(proof,indent=2));tmp.replace(r/'qualification.json')
print(r,proof['passed'],[(Path(t['script']).name,t['exit_code']) for t in tests])
