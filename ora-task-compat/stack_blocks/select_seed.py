"""One host-only uniform draw; never supplied to policy or model services."""
import hashlib,json,re,secrets,sys,time
from formal_io import ROOT,save
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import new_run

if __name__=='__main__':
    folder=ROOT/'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0'
    paths={int(m.group(1)):p for p in folder.glob('stack_blocks_*.json')
           if (m:=re.fullmatch(r'stack_blocks_(\d+)\.json',p.name))}
    ids=sorted(paths)
    if not ids:raise RuntimeError('no native layouts')
    seed=secrets.choice(ids)
    run=new_run('ora-task-compat/stack_blocks','model-integration-selection')
    save(run/'seed-selection.json',{'task':'stack_blocks','selection_rule':'uniform available native layout IDs, one draw, no result-based reselection',
        'eligible_native_ids':ids,'native_environment_seed':seed,'eval_seed_directory':0,
        'layout_sha256':hashlib.sha256(paths[seed].read_bytes()).hexdigest(),'selected_at':time.time(),
        'policy_exposure':False})
    print(run/'seed-selection.json')
