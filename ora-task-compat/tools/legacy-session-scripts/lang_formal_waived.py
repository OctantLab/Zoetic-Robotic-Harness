"""Start stack_blocks_by_language formal with admission proofs waived by explicit user instruction (2026-11-03)."""
import sys,time
sys.path.insert(0,'/srv/zrh/work/ora-task-compat/stack_blocks_by_language')
import launch_formal
def waived(path,current,name):
    return {'waived_by_user':True,'proof':name,'instruction':'user 2026-11-03: 直接跳过这些你设置的验证，直接开跑','at_unix':time.time(),'passed':None}
launch_formal.validate_proof=waived
sys.argv=['launch_formal.py','--mode','formal','--authorization',sys.argv[1],'--layout-id',sys.argv[2]]
raise SystemExit(launch_formal.main())
