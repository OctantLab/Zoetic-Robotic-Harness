"""Preserve the restricted numeric worker's grammar and fork isolation,
while explicitly carrying this run's storage bindings into its subprocess.
"""
import json,os,select,subprocess,sys
from formal_io import ROOT,save


def install(run):
    from ora.agent.tools import compute
    from ora.agent.tools.robot import ToolError
    from bootstrap import PROCESS_PATHS
    original=compute.RestrictedComputeRuntime
    class BoundCompute(original):
        def _ensure_worker(self):
            if self._process is not None and self._process.poll() is None:return self._process
            environment={key:os.environ[key] for key,_ in PROCESS_PATHS if key in os.environ}
            environment.update({key:os.environ[key] for key in ('ISAAC_EXPERIMENT_DATA_ROOT','ISAAC_EXPERIMENT_BACKING_FILE') if key in os.environ})
            home=run/'runtime/compute-home';home.mkdir(exist_ok=True)
            environment.update(PATH=os.environ.get('PATH','/usr/bin:/bin'),HOME=str(home),
                OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1')
            with (run/'runtime/compute-worker.log').open('a') as stderr:
                process=subprocess.Popen([sys.executable,'-B','-m','ora.agent.tools.compute','--worker'],
                    cwd=ROOT/'ORA',env=environment,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,text=True,bufsize=1)
            if not select.select([process.stdout],[],[],15)[0] or process.stdout.readline().strip()!='{"ready": true}':
                process.kill();process.wait();raise ToolError('numeric worker failed to start',code='internal_tool_error',retryable=False)
            self._process=process
            save(run/'compute-worker-binding.json',{'pid':process.pid,'environment':environment,
                'cwd':str(ROOT/'ORA'),'grammar_and_fresh_fork_unchanged':True})
            return process
    compute.RestrictedComputeRuntime=BoundCompute
