"""Task-owned on-demand model processes; no host service or other-run mount."""
import hashlib,json,os,subprocess,time,uuid
from pathlib import Path
from formal_io import HERE,ROOT,save,sha

MODEL_SOURCE=ROOT/'ora-runtime/sources/cap-x/capx/third_party'


def verify_sources():
    from ora.agent.model_services.resident import _require_git_source,SAM3_SOURCE_COMMIT,CONTACT_SOURCE_COMMIT
    _require_git_source(MODEL_SOURCE/'sam3',SAM3_SOURCE_COMMIT)
    _require_git_source(MODEL_SOURCE/'contact_graspnet_pytorch',CONTACT_SOURCE_COMMIT)


class Response:
    def __init__(self,value):self.value=value
    def raise_for_status(self):pass
    def json(self):return self.value


class Transport:
    def __init__(self,run,family):self.run=run;self.family=family
    def close(self):pass
    def post(self,url,*,json):
        from urllib.parse import urlsplit
        route=urlsplit(url).path
        routes={'sam3':('/v1/segment-point','/v1/segment-points','/v1/ground-text'), 'grasp':('/v1/grasp-proposals',)}
        if route not in routes[self.family]:raise ValueError('model route not allowed')
        if os.environ.get('B601_TASK_GPU_LOCK_OWNER')!=self.run.name:raise RuntimeError('model request requires task GPU ownership')
        verify_sources()
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if free<(6000 if self.family=='sam3' else 2500):raise RuntimeError('insufficient free GPU memory for isolated model request')
        request=self.run/'model-requests'/uuid.uuid4().hex;request.mkdir(parents=True,mode=0o700)
        output=request/'output';output.mkdir(mode=0o700)
        save(request/'input.json',{'family':self.family,'route':route,'payload':json})
        cmd=['bwrap','--die-with-parent','--unshare-all','--new-session','--clearenv']
        for path in ('/usr','/lib','/lib64','/sys'):
            if Path(path).exists():cmd+=['--ro-bind',path,path]
        cmd+=['--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/etc']
        if Path('/etc/ld.so.cache').exists():cmd+=['--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache']
        for path in sorted(Path('/dev').glob('nvidia*')):cmd+=['--dev-bind',str(path),str(path)]
        binds=[(ROOT/'ora-runtime/envs/perception','/opt/env'),(ROOT/'.tools/python/cpython-3.11-linux-x86_64-gnu','/opt/python'),(ROOT/'ORA/ora','/source/ora'),
            (MODEL_SOURCE/'sam3','/vendor/sam3'),(MODEL_SOURCE/'contact_graspnet_pytorch','/vendor/grasp'),
            (ROOT/'ora-runtime/models/sam3.pt','/models/sam3.pt'),
            (MODEL_SOURCE/'contact_graspnet_pytorch/checkpoints/contact_graspnet/checkpoints/model.pt','/models/grasp.pt'),
            (MODEL_SOURCE/'contact_graspnet_pytorch/checkpoints/contact_graspnet/config.yaml','/models/config.yaml'),
            (HERE/'model_worker.py','/entry/worker.py'),(request/'input.json','/input.json')]
        for source,dest in binds:cmd+=['--ro-bind',str(source),dest]
        cmd+=['--bind',str(output),'/run-output','--chdir','/run-output',
              '--setenv','PATH','/opt/python/bin:/usr/bin:/bin','--setenv','PYTHONPATH','/source:/opt/env/lib/python3.11/site-packages',
              '--setenv','LD_LIBRARY_PATH','/opt/python/lib',
              '--setenv','PYTHONDONTWRITEBYTECODE','1','--setenv','CUDA_VISIBLE_DEVICES','0',
              '/opt/python/bin/python3.11','-B','/entry/worker.py']
        save(request/'launch.json',{'command':cmd,'free_gpu_MiB':free,'input_sha256':sha(request/'input.json'),'worker_sha256':sha(HERE/'model_worker.py')})
        started=time.monotonic()
        with (request/'worker.log').open('w') as log:
            p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=240)
        save(request/'status.json',{'exit_code':p.returncode,'seconds':time.monotonic()-started})
        if p.returncode:raise RuntimeError('isolated model worker failed; host diagnostic retained')
        boundary=__import__('json').loads((output/'boundary.json').read_text())
        if not boundary['passed']:raise RuntimeError('model boundary not verified')
        return Response(__import__('json').loads((output/'response.json').read_text()))


class Backend:
    """Expose exactly the numerical API; construction never loads a GPU model."""
    def __init__(self,run,family):
        from ora.agent.tools.grasp import Sam3ApiSegmenter,ContactGraspNetApiProposer
        if family=='sam3':self.inner=Sam3ApiSegmenter()
        elif family=='grasp':
            from b601_tools import B601_TOPDOWN_PROFILE,B601_COMPILER_IDENTITIES
            standoff=float(B601_TOPDOWN_PROFILE['pregrasp_standoff_m'])
            if not .005<=standoff<=min(c['maximum_approach_m'] for c in B601_COMPILER_IDENTITIES.values()):
                raise ValueError('B601 proposal standoff exceeds its compiler limit')
            # The generic client defaults to 80 mm; B601 admits at most 50 mm.
            # Match its frozen 40 mm approach profile without relaxing the gate.
            self.inner=ContactGraspNetApiProposer(hover_offset_m=standoff)
        else:raise ValueError('unknown model family')
        self.inner._client.close();object.__setattr__(self.inner,'_client',Transport(run,family))
        self.backend_id='isolated_'+self.inner.backend_id;self.backend_version='v1'
    def configuration(self):return {**self.inner.configuration(),'transport':'per-request network-isolated model process','endpoint':'none'}
    def require_ready(self):
        # This backend has no resident HTTP service to health-check. Validate
        # local launch prerequisites; loading/inference remains independently
        # checked in each isolated request, never claimed by this readback.
        import shutil
        verify_sources()
        family=self.inner._client.family
        files=[HERE/'model_worker.py',ROOT/'.tools/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11']
        files += [ROOT/'ora-runtime/models/sam3.pt'] if family=='sam3' else [
            MODEL_SOURCE/'contact_graspnet_pytorch/checkpoints/contact_graspnet/checkpoints/model.pt',
            MODEL_SOURCE/'contact_graspnet_pytorch/checkpoints/contact_graspnet/config.yaml']
        if not shutil.which('bwrap') or any(not p.is_file() or p.stat().st_size==0 for p in files):
            raise RuntimeError('isolated model launch prerequisite missing')
        return {'backend_id':self.backend_id,'transport':'per-request network-isolated model process',
            'source_and_files_verified':True,'resident_model_loaded':False,'inference_verified':False,
            'readiness_scope':'local launch prerequisites only; actual inference checked per request'}
    def segment(self,**kwargs):return self.inner.segment(**kwargs)
    def segment_points(self,**kwargs):return self.inner.segment_points(**kwargs)
    def ground(self,**kwargs):return self.inner.ground(**kwargs)
    def propose(self,**kwargs):return self.inner.propose(**kwargs)
    def close(self):self.inner.close()
