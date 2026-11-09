"""Task-owned on-demand model processes; no host service or other-run mount."""
import json as _json
import hashlib,json,os,subprocess,time,uuid,threading
from pathlib import Path
from formal_io import HERE,ROOT,save,sha

MODEL_SOURCE=ROOT/'ora-runtime/sources/cap-x/capx/third_party'
REQUEST_LOCK=threading.Lock()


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
        import fcntl
        from gpu_lease import MODEL_LOAD_LOCK
        import budget
        queued=time.monotonic()
        with REQUEST_LOCK, MODEL_LOAD_LOCK.open('a') as shared:
            fcntl.flock(shared,fcntl.LOCK_EX)
            budget.credit(time.monotonic()-queued,'model_load_lock_queue',family=self.family)
            return self._post(url,json=json)

    def _post(self,url,*,json):
        from urllib.parse import urlsplit
        route=urlsplit(url).path
        routes={'sam3':('/v1/segment-point','/v1/segment-points','/v1/ground-text'), 'grasp':('/v1/grasp-proposals',)}
        if route not in routes[self.family]:raise ValueError('model route not allowed')
        from gpu_lease import assert_owned,memory
        assert_owned(self.run)
        verify_sources()
        need=8192 if self.family=='sam3' else 2500
        # Parallel runs: wait (bounded) for transient usage to fall instead of
        # failing the policy's tool call; the requirement itself is unchanged.
        import time as _time
        waited=0
        before=memory();free=before['free_MiB']
        while free<need and waited<180:
            _time.sleep(10);waited+=10;before=memory();free=before['free_MiB']
        if waited:
            import budget;budget.credit(waited,'gpu_memory_wait',family=self.family)
            with (self.run/'model-memory-waits.jsonl').open('a') as log:log.write(_json.dumps({'family':self.family,'waited_s':waited,'free_MiB':free,'need_MiB':need})+'\n')
        if free<need:raise RuntimeError('insufficient free GPU memory for isolated model request')
        request=self.run/'model-requests'/uuid.uuid4().hex;request.mkdir(parents=True,mode=0o700)
        output=request/'output';output.mkdir(mode=0o700)
        marker=self.run/'private-model-marker'
        if not marker.exists():marker.write_text(uuid.uuid4().hex)
        previous=sorted((self.run/'model-requests').glob('*/output/isolation-marker'))
        save(request/'input.json',{'family':self.family,'route':route,'payload':json,
            'denied_paths':[str(marker),str(ROOT/'AGENTS.md'),str(ROOT/'ora-runtime/robodojo-runtime/assets'),
                            *[str(p) for p in previous[-2:]]]})
        cmd=['bwrap','--die-with-parent','--unshare-all','--new-session','--cap-drop','ALL','--clearenv']
        for path in ('/usr','/lib','/lib64'):
            if Path(path).exists():cmd+=['--ro-bind',path,path]
        cmd+=['--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/etc']
        if Path('/etc/ld.so.cache').exists():cmd+=['--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache']
        for path in sorted(Path('/dev').glob('nvidia*')):cmd+=['--dev-bind',str(path),str(path)]
        binds=[(ROOT/'ora-runtime/envs/perception','/opt/env'),(ROOT/'.tools/python/cpython-3.11-linux-x86_64-gnu','/opt/python'),
            (ROOT/'ORA/ora/agent/model_services','/source/ora/agent/model_services'),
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
        save(request/'launch.json',{'command':cmd,'gpu_before':before,'input_sha256':sha(request/'input.json'),'worker_sha256':sha(HERE/'model_worker.py')})
        started=time.monotonic()
        code=None;error=None
        try:
            with (request/'worker.log').open('w') as log:
                p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=360)
            code=p.returncode
        except subprocess.TimeoutExpired:error='model_request_timeout'
        except OSError:error='model_launch_failed'
        finally:
            save(request/'status.json',{'exit_code':code,'error':error,'terminal':True,
                'seconds':time.monotonic()-started,'gpu_after':memory(),
                'process_unloaded':code is not None or error=='model_request_timeout'})
        if error or code:raise RuntimeError('isolated model worker failed; host diagnostic retained')
        boundary=__import__('json').loads((output/'boundary.json').read_text())
        if not boundary['passed']:raise RuntimeError('model boundary not verified')
        save(request/'response-integrity.json',{'response_sha256':sha(output/'response.json'),
             'boundary_sha256':sha(output/'boundary.json')})
        return Response(__import__('json').loads((output/'response.json').read_text()))


class Backend:
    """Expose exactly the numerical API; construction never loads a GPU model."""
    def __init__(self,run,family,profile=None):
        from ora.agent.tools.grasp import Sam3ApiSegmenter,ContactGraspNetApiProposer
        kind=(profile or {}).get('grasp_backend','b601_oblique')
        if family=='sam3':self.inner=Sam3ApiSegmenter()
        elif family=='grasp' and kind=='x5_topdown':
            # Native ARX X5: the same fused family ORA's own runtime builds (learned CGN + X5 public-RGB-D top-down).
            from ora.agent.tools import x5_topdown
            self.inner=ContactGraspNetApiProposer(hover_offset_m=float(x5_topdown.PROFILE['pregrasp_standoff_m']))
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
        if family=='grasp' and kind=='x5_topdown':
            from ora.agent.tools.grasp import AlohaHybridGraspProposer
            from ora.agent.tools import x5_topdown
            self.inner=AlohaHybridGraspProposer(contact_backend=self.inner,backend_id=x5_topdown.HYBRID_BACKEND_ID)
        elif family=='grasp':
            # Supplying a backend bypasses the ToolRuntime's default hybrid
            # construction. Restore sensor-only geometric proposals and extend
            # their approach orientations; the learned CGN request remains
            # mandatory, never a fallback.
            from ora.agent.tools.grasp import AlohaHybridGraspProposer,PcaTopDownGraspProposer
            from oblique_candidates import ObliqueTopDownProposer
            self.inner=AlohaHybridGraspProposer(contact_backend=self.inner,
                topdown_backend=ObliqueTopDownProposer(PcaTopDownGraspProposer(hover_offset_m=standoff)),
                backend_id='contact_graspnet_plus_b601_rgbd_oblique')
        self.backend_id='isolated_'+self.inner.backend_id;self.backend_version='v1'
    def configuration(self):return {**self.inner.configuration(),'transport':'per-request network-isolated model process','endpoint':'none'}
    def segment(self,**kwargs):return self.inner.segment(**kwargs)
    def segment_points(self,**kwargs):return self.inner.segment_points(**kwargs)
    def ground(self,**kwargs):return self.inner.ground(**kwargs)
    def propose(self,**kwargs):return self.inner.propose(**kwargs)
    def close(self):self.inner.close()
