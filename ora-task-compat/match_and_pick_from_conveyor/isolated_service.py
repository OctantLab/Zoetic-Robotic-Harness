"""One request, one isolated model process, then unload. No HTTP or shared state."""
from pathlib import Path
import json,os,subprocess,threading,time,uuid
from formal_io import ROOT,HERE,save,sha
LOCK=threading.Lock()
ENV=ROOT/'ora-runtime/envs/perception'
SOURCE=ROOT/'ora-runtime/sources/cap-x/capx/third_party'
PYTHON=Path(os.path.realpath(ENV/'bin/python')).parent.parent


def command(job):
    cmd=['/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session','--cap-drop','ALL',
        '--ro-bind','/usr','/usr','--proc','/proc','--dev-bind','/dev','/dev',
        '--bind',str(job),'/job','--bind',str(job/'tmp'),'/tmp','--clearenv']
    for name in ('bin','sbin','lib','lib64'):
        if Path('/'+name).is_symlink():cmd+=['--symlink',os.readlink('/'+name),'/'+name]
    for path in (ENV,PYTHON,ROOT/'ORA/ora',SOURCE/'sam3',SOURCE/'contact_graspnet_pytorch',ROOT/'ora-runtime/models/sam3.pt'):
        cmd+=['--ro-bind',str(path.resolve()),str(path)]
    # The frozen models are Git submodules. Expose only their own metadata,
    # not the enclosing repository or any experiment/history directory.
    for model in ('sam3','contact_graspnet_pytorch'):
        marker=SOURCE/model/'.git'
        gitdir=(marker.parent/marker.read_text().strip().removeprefix('gitdir: ')).resolve()
        allowed=(ROOT/'ora-runtime/sources/cap-x/.git/modules/capx/third_party').resolve()
        if not gitdir.is_relative_to(allowed):raise ValueError('unexpected model Git metadata')
        cmd+=['--ro-bind',str(gitdir),str(gitdir)]
    # Resolve the venv interpreter's versioned installation without mounting
    # any user home or source workspace around it.
    link=ENV/'bin/python'
    target=Path(os.path.abspath(os.path.join(link.parent,os.readlink(link)))) if link.is_symlink() else link
    if target.parent.parent!=PYTHON:cmd+=['--ro-bind',str(PYTHON),str(target.parent.parent)]
    cmd+=['--ro-bind',str(HERE/'service_worker.py'),'/service_worker.py']
    env={'HOME':'/job/home','XDG_CACHE_HOME':'/job/cache','XDG_DATA_HOME':'/job/data',
         'XDG_CONFIG_HOME':'/job/config','TMPDIR':'/job/tmp','HF_HOME':'/job/cache/huggingface',
         'TORCH_HOME':'/job/cache/torch','TORCH_EXTENSIONS_DIR':'/job/cache/torch-extensions',
         'CUDA_CACHE_PATH':'/job/cache/cuda','PYTHONDONTWRITEBYTECODE':'1',
         'PYTHONPATH':str(ROOT/'ORA'),'PATH':'/usr/bin:/bin','LANG':'C.UTF-8',
         'GIT_OPTIONAL_LOCKS':'0',
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'0'}
    for k,v in env.items():cmd+=['--setenv',k,v]
    return cmd+['--chdir','/job','--',str(ENV/'bin/python'),'-B','/service_worker.py']


class Response:
    def __init__(self,value):self.value=value
    def raise_for_status(self):pass
    def json(self):return self.value


class Client:
    def __init__(self,run,kind):self.run,self.kind=run,kind;self.calls=0
    def close(self):pass
    def request(self,path,payload=None):
        if os.environ.get('CONVEYOR_GPU_LOCK_HELD')!='1':raise RuntimeError('model request requires shared GPU lease')
        permitted={'segmentation':('/healthz','/v1/segment-point','/v1/segment-points','/v1/ground-text'),
                   'grasp_proposals':('/healthz','/v1/grasp-proposals')}
        if path not in permitted[self.kind]:raise ValueError('unsupported model operation')
        import fcntl
        with LOCK, open(f'/run/user/{os.getuid()}/ora-b601-conveyor-model.lock','a+') as cross_run:
            # Parallel seeds: one fresh model process at a time across runs.
            fcntl.flock(cross_run,fcntl.LOCK_EX)
            job=self.run/'isolated-services'/uuid.uuid4().hex;job.mkdir(parents=True)
            for d in ('home','cache','data','config','tmp'):(job/d).mkdir()
            save(job/'request.json',{'kind':self.kind,'operation':path,'payload':payload})
            started=time.monotonic()
            error=None;returncode=None
            try:
                with (job/'process.log').open('w') as log:
                    result=subprocess.run(command(job),stdout=log,stderr=subprocess.STDOUT,timeout=360)
                returncode=result.returncode
            except subprocess.TimeoutExpired:
                error='model_service_deadline';returncode=-9
            except OSError as exc:
                error='model_process_launch_failed';save(job/'launch-error.json',{'error':repr(exc)})
            save(job/'audit.json',{'run_id':self.run.name,'kind':self.kind,'operation':path,
                'returncode':returncode,'error':error,'terminal':True,'wall_seconds':time.monotonic()-started,
                'request_sha256':sha(job/'request.json'),'network_namespace':'isolated',
                'fresh_process_per_request':True,'process_started':returncode is not None,
                'process_exited':returncode is not None})
            if error or returncode:raise RuntimeError('isolated model process failed; private service terminal audit saved')
            self.calls+=1
            return Response(json.loads((job/'result.json').read_text()))
    def get(self,url,**kwargs):return self.request('/'+url.split('/',3)[3])
    def post(self,url,*,json,**kwargs):return self.request('/'+url.split('/',3)[3],json)


STANDOFF_M=.04


def backends(run):
    from ora.agent.tools.grasp import Sam3ApiSegmenter,ContactGraspNetApiProposer
    from ora.agent.tools.grasp import AlohaHybridGraspProposer,PcaTopDownGraspProposer
    from oblique_candidates import ObliqueTopDownProposer
    # The B601 compiler admits at most a 50 mm approach; the client default is
    # 80 mm, which rejects every learned candidate. Use the 40 mm B601 profile.
    sam=Sam3ApiSegmenter(timeout_s=360);cgn=ContactGraspNetApiProposer(timeout_s=360,hover_offset_m=STANDOFF_M)
    for obj,kind in ((sam,'segmentation'),(cgn,'grasp_proposals')):
        obj._client.close();object.__setattr__(obj,'_client',Client(run,kind))
    # Learned proposals stay mandatory; current-RGB-D geometric top-down and
    # away-from-base oblique candidates are added for objects CGN returns none for.
    hybrid=AlohaHybridGraspProposer(contact_backend=cgn,
        topdown_backend=ObliqueTopDownProposer(PcaTopDownGraspProposer(hover_offset_m=STANDOFF_M)),
        backend_id='contact_graspnet_plus_b601_rgbd_oblique')
    return sam,hybrid
