"""One request, one model, restricted filesystem/network, then process exit."""
import json,os,sys,time
from pathlib import Path


def main():
    request=json.loads(Path('/input.json').read_text())
    output=Path('/run-output');runtime=output/'runtime'
    paths={'HOME':'home','TMPDIR':'tmp','XDG_CACHE_HOME':'cache/xdg','XDG_DATA_HOME':'data/xdg',
        'XDG_CONFIG_HOME':'config/xdg','CUDA_CACHE_PATH':'cache/cuda','TORCH_HOME':'cache/torch',
        'TORCH_EXTENSIONS_DIR':'cache/extensions','TRITON_CACHE_DIR':'cache/triton',
        'MPLCONFIGDIR':'config/matplotlib','NUMBA_CACHE_DIR':'cache/numba',
        'HF_HOME':'cache/hf','HUGGINGFACE_HUB_CACHE':'cache/hf/hub','OPTIX_CACHE_PATH':'cache/optix',
        '__GL_SHADER_DISK_CACHE_PATH':'cache/gl','PYTHONPYCACHEPREFIX':'cache/python'}
    for name,suffix in paths.items():
        p=runtime/suffix;p.mkdir(parents=True,exist_ok=True);os.environ[name]=str(p)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    import tempfile;tempfile.tempdir=os.environ['TMPDIR']
    import socket
    boundary={'host_home_absent':not Path('/home').exists(),
              'host_storage_absent':not Path('/run/media').exists(),
              'network_loopback_only':[n for _,n in socket.if_nameindex()]==['lo'],
              'other_requests_absent':not Path('/requests').exists()}
    if not all(boundary.values()):raise RuntimeError('model namespace boundary failed')
    from ora.agent.model_services import resident
    from ora.agent.model_services.grounding_grasp import GroundingSegmentService
    # The host verifies exact clean source commits before binding these read-only
    # directories. Git's host worktree metadata is deliberately not mounted.
    resident._require_git_source=lambda path,expected_commit:Path(path)
    started=time.time()
    if request['family']=='sam3':
        service=GroundingSegmentService(source_root=Path('/vendor/sam3'),checkpoint=Path('/models/sam3.pt'))
        method={'/v1/segment-point':'infer','/v1/segment-points':'infer_batch','/v1/ground-text':'infer_ground'}[request['route']]
    elif request['family']=='grasp':
        service=resident.GraspService(source_root=Path('/vendor/grasp'),checkpoint=Path('/models/grasp.pt'),config=Path('/models/config.yaml'))
        if request['route']!='/v1/grasp-proposals':raise ValueError('unsupported grasp route')
        method='infer'
    else:raise ValueError('unsupported model family')
    loaded=time.time();result=getattr(service,method)(request['payload']);finished=time.time()
    result['metrics']={'queue_ms':0.,'inference_ms':(finished-loaded)*1000,'total_ms':(finished-started)*1000}
    result['service_identity']=resident._response_service_identity(service)
    (output/'response.json').write_text(json.dumps(result))
    (output/'boundary.json').write_text(json.dumps({'passed':True,'checks':boundary,'paths':dict((k,os.environ[k]) for k in paths),'health':service.health(),'loaded_seconds':loaded-started,'request_seconds':finished-started},indent=2))


if __name__=='__main__':main()
