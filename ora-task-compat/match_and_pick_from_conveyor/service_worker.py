"""Fixed model worker inside a fresh mount/PID/network namespace."""
from pathlib import Path
import json,socket,time,traceback
ROOT=Path('/srv/zrh')
SOURCE=ROOT/'ora-runtime/sources/cap-x/capx/third_party'
job=Path('/job')
try:
    request=json.loads((job/'request.json').read_text())
    scope={'network_interfaces':socket.if_nameindex(),'private_run_unmounted':not (ROOT/'.isaac-test-data').exists(),
           'host_credentials_unmounted':not Path('/home/.codex').exists(),
           'scene_assets_unmounted':not (ROOT/'ora-runtime/robodojo-runtime/assets').exists(),
           'other_processes_hidden':len(list(Path('/proc').glob('[0-9]*')))<8}
    (job/'isolation.json').write_text(json.dumps(scope,indent=2))
    assert all(scope[k] for k in scope if k!='network_interfaces')
    assert all(name=='lo' for _,name in scope['network_interfaces'])
    if request['operation']=='/probe':
        (job/'result.json').write_text(json.dumps(scope))
        raise SystemExit(0)
    from ora.agent.model_services.grounding_grasp import GroundingSegmentService
    from ora.agent.model_services.resident import GraspService,_response_service_identity
    from ora.agent.model_services.identity import grounding_grasp_adapter_sha256
    started=time.monotonic()
    if request['kind']=='segmentation':
        service=GroundingSegmentService(source_root=SOURCE/'sam3',checkpoint=ROOT/'ora-runtime/models/sam3.pt')
    else:
        source=SOURCE/'contact_graspnet_pytorch'
        service=GraspService(source_root=source,checkpoint=source/'checkpoints/contact_graspnet/checkpoints/model.pt',
                             config=source/'checkpoints/contact_graspnet/config.yaml')
        service.adapter_sha256=grounding_grasp_adapter_sha256()
    op=request['operation']
    if op=='/healthz':value=service.health()
    else:
        method={'/v1/segment-point':'infer','/v1/segment-points':'infer_batch','/v1/ground-text':'infer_ground','/v1/grasp-proposals':'infer'}[op]
        inference=time.monotonic();value=getattr(service,method)(request['payload'])
        value['metrics']={'queue_ms':0.,'inference_ms':(time.monotonic()-inference)*1000,'total_ms':(time.monotonic()-started)*1000}
        value['service_identity']=_response_service_identity(service)
    (job/'result.json').write_text(json.dumps(value))
except Exception:
    (job/'error.txt').write_text(traceback.format_exc())
    raise
