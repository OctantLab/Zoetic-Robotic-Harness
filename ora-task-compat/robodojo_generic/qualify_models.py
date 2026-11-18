"""Real synthetic model/boundary preflight; no simulator or decision-model call."""
import argparse,json,os,sys,time
from formal_io import ROOT,save,sha,HERE
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA')]
from isaac_storage import new_run
from bootstrap import bind_process_paths


def main():
    from model_backends import Backend
    import numpy as np
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=__import__('pathlib').Path,required=True);parser.add_argument('--mode');args=parser.parse_args()
    from isaac_storage import require_data_path
    from gpu_lease import assert_owned
    from formal_cli import fingerprint,fingerprint_scope
    r=require_data_path(args.run);bind_process_paths(r/'runtime');assert_owned(r)
    initial=fingerprint()
    image=np.full((480,640,3),32,dtype=np.uint8);image[160:320,220:420]=[220,45,32]
    sam=Backend(r,'sam3');mask,meta=sam.segment(rgb_u8=image,depth_m=np.ones((480,640),np.float32),point_uv=(320,240))
    save(r/'segmentation.json',{'mask_pixels':int(mask.sum()),'point_inside':bool(mask[240,320]),'metadata':meta});print('SAM3_OK',int(mask.sum()),flush=True)
    rng=np.random.default_rng(987);target=np.column_stack([rng.uniform(-.035,.035,4096),rng.uniform(-.025,.025,4096),rng.uniform(.68,.75,4096)]).astype(np.float32)
    plane=np.column_stack([rng.uniform(-.25,.25,12000),rng.uniform(-.25,.25,12000),np.full(12000,.78)]).astype(np.float32)
    from b601_tools import B601_COMPILER_IDENTITIES
    from ora.agent.tools.grasp import _prepare_compiled_grasp_candidates
    compiler=B601_COMPILER_IDENTITIES['left']
    grasp=Backend(r,'grasp');candidates,meta=grasp.propose(scene_points_camera_m=np.r_[target,plane],target_points_camera_m=target,camera_to_world=np.eye(4),target_ref='synthetic-current-request',workspace_bounds_m={k:[-2.,2.] for k in ('x','y','z')},max_candidates=32,compiler_identity=compiler)
    _,compiled,rejected=_prepare_compiled_grasp_candidates(candidates,compile_for_execution=True,compiler_identity=compiler)
    def serial(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [serial(v) for v in value]
        if isinstance(value,np.generic):return value.item()
        return value
    save(r/'grasp.json',serial({'candidates':candidates,'metadata':meta}))
    grounded,ground_meta=sam.ground(rgb_u8=image,text='red object',max_candidates=1)
    save(r/'grounding.json',{'candidates':len(grounded),'metadata':ground_meta})
    boundaries=[json.loads(p.read_text()) for p in (r/'model-requests').glob('*/output/boundary.json')]
    oblique_count=sum(abs(float(c['approach_world'][2]))<.999 for c in candidates if 'grasp_center_xyz_m' in c)
    passed=oblique_count>0 and bool(mask[240,320]) and bool(compiled) and bool(grounded) and len(boundaries)==3 and all(b['passed'] and all(b['checks'].values()) for b in boundaries) and initial==fingerprint()
    save(r/'qualification.json',{'passed':passed,'grasp_candidates_compiled_for':'b601','fingerprint':initial,'fingerprint_scope':fingerprint_scope(None),'boundaries':boundaries,'real_sam3_called':True,'real_contact_graspnet_called':True,'grasp_candidate_count':len(candidates),'compiled_candidate_count':len(compiled),'oblique_candidate_count':oblique_count,'compiler_rejected':rejected,'scope':'synthetic model, B601 candidate compilation and per-request OS boundary only; no task success claim','sources':{str(HERE/n):sha(HERE/n) for n in ('model_backends.py','model_worker.py')},'created_unix':time.time()});print('MODELS_OK',len(candidates),len(compiled),flush=True)
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
