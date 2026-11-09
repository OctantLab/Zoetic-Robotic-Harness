"""Native isolated model readiness, using explicitly synthetic input only."""
import argparse,json,sys,time
from pathlib import Path
from formal_io import ROOT,save
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA')]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path);p.add_argument('--mode');args=p.parse_args()
    from isaac_storage import require_data_path
    from bootstrap import bind_process_paths
    run=require_data_path(args.run);save(run/'process-paths.json',bind_process_paths(run/'runtime'))
    from isolated_service import backends
    sam,cgn=backends(run)
    report={'synthetic_fixture_only':True,'passed':False}
    try:
        report['sam3_health']=sam.require_ready();save(run/'service-report.json',report)
        report['cgn_health']=cgn.require_ready();save(run/'service-report.json',report)
        import numpy as np
        image=np.full((480,640,3),20,dtype=np.uint8);image[180:300,260:380]=[230,40,30]
        depth=np.ones((480,640),dtype=np.float32)
        mask,meta=sam.segment(rgb_u8=image,depth_m=depth,point_uv=(320,240))
        report['segmentation']={'mask_pixels':int(mask.sum()),'metadata':meta}
        report['passed']=bool(mask.shape==(480,640) and mask[240,320])
    except Exception as exc:
        import traceback
        report['error']=traceback.format_exc();raise
    finally:save(run/'service-report.json',report)
    return 0 if report['passed'] else 2

if __name__=='__main__':raise SystemExit(main())
