"""New captures use the requested JPEG quality 75. Old originals are retained."""
import hashlib,io,json,queue,time
from ora.environment.execution_capture import ExecutionCapture,_atomic


class JpegExecutionCapture(ExecutionCapture):
    def __init__(self,output_root,**kwargs):
        self._source_manifest=output_root/'source-manifest.json'
        kwargs['identity']={**kwargs['identity'],'run_id':output_root.name}
        super().__init__(output_root,**kwargs)

    @staticmethod
    def _encode(images):
        from PIL import Image
        encoded={}
        for camera,array in images.items():
            output=io.BytesIO();Image.fromarray(array).save(output,format='JPEG',quality=75)
            encoded[camera]=output.getvalue()
        return encoded

    def _write_loop(self):
        while not self._stop.is_set() or not self._queue.empty():
            try:record,images=self._queue.get(timeout=.05)
            except queue.Empty:continue
            started=time.monotonic()
            try:
                encoded=self._encode(images)
                with self._commit_lock:
                    if self._closed:continue
                    paths={}
                    for index,camera in enumerate(self.cameras):
                        data=encoded[camera];relative=f"frames/{record['capture_index']:08d}-camera-{index}.jpg"
                        _atomic(self.root/relative,data)
                        paths[camera]={'path':relative,'sha256':hashlib.sha256(data).hexdigest(),
                            'shape':list(images[camera].shape),'encoding':'JPEG','quality':75,'lossy':True,
                            'source_pixel_sha256_before_lossy_encoding':hashlib.sha256(images[camera].tobytes()).hexdigest()}
                    record['images']=paths;record['frame_index']=self.written
                    with (self.root/'timeline.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(record,sort_keys=True)+'\n')
                    self.written+=1;self.boundaries[record['phase']]+=1
                    self.rounds.setdefault(record['round_index'],__import__('collections').Counter())[record['phase']]+=1
                    self.writer_wall_s+=time.monotonic()-started
                    if time.monotonic()-self._last_manifest_time>=1:self._manifest(final=False)
            except Exception as exc:self.error=f'{type(exc).__name__}: {exc}';self._accepting=False
            finally:self._queue.task_done()

    def _manifest(self,*,final):
        self.identity['source_manifest_sha256']=hashlib.sha256(self._source_manifest.read_bytes()).hexdigest()
        value=super()._manifest(final=final)
        value.update(rgb_encoding='JPEG quality 75',rgb_lossy=True,
            depth_scope='separate full-precision numeric observation evidence; unaffected',
            prior_originals_deleted=False)
        _atomic(self.root/'manifest.json',(json.dumps(value,indent=2)+'\n').encode())
        return value


def install():
    from ora.environment.backends.robodojo import execution_capture
    execution_capture.ExecutionCapture=JpegExecutionCapture
