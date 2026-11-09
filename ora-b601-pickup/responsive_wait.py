"""Keep Kit's main-thread UI alive while HTTP blocks off-thread; never step physics."""
from concurrent.futures import ThreadPoolExecutor
import time

def wait_with_ui(operation, *, render, clock, is_running=lambda:True, progress=lambda x:None, interval_s=.1):
 before=clock();start=time.monotonic();ticks=0
 executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='model-http')
 future=executor.submit(operation)
 try:
  while not future.done():
   if not is_running():raise RuntimeError('simulator_window_closed_during_model_wait')
   render();ticks+=1
   if clock()!=before:raise RuntimeError('physics_advanced_during_model_wait')
   if ticks%20==0:progress({'ui_updates':ticks,'physics_step':before,'wait_elapsed_s':time.monotonic()-start})
   time.sleep(interval_s)
  progress({'ui_updates':ticks,'physics_step':before,'wait_elapsed_s':time.monotonic()-start,'finished':True})
  return future.result()
 finally:
  executor.shutdown(wait=False,cancel_futures=True)
