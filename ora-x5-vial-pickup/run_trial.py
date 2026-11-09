"""Fresh original-X5 coordinator with custom vial lift task.
Original ORA tool binding; no private recorder input enters model messages.
"""
import sys,os,json,time,uuid,hashlib,base64,urllib.request,traceback,argparse,secrets
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'ORA'))
from ora.agent.evidence.policy_state import PolicyStateStore
from ora.agent.tools.runtime import ManipulationToolRuntime
from ora.orchestrator.action_executor import execute_runtime_action
from ora.orchestrator.skill_sequence_job import run_skill_sequence
from session import X5VialSession as CellSession

def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str));t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean(v,imgs):
 if isinstance(v,dict):
  out={}
  for k,x in v.items():
   if k=='_runtime':continue
   if k in ('image_base64','images_base64'):
    imgs.extend(x if isinstance(x,list) else [x]);continue
   out[k]=clean(x,imgs)
  return out
 if isinstance(v,list):return [clean(x,imgs) for x in v]
 return v

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['gpt-6-astra','gpt-6.1-terra'],default='gpt-6-astra');parser.add_argument('--seed',type=int);parser.add_argument('--scene-variant',choices=['production-vials-2','original'],default='production-vials-2');parser.add_argument('--goal',choices=['scissors','vial_lift_any_10cm'],default='scissors');parser.add_argument('--output',type=Path);parser.add_argument('--headless',action='store_true');args=parser.parse_args()
 model=args.model;seed=args.seed if args.seed is not None else secrets.randbelow(2**31-1)+1
 stamp=datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%dT%H%M%S')
 rid='x5-vial-lift-'+('terra' if model=='gpt-6.1-terra' else 'astra')+'-'+stamp+'-'+uuid.uuid4().hex[:8]
 r=args.output.resolve() if args.output else ROOT/'work/ora-x5-vial-pickup/runs'/rid;rid=r.name;r.mkdir(parents=True,exist_ok=False)
 save(r.parent.parent/'latest-trial.json',{'run_id':rid,'directory':str(r),'pid':os.getpid(),'status':'initializing'})
 # Configuration pins are code/asset identities, not a previous episode.
 c={'task':'general_pickup','action_codec':'motion_action_v3','runtime_directory':str(r/'runtime'),'output_root':str(r),'robodojo_root':str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),'asset_root':str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),'physics_device':'cuda:0','renderer_gpu':0,'accept_eula':True,'required_revision':'ee67a1468510da7624a089164402359f2afc72c8','required_asset_revision':'a14409d7fae673c00499e01fd88b4457df6351b1','required_isaaclab_revision':'afca7b09d60d8beb9c1cb28b43066499940b969b','required_curobo_revision':'d17b54ce32cba095c0b000c4c58777075d11de0e','required_xpolicylab_revision':'432f82b1758c5b1202e42a3dfe014546dbc50871','headless':False,'workspace_bounds_m':{'x':[-1.5,1.5],'y':[-1.5,1.5],'z':[-.5,1.5]},'contact_approach_route':'global_precontact_then_local'}
 if args.scene_variant=='production-vials-2':c['production_vial_seed']=seed
 if args.goal=='vial_lift_any_10cm':
  assert args.scene_variant=='production-vials-2'
  c['task_goal']=args.goal
 c['headless']=args.headless
 (r/'runtime').mkdir();(r/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
 request={'run_id':rid,'model':model,'effort':'high','robot':'dual original ARX X5','task':'general_pickup_robot_swap','official_benchmark':False,'history':'fresh','layout':0,'video':'motion_only_simulation_seconds_1x','private_contact_coverage':'not integrated; no penetration-free claim','changes_from_original_ORA':['original ARX X5 embodiment and original ORA tool runtime','custom coordinator','actual Codex CLI gateway; original tabletop plus two vials; old scissors success disabled'],'code_hashes':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}}
 request['scene_variant']=args.scene_variant
 request['task']=args.goal
 request['task_success_evaluation']='private post-run evidence and visual review' if args.goal=='vial_lift_any_10cm' else 'original scissors evaluator'
 request['private_placement_seed']=seed if args.scene_variant=='production-vials-2' else None
 save(r/'operator-request.json',request);save(r/'config.json',c)
 qualification_prefix='terra-' if model=='gpt-6.1-terra' else ''
 assert json.loads((ROOT/'work/ora-codex-cli'/f'{qualification_prefix}isolation-qualification.json').read_text())['passed']
 assert json.loads((ROOT/'work/ora-codex-cli'/f'{qualification_prefix}provider-qualification.json').read_text())['passed']
 os.chdir(ROOT/'ORA')  # Restricted compute worker imports ora via its inherited cwd.
 started=time.time();session=None;calls=[];decisions=0;status='initializing';reason=None
 def event(v):
  with (r/'coordinator-events.jsonl').open('a') as f:f.write(json.dumps(v,default=str)+'\n')
 def state(**kw):save(r/'trial-status.json',{'status':status,'run_id':rid,'model':model,'effort':'high','model_calls':len(calls),'actions':decisions,'elapsed_s':time.time()-started,**kw})
 try:
  state();session=CellSession(c,r);session.start()
  MISSION=session._task_instruction()
  store=PolicyStateStore(r,rid,sha(r/'operator-request.json'))
  control=r/'control';control.mkdir()
  manual=ROOT/'ORA/ora/policy/embodiments/arx-x5/manual-public-geometry-v5.md'
  tools=ManipulationToolRuntime(control_root=control,manual_path=manual,event_path=r/'tool-events.jsonl',workspace_bounds_m={'x':[-1.5,1.5],'y':[-1.5,1.5],'z':[-.5,1.5]},state_root=store.root,tool_surface_profile='robodojo_placement_closed_skills_v2',motion_probe_callback=session.probe_motion,align_plan_callback=session.align_plan)
  defs=[{'type':'function','function':{'name':d['name'],'description':d['description'],'parameters':d['inputSchema']}} for d in tools.definitions() if not (c.get('task_goal')=='vial_lift_any_10cm' and d['name'] in ('check_task','finish_episode'))]
  save(r/'tool-definitions.json',defs)
  def publish(previous=None):
   obs,paths=session.observe(r/'observations');source=r/'observations'/obs['observation_id']
   snap=store.publish(observation=obs,observation_root=source,cause='initial' if previous is None else 'action_result',task_instruction=MISSION,previous_public_action=previous,remaining_budget={'robot_decisions':40-decisions,'model_calls':40-len(calls),'wall_time_s':max(0,3600-(time.time()-started))})
   pointer={'open':True,'source_root':str(source),'observation_manifest':str(source/'observation.json'),'observation_id':obs['observation_id'],'observation_sha256':sha(source/'observation.json'),'generation':uuid.uuid4().hex,'policy_state':{'step':snap['step'],'state_sha256':snap['state_sha256']}}
   save(control/'current-observation.json',pointer)
   return pointer,obs,paths
  pointer,obs,paths=publish()
  system=MISSION+'\n'+manual.read_text()+"\nThis is virtual simulation. Act freely through the supplied tools. Each response must report observation, judgement summary, uncertainty, needed information, next action, verification criterion and previous result with evidence IDs. Do not claim grasp from finger closure alone. The native episode has 200 execution ticks, separate from the 40 model calls; each motion may consume up to 20 ticks. After visually verifying the goal return no tool calls with your public evidence summary. check_task and finish_episode are unavailable for this custom task. No hidden reasoning is requested. Use only this run's observations and robot information. Never query scene models or earlier runs."
  messages=[{'role':'system','content':system}]
  def picture_message(obs,paths,extra=''):
   return {'role':'user','content':[{'type':'text','text':json.dumps({'observation_id':obs['observation_id'],'proprioception':obs['proprioception'],'cameras_in_order':list(obs['cameras']),'feedback':extra},default=str)},*[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()}} for p in paths]]}
  messages.append(picture_message(obs,paths));status='ready';state()
  key=(ROOT/'work/ora-codex-cli/private/gateway.key').read_text().strip()
  for turn in range(40):
   if time.time()-started>=3600:reason='new_call_time_budget';break
   # Preserve full text/tool history, keep recent 18 inline images; complete input audit remains on disk.
   count=0
   for m in reversed(messages):
    if isinstance(m.get('content'),list):
     revised=[]
     for part in reversed(m['content']):
      if part.get('type')=='image_url':
       count+=1
       if count>18:part={'type':'text','text':'[Older image omitted from current context; its original tool/observation record remains in this run audit.]'}
      revised.append(part)
     m['content']=list(reversed(revised))
   from context_window import bounded_messages
   outgoing,context_info=bounded_messages(messages,calls)
   save(r/f'calls/{turn:03d}/context-window.json',context_info)
   body={'model':model,'reasoning_effort':'high','messages':outgoing,'tools':defs,'tool_choice':'auto','stream':False}
   save(r/f'calls/{turn:03d}/request.json',body);status='waiting_for_cli';state(active_call=turn)
   t=time.time();req=urllib.request.Request('http://127.0.0.1:8318/v1/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','X-Session-ID':rid})
   from responsive_wait import wait_with_ui
   def model_request():
    with urllib.request.urlopen(req) as response:return json.load(response)
   reply=wait_with_ui(model_request,render=session.environment.render,clock=session._clock,is_running=session.app.is_running,progress=lambda x:save(r/'model-wait-heartbeat.json',{'call':turn,**x}))
   save(r/f'calls/{turn:03d}/response.json',reply)
   msg=reply['choices'][0]['message'];calls.append({'turn':turn,'elapsed_s':time.time()-t,'usage':reply.get('usage'),'summary':msg.get('content')});save(r/'token_usage.json',calls);save(r/f'round_reports/{turn:03d}.json',calls[-1]);messages.append(msg)
   if time.time()-started>=3600:reason='budget_after_inflight_call';break
   tc=msg.get('tool_calls',[])
   if not tc:reason='model_stopped';break
   status='executing_tools';state();fresh=None
   for call in tc:
    fn=call['function'];args=json.loads(fn['arguments']);imgs=[]
    try:
     if c.get('task_goal')=='vial_lift_any_10cm' and fn['name'] in ('check_task','finish_episode'):raise ValueError('Private task labels are unavailable; verify from current RGB-D.')
     result=tools.invoke(fn['name'],args);public=clean(result,imgs)
    except Exception as exc:public={'success':False,'error':exc.as_dict() if hasattr(exc,'as_dict') else str(exc)}
    messages.append({'role':'tool','tool_call_id':call['id'],'content':json.dumps(public,default=str)})
    if imgs:messages.append({'role':'user','content':[{'type':'text','text':'Tool result images, in order: '+fn['name']},*[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+x}} for x in imgs]]})
    submitted=control/'submitted-action.json'
    if submitted.exists():
     action=json.loads(submitted.read_text());save(r/f'actions/{decisions:03d}.json',action)
     session.environment.vial_action_id=action.get('action_id')
     if 'skill-sequence' in action.get('schema','') or 'skill_sequence' in action.get('schema',''):
      receipt,_=run_skill_sequence(session,action,tools=tools,current=pointer,observation_root=r/'observations',main_camera='head',record=event)
     else:receipt=execute_runtime_action(session,action)
     save(r/f'action-results/{decisions:03d}.json',receipt);decisions+=1;submitted.unlink()
     pointer,obs,paths=publish(action);fresh=picture_message(obs,paths,json.dumps(receipt,default=str))
   if fresh:messages.append(fresh)
   if session._official_outcome()[1]:reason='native_execution_terminal';break
   if (control/'policy-finish.json').exists():reason='policy_finish';break
  else:reason='model_call_budget'
  status='ended';store.finalize(state='ended',termination=reason or 'unknown')
 except BaseException:
  status='fault';reason=traceback.format_exc();(r/'fault.txt').write_text(reason);print(reason,flush=True)
 finally:
  if session is not None:
   capture=getattr(session,'_execution_recorder',None)
   if capture:
    try:capture.close()
    except Exception:event({'capture_close_error':traceback.format_exc()})
   env=getattr(session,'environment',None)
   if env and getattr(env,'truth',None):env.truth.close()
   if env and getattr(env,'_vial_trace',None):env._vial_trace.close()
  vial_assessment=None
  if c.get('task_goal')=='vial_lift_any_10cm':
   from vial_lift_task import analyze
   vial_assessment=analyze(r);save(r/'private-vial-assessment.json',vial_assessment)
  state(reason=reason)
  save(r/'trial_report.json',{'status':status,'reason':reason,'verified_task_success':(None if c.get('task_goal')=='vial_lift_any_10cm' else (session._official_outcome()[0] if session and session.started else None)),'task_goal':c.get('task_goal','scissors'),'private_vial_assessment':vial_assessment,'model_calls':len(calls),'actions':decisions,'elapsed_s':time.time()-started,'usage':calls,'official_benchmark':False})
  print('TRIAL_END',r,status,flush=True);sys.stdout.flush();sys.stderr.flush();os._exit(1 if status=='fault' else 0)
if __name__=='__main__':main()
