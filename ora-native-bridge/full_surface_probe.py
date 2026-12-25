import json,base64,time,uuid,sys,os
from pathlib import Path
root=Path(__file__).resolve().parent;project=root.parents[1];sys.path.insert(0,str(project/'ORA'))
from ora.agent.providers import build_native_provider
from ora.agent.providers.profiles import load_provider_profiles
p=load_provider_profiles(root/'provider-catalog.json')['codex_astra_high_native_bridge_v1']
key=(root/'private/gateway.key').read_text().strip();sid='setup-full-surface:'+uuid.uuid4().hex
provider=build_native_provider('openai_compatible',base_url=p['endpoint'],api_key=key,session_affinity_id=sid,output_token_parameter=p['output_token_parameter'],tool_strictness=p['tool_strictness'])
surface=json.loads((project/'work/ora-replication-20261027/resolved-tool-surface.json').read_text())
observation=project/'ORA/outputs/hao-native-setup-20261027/qualification/robodojo-scene-smoke-20261027T141759Z-a3a6bebe/observations/robodojo:stack_blocks_by_language:layout-0:observation-0001'
content=[{'type':'text','text':'Interface qualification only. These are real recorded head/left_wrist/right_wrist RGB frames from a separate scene startup check. Do not solve the task, move anything, or claim grasp success. Call observe exactly once with views ["head", "left_wrist", "right_wrist"]. We test delivery of all original tool schemas and three images; this is not a task run.'}]
for name in ('head','left_wrist','right_wrist'):
 content.extend([{'type':'text','text':'Camera: '+name},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode((observation/name/'rgb.png').read_bytes()).decode()}}])
tools=[{'type':'function','function':{'name':d['name'],'description':d['description'],'parameters':d['inputSchema']}} for d in surface['definitions']]
t=time.time()
try:
 r=provider.complete(model_call_id='full-surface-three-camera',request={'model':'gpt-6-astra','reasoning_effort':'high','messages':[{'role':'user','content':content}],'tools':tools,'tool_choice':{'type':'function','function':{'name':'observe'}},'max_tokens':1024,'stream':True,'stream_options':{'include_usage':True}})
 calls=r.get('message',{}).get('tool_calls',[])
 passed=len(calls)==1 and calls[0]['function']['name']=='observe' and json.loads(calls[0]['function']['arguments']).get('views')==['head','left_wrist','right_wrist']
 summary={'passed':passed,'original_tool_count':len(tools),'physical_camera_images':3,'tool':calls,'usage':r.get('usage'),'elapsed_seconds':time.time()-t,'robot_actions_executed':0,'claim':'Schema and image delivery only; no task success or depth-geometry validation'}
except Exception as e:summary={'passed':False,'error':str(e),'elapsed_seconds':time.time()-t}
finally:provider.close()
(root/'full-surface-qualification.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
