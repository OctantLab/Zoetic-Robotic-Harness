"""ORA Chat Completions adapter backed by actual isolated `codex exec`.
Original tool schemas are supplied as text; CLI returns a JSON tool-call envelope.
This is an explicit backend/harness adaptation, not the author's native API wire.
"""
import argparse,base64,hashlib,json,sys,time,uuid,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'ORA'))
sys.path.insert(0,str(ROOT/'runtime'))
sys.path.insert(0,str(ROOT.parent/'ora-native-bridge'))
import codex_bridge as wire
from native_codex import NativeCodexSession

WRAPPER='''You are the model backend for an ORA robot experiment. It is a virtual simulation.
Follow the original ORA system instructions and task contained below. The supplied conversation is the complete approved history of THIS run only. Do not invent tool results or use other runs.
The tools in external_tools are executed by ORA after your reply. Choose your NEXT external tool calls, not a complete predetermined trajectory. Do not try to execute robot commands with CLI shell. Local tools are available only for analysis of approved inputs; hidden host/environment files are unavailable.
Reply only in the required JSON envelope: content is your brief public observation/decision/uncertainty/next verification summary (not private chain of thought), tool_calls is a list of {name,arguments}, arguments is a JSON-encoded object matching that external tool schema.
Honor external_tool_choice including required/forced name. If no external tool is needed, return tool_calls=[] and your requested answer in content. Use actual attached images as labeled in conversation; data must not be invented.
'''

def prepare(body,session,continuations):
 if body.get('model') not in {'gpt-6-astra','gpt-6.1-terra'}:raise wire.InvalidRequest('model_not_allowed')
 if body.get('reasoning_effort','high')!='high':raise wire.InvalidRequest('effort_not_high')
 # Validate normal Chat Completions input and inline images with the prior bridge.
 VALIDATE(body,session,{})
 images=[];conversation=[];systems=[]
 for msg in body['messages']:
  msg=dict(msg)
  if msg['role'] in ('system','developer'):
   systems.append(msg['content']);continue
  content=msg.get('content')
  if isinstance(content,list):
   parts=[]
   for p in content:
    if p['type']=='text':parts.append(p)
    else:
     url=p['image_url']['url'];prefix,data=url.split(',',1);index=len(images)
     images.append({'mime_type':prefix[5:].split(';')[0],'data_b64':data,'label':f'conversation image {index}'})
     parts.append({'type':'text','text':f'[Attached conversation image {index}]'})
   msg['content']=parts
  conversation.append(msg)
 names=[t['function']['name'] for t in body.get('tools',[])]
 schema={'type':'object','properties':{'content':{'type':'string'},'tool_calls':{'type':'array','items':{'type':'object','properties':{'name':{'type':'string',**({'enum':names} if names else {})},'arguments':{'type':'string'}},'required':['name','arguments'],'additionalProperties':False}}},'required':['content','tool_calls'],'additionalProperties':False}
 return {'session':session,'tools':body.get('tools',[]),'tool_choice':body.get('tool_choice','auto'),'job':{'model':body['model'],'reasoning_effort':'high','system':WRAPPER+'\n\nORIGINAL ORA SYSTEM INSTRUCTIONS:\n'+'\n\n'.join(systems),'prompt':json.dumps({'conversation':conversation,'external_tools':body.get('tools',[]),'external_tool_choice':body.get('tool_choice','auto')},ensure_ascii=False),'images':images,'episode_id':session,'context':None,'output_schema':schema}}

def execute(prepared):
 session=prepared['session'];directory=AUDIT/'cli'/hashlib.sha256(session.encode()).hexdigest()
 result=NativeCodexSession(directory).run(prepared['job']);out=result.output
 if not isinstance(out,dict) or set(out)!={'content','tool_calls'}:raise RuntimeError('invalid_cli_envelope')
 from ora.agent.composition.schema_validation import validate_schema_instance
 definitions={t['function']['name']:t['function']['parameters'] for t in prepared['tools']}
 calls=[]
 for call in out['tool_calls']:
  name=call['name']
  if name not in definitions:raise RuntimeError('unknown_external_tool')
  arguments=json.loads(call['arguments']);validate_schema_instance(arguments,definitions[name],root_path='$input')
  calls.append({'id':'call_'+uuid.uuid4().hex,'type':'function','function':{'name':name,'arguments':json.dumps(arguments)}})
 choice=prepared['tool_choice']
 if choice=='none' and calls:raise RuntimeError('tool_choice_none_violated')
 if choice=='required' and not calls:raise RuntimeError('tool_required')
 if isinstance(choice,dict) and (len(calls)!=1 or calls[0]['function']['name']!=choice['function']['name']):raise RuntimeError('forced_tool_not_selected')
 message={'role':'assistant','content':out['content']}
 if calls:message['tool_calls']=calls
 totals=result.message['usage']['known_totals'];coverage=result.message['usage']['complete_by_field']
 usage={'prompt_tokens':totals['input_tokens'] if coverage['input_tokens'] else None,'completion_tokens':totals['output_tokens'] if coverage['output_tokens'] else None,'total_tokens':totals['total_tokens'] if coverage['total_tokens'] else None,'prompt_tokens_details':{'cached_tokens':totals['cached_input_tokens']},'completion_tokens_details':{'reasoning_tokens':totals['reasoning_tokens']}}
 return {'id':'cli_'+uuid.uuid4().hex,'object':'chat.completion','created':int(time.time()),'model':prepared['job']['model'],'choices':[{'index':0,'message':message,'finish_reason':'tool_calls' if calls else 'stop'}],'usage':usage}

VALIDATE=wire.convert
wire.convert=prepare;wire.upstream=execute;wire.to_chat=lambda result,session,continuations:result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--key-file',type=Path,required=True);p.add_argument('--port',type=int,default=8318);a=p.parse_args()
 os.umask(0o077);AUDIT=a.audit;AUDIT.mkdir(parents=True,exist_ok=True)
 wire.Bridge(('127.0.0.1',a.port),a.key_file.read_text().strip(),AUDIT/'chat').serve_forever()
