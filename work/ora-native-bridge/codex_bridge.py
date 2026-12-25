"""Host-only Chat Completions compatibility bridge to the signed-in Codex account.

No filesystem, shell, scene-query or hosted tools are exposed to the model.
Only the request's function schemas are forwarded. No hidden conversation store
is used. Opaque reasoning continuation is bound to a single X-Session-ID.
Credentials are read by the host transport only and never written to audit.
"""
from __future__ import annotations
import argparse, base64, concurrent.futures, hashlib, http.client, json, os, re, secrets, ssl, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BODY=64*1024*1024
MODELS={'gpt-6-astra','gpt-6.1-terra','gpt-6.1-sol'}
class InvalidRequest(ValueError): pass

def dump(path, data):
    # Evidence must be written before network transmission; failures propagate.
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False);f.write('\n');f.flush();os.fsync(f.fileno())

def convert(body, session, continuations):
    if body.get('model') not in MODELS: raise InvalidRequest('unsupported_model')
    allowed={'model','messages','tools','tool_choice','parallel_tool_calls','stream','stream_options','reasoning_effort','max_tokens','max_completion_tokens'}
    if set(body)-allowed: raise InvalidRequest('unsupported_fields:'+','.join(sorted(set(body)-allowed)))
    inputs=[]; instructions=[]
    for msg in body.get('messages',[]):
        role=msg['role']; content=msg.get('content')
        if role in ('system','developer'):
            if not isinstance(content,str): raise InvalidRequest('instructions_must_be_text')
            instructions.append(content);continue
        continuation=msg.get('reasoning_content')
        if continuation:
            key=(session,continuation)
            if key not in continuations: raise InvalidRequest('unknown_or_cross_session_continuation')
            inputs.extend(continuations[key])
        if role=='tool':
            inputs.append({'type':'function_call_output','call_id':msg['tool_call_id'],'output':content if isinstance(content,str) else json.dumps(content)})
            continue
        if role not in ('user','assistant'): raise InvalidRequest('unsupported_role')
        parts=[]
        if isinstance(content,str) and content: parts=[{'type':'output_text' if role=='assistant' else 'input_text','text':content}]
        elif isinstance(content,list):
            for part in content:
                if part.get('type')=='text': parts.append({'type':'output_text' if role=='assistant' else 'input_text','text':part['text']})
                elif part.get('type')=='image_url' and role=='user':
                    url=part['image_url']['url']
                    if not re.fullmatch(r'data:image/(png|jpeg|webp);base64,[A-Za-z0-9+/]+={0,2}',url): raise InvalidRequest('only_inline_images_allowed')
                    base64.b64decode(url.split(',',1)[1],validate=True)
                    parts.append({'type':'input_image','image_url':url})
                else: raise InvalidRequest('unsupported_content')
        elif content is not None and content != '': raise InvalidRequest('invalid_content')
        if parts: inputs.append({'type':'message','role':role,'content':parts})
        for call in msg.get('tool_calls',[]):
            if role!='assistant' or call.get('type')!='function': raise InvalidRequest('unsupported_tool_history')
            inputs.append({'type':'function_call','name':call['function']['name'],'arguments':call['function']['arguments'],'call_id':call['id']})
    tools=[]
    for tool in body.get('tools',[]):
        if tool.get('type')!='function': raise InvalidRequest('only_function_tools_allowed')
        fn=tool['function']
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',fn.get('name','')): raise InvalidRequest('invalid_function_name')
        tools.append({'type':'function','name':fn['name'],'description':fn.get('description',''),'parameters':fn['parameters'],'strict':fn.get('strict',False)})
    choice=body.get('tool_choice','auto')
    if isinstance(choice,dict): choice={'type':'function','name':choice['function']['name']}
    elif choice not in ('auto','none','required'): raise InvalidRequest('unsupported_tool_choice')
    effort=body.get('reasoning_effort','high')
    if effort not in ('low','medium','high','xhigh','max','ultra'): raise InvalidRequest('unsupported_effort')
    result={'model':body['model'],'instructions':'\n\n'.join(instructions),'input':inputs,
            'tools':tools,
            'tool_choice':choice,'parallel_tool_calls':body.get('parallel_tool_calls',False),
            'reasoning':{'effort':effort},'store':False,'stream':True,
            'include':['reasoning.encrypted_content'],'prompt_cache_key':session}
    budget=body.get('max_completion_tokens',body.get('max_tokens'))
    if budget is not None: result['max_output_tokens']=budget
    return result

def read_auth():
    path=Path.home()/'.codex/auth.json'
    # Only the normal, user-approved account credential; no credential discovery.
    if path.is_symlink() or path.stat().st_size>1024*1024: raise RuntimeError('normal_codex_auth_unavailable')
    with path.open() as f: tokens=json.load(f)['tokens']
    access=tokens['access_token'];account=tokens.get('account_id')
    if not isinstance(access,str) or any(c in access for c in '\r\n'): raise RuntimeError('invalid_auth')
    return access,account

def upstream(body):
    token,account=read_auth()
    conn=http.client.HTTPSConnection('chatgpt.com',timeout=None,context=ssl.create_default_context())
    headers={'Authorization':'Bearer '+token,'Content-Type':'application/json','Accept':'text/event-stream','User-Agent':'codex-cli/0.160.0','OpenAI-Beta':'responses=experimental'}
    if account: headers['ChatGPT-Account-ID']=account
    try:
        conn.request('POST','/backend-api/codex/responses',json.dumps(body).encode(),headers)
        response=conn.getresponse()
        if response.status!=200:
            raw=response.read(8192)
            # No headers/auth are ever returned. Preserve provider error for diagnosis.
            raise RuntimeError('provider_http_'+str(response.status)+': '+raw.decode(errors='replace'))
        final=None
        for line in response:
            if not line.startswith(b'data: '): continue
            data=line[6:].strip()
            if data==b'[DONE]': continue
            event=json.loads(data)
            if event.get('type')=='response.completed': final=event['response']
            elif event.get('type') in ('response.failed','error'):
                raise RuntimeError('provider_failed:'+json.dumps(event.get('error',event.get('response',{}).get('error'))))
        if final is None: raise RuntimeError('missing_completed_response')
        return final
    finally: conn.close()

def to_chat(response,session,continuations):
    if response.get('status')!='completed': raise RuntimeError('incomplete_provider_response')
    text=[];calls=[];opaque=[]
    for item in response.get('output',[]):
        if item['type']=='message': text.extend(x['text'] for x in item.get('content',[]) if x.get('type')=='output_text')
        elif item['type']=='function_call':
            if item.get('namespace') not in (None,'functions'): raise RuntimeError('unexpected_tool_namespace')
            calls.append({'id':item['call_id'],'type':'function','function':{'name':item['name'],'arguments':item['arguments']}})
        elif item['type']=='reasoning' and item.get('encrypted_content'): opaque.append(item)
        elif item['type']!='reasoning': raise RuntimeError('unexpected_provider_output')
    message={'role':'assistant','content':'\n'.join(text)}
    if calls: message['tool_calls']=calls
    if opaque:
        handle='ora_codex_continuation_'+uuid.uuid4().hex
        continuations[(session,handle)]=opaque
        message['reasoning_content']=handle
    usage=response.get('usage')
    chat_usage=None
    if isinstance(usage,dict):
        chat_usage={'prompt_tokens':usage.get('input_tokens'),'completion_tokens':usage.get('output_tokens'),'total_tokens':usage.get('total_tokens'),
                    'prompt_tokens_details':usage.get('input_tokens_details',{}),'completion_tokens_details':usage.get('output_tokens_details',{})}
    return {'id':response['id'],'object':'chat.completion','created':int(time.time()),'model':response.get('model'),
            'choices':[{'index':0,'message':message,'finish_reason':'tool_calls' if calls else 'stop'}],'usage':chat_usage}

class Bridge(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,key,audit):
        super().__init__(address,Handler);self.key=key;self.audit=audit;self.continuations={};self.lock=threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send_json(self,status,value):
        raw=json.dumps(value).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    def do_GET(self):
        if self.path=='/health': return self.send_json(200,{'ready':True,'transport':'codex_account_compatibility','no_model_claim':True})
        self.send_json(404,{'error':'not_found'})
    def do_POST(self):
        if self.path!='/v1/chat/completions': return self.send_json(404,{'error':'not_found'})
        if not secrets.compare_digest(self.headers.get('Authorization',''),'Bearer '+self.server.key): return self.send_json(401,{'error':'unauthorized'})
        session=self.headers.get('X-Session-ID','')
        if not re.fullmatch(r'[A-Za-z0-9:._-]{1,200}',session): return self.send_json(400,{'error':'X-Session-ID_required'})
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=MAX_BODY: raise InvalidRequest('invalid_content_length')
            body=json.loads(self.rfile.read(n))
            def exchange():
                with self.server.lock:
                    request=convert(body,session,self.server.continuations)
                folder=self.server.audit/hashlib.sha256(session.encode()).hexdigest()/uuid.uuid4().hex
                folder.mkdir(parents=True,mode=0o700)
                dump(folder/'request.json',body);dump(folder/'responses-request.json',request)
                started=time.time()
                try:
                    response=upstream(request)
                    dump(folder/'responses-result.json',response)
                    with self.server.lock:
                        result=to_chat(response,session,self.server.continuations)
                    dump(folder/'result.json',result)
                    dump(folder/'timing-usage.json',{'started_unix':started,'finished_unix':time.time(),'elapsed_seconds':time.time()-started,'usage':response.get('usage'),'status':'completed'})
                    return result
                except Exception as e:
                    dump(folder/'timing-usage.json',{'started_unix':started,'finished_unix':time.time(),'elapsed_seconds':time.time()-started,'usage':None,'status':'failed','error':str(e)[:2000]});raise
            # Validate before committing a streaming 200 response.
            convert(body,session,self.server.continuations)
            if not body.get('stream'): return self.send_json(200,exchange())
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Cache-Control','no-cache');self.end_headers()
            future=concurrent.futures.Future()
            def work():
                try: future.set_result(exchange())
                except BaseException as e: future.set_exception(e)
            threading.Thread(target=work,daemon=True).start()
            # Heartbeats keep the socket alive without imposing a call deadline.
            while True:
                try: result=future.result(timeout=15);break
                except concurrent.futures.TimeoutError:
                    self.wfile.write(b': waiting for model; no call deadline\n\n');self.wfile.flush()
                except Exception as e:
                    self.wfile.write(('data: '+json.dumps({'error':{'message':str(e)[:2000]}})+'\n\n').encode());self.wfile.flush();return
            message=dict(result['choices'][0]['message']);message.pop('role',None)
            if 'tool_calls' in message:
                message['tool_calls']=[{'index':i,**v} for i,v in enumerate(message['tool_calls'])]
            chunk={'id':result['id'],'object':'chat.completion.chunk','created':result['created'],'model':result['model'],'choices':[{'index':0,'delta':{'role':'assistant',**message},'finish_reason':None}]}
            for v in [chunk,{**chunk,'choices':[{'index':0,'delta':{},'finish_reason':result['choices'][0]['finish_reason']}]},{**chunk,'choices':[],'usage':result['usage']}]:
                self.wfile.write(('data: '+json.dumps(v)+'\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()
        except InvalidRequest as e: self.send_json(400,{'error':str(e)})
        except Exception as e: self.send_json(502,{'error':str(e)[:2000]})

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8319);p.add_argument('--key-file',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);a=p.parse_args()
    os.umask(0o077)
    key=a.key_file.read_text().strip()
    if len(key)<24: raise SystemExit('Local gateway key too short')
    a.audit.mkdir(parents=True,exist_ok=True,mode=0o700)
    Bridge(('127.0.0.1',a.port),key,a.audit).serve_forever()
if __name__=='__main__':main()
