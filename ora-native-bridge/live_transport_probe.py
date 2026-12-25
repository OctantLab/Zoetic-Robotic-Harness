import json,time,uuid
from pathlib import Path
from codex_bridge import convert,upstream,to_chat,dump
p=Path(__file__).resolve().parent/'transport-probes'/uuid.uuid4().hex;p.mkdir(parents=True,mode=0o700)
body={'model':'gpt-6-astra','reasoning_effort':'high','messages':[{'role':'system','content':'This is an authorized robot interface connectivity test. Return exactly the requested marker. No robot or external tools are involved.'},{'role':'user','content':'Return ORA_NATIVE_READY'}],'max_completion_tokens':512}
r=convert(body,'setup:'+uuid.uuid4().hex,{})
dump(p/'request.json',r);t=time.time()
try:
 out=upstream(r);dump(p/'response.json',out);chat=to_chat(out,'setup',{})
 summary={'passed':'ORA_NATIVE_READY' in chat['choices'][0]['message']['content'],'model':out.get('model'),'usage':out.get('usage'),'elapsed_seconds':time.time()-t,'path':str(p)}
except Exception as e:summary={'passed':False,'error':str(e)[:2000],'elapsed_seconds':time.time()-t,'path':str(p)}
dump(p/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
