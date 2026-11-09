"""Trusted public transaction client: resumable robot-only feedback."""
import json
from pathlib import Path
import threading
import time
import uuid
from control_protocol import command_id, validate_result

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value,allow_nan=False));temp.replace(path)

class QueueActuator:
    def __init__(self,directory):
        self.root=Path(directory);self.lock=threading.Lock();self.lease=None;self.requests={}
        for name in ('commands','replies','statuses','cancels'):(self.root/name).mkdir(parents=True,exist_ok=True)

    def request_capture(self):
        requested=time.monotonic_ns();write(self.root/'capture_requests'/(uuid.uuid4().hex+'.json'),{'requested_ns':requested})
        deadline=time.monotonic()+120
        if self.lease and not self.lease['revoked']:
            deadline=min(deadline,self.lease['expires_monotonic_ns']/1e9)
        while time.monotonic()<deadline:
            p=self.root/'capture_completed.json'
            if p.exists() and json.loads(p.read_text()).get('timestamp_ns',0)>=requested:return
            time.sleep(.01)
        raise TimeoutError('capture_timeout')

    def begin(self,duration_s):
        with self.lock:
            self.lease={'lease_id':uuid.uuid4().hex,'revoked':False,'expires_monotonic_ns':time.monotonic_ns()+int(duration_s*1e9)}
            write(self.root/'lease.json',self.lease);return self.lease['lease_id']

    def stop(self):
        with self.lock:
            if self.lease:self.lease['revoked']=True;write(self.root/'lease.json',self.lease)
        # Queryable command identities survive lease/program termination.
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            unresolved=[rid for rid in self.requests if not self.status(rid)['terminal']]
            if not unresolved:return {'status':'revoked','terminal_confirmed':True}
            for rid in unresolved:write(self.root/'cancels'/(rid+'.json'),{})
            time.sleep(.02)
        return {'status':'revoked','terminal_confirmed':False,'pending_command_ids':unresolved}

    def status(self,request_id):
        rid=command_id(request_id)
        if rid not in self.requests:raise ValueError('Unknown command for this run')
        for folder in ('replies','statuses'):
            p=self.root/folder/(rid+'.json')
            if p.is_file():
                v=validate_result(json.loads(p.read_text()))
                if v['request_id']!=rid:raise ValueError('Command identity mismatch')
                return v
        return dict(request_id=rid,status='accepted',error=None,terminal=False,executed=False,
                    elapsed_sim_s=0.,joint_positions=None,joint_error=None,arm_status='pending',
                    gripper_status='unavailable',lease_valid=bool(self.lease and not self.lease['revoked']
                        and time.monotonic_ns()<self.lease['expires_monotonic_ns']))

    def cancel(self,request_id):
        self.status(request_id);write(self.root/'cancels'/(request_id+'.json'),{})
        return self.status(request_id)

    def wait(self,request_id,timeout_s=120.):
        if type(timeout_s) not in (float,int) or not 0<timeout_s<=600:raise ValueError('Invalid wait timeout')
        deadline=time.monotonic()+timeout_s
        while True:
            result=self.status(request_id)
            if result['terminal'] or time.monotonic()>=deadline:return result
            if not self.lease or self.lease['revoked'] or time.monotonic_ns()>=self.lease['expires_monotonic_ns']:
                self.cancel(request_id);return dict(result,status='pending_stop',lease_valid=False)
            time.sleep(.02)

    def command(self,operation,args,lease_id,*,wait=True,request_id=None):
        rid=command_id(request_id or uuid.uuid4().hex)
        signature=json.dumps([operation,args],sort_keys=True,allow_nan=False)
        with self.lock:
            if rid in self.requests:
                if self.requests[rid]!=signature:raise ValueError('Command ID reused for different motion')
            else:
                if not self.lease or self.lease['revoked'] or self.lease['lease_id']!=lease_id or time.monotonic_ns()>=self.lease['expires_monotonic_ns']:
                    raise RuntimeError('Motion lease invalid')
                if any(not self.status(other)['terminal'] for other in self.requests):raise ValueError('Previous motion has no terminal acknowledgement')
                self.requests[rid]=signature
                write(self.root/'commands'/(rid+'.json'),dict(request_id=rid,lease_id=lease_id,op=operation,args=args,expires_monotonic_ns=self.lease['expires_monotonic_ns']))
        if not wait:return self.status(rid)
        while True:
            result=self.status(rid)
            if result['terminal']:return result
            if not self.lease or self.lease['revoked'] or time.monotonic_ns()>=self.lease['expires_monotonic_ns']:
                self.cancel(rid)
                return dict(result,status='pending_stop',lease_valid=False)
            time.sleep(.02)
