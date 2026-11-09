"""Audited, narrow sensor/actuator gateway with revocable motion leases."""
import base64
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid
from audit import canonical
from geometry import GeometryService


def atomic_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as f:
        f.write(canonical(obj));f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


from queue_client import QueueActuator
from control_protocol import public_error


class Broker:
    def __init__(self, sensors, audit, robot_config, *, actuator=None, episode_id='episode', calibration=None):
        self.sensors=sensors;self.audit=audit;self.robot=robot_config;self.actuator=actuator
        self.episode_id=episode_id;self.lease_id=None;self.revoked=True
        self.started_ns=0;self.last_observation=None;self.lock=threading.Lock()
        self.geometry=GeometryService(sensors,robot_config,calibration)
        self.publish_observation=None

    def begin(self, duration_s):
        with self.lock:
            self.revoked=False
            self.lease_id=self.actuator.begin(duration_s) if self.actuator else uuid.uuid4().hex
            return self.lease_id

    def stop(self, reason='stop'):
        # Always revoke even if the recorder itself has failed.
        with self.lock:
            self.revoked=True
            result=self.actuator.stop() if self.actuator else {'status':'revoked'}
        return result

    def call(self, operation, args):
        try:
            return self._call(operation,args)
        except (ValueError,TypeError,KeyError) as exc:
            self.audit.record('tool_error',canonical(public_error(exc)),{'operation':operation})
            raise
        except BaseException:
            self.stop('broker failure')
            raise

    def _call(self, operation, args):
        if not isinstance(args,dict): raise ValueError('Invalid arguments')
        ctx={'episode_id':self.episode_id,'operation':operation}
        self.audit.record('tool_request',canonical(args),ctx)
        if operation=='stop':
            if set(args)-{'reason'}: raise ValueError('Unknown stop fields')
            result=self.stop(args.get('reason','stop'))
        elif operation=='observe':
            if args: raise ValueError('observe accepts no scene identifiers')
            if self.actuator is not None and hasattr(self.actuator,'request_capture'):
                self.actuator.request_capture()
            result=self.sensors.rpc_observation()
            if self.publish_observation:self.publish_observation(self.sensors.cache[result['packet']['observation_id']])
            self.last_observation=result['packet']['observation_id']
        elif operation in ('command_status','cancel_command'):
            if set(args)!={'request_id'} or self.actuator is None: raise ValueError('Invalid command query')
            result=getattr(self.actuator,'status' if operation=='command_status' else 'cancel')(**args)
        elif operation=='wait_command':
            if not {'request_id'}<=set(args) or set(args)-{'request_id','timeout_s'} or self.actuator is None:raise ValueError('Invalid command wait')
            result=self.actuator.wait(**args)
        elif operation=='depth_roi':
            if not {'camera','bbox'}<=set(args) or set(args)-{'camera','bbox','observation_id'}:
                raise ValueError('Invalid depth request')
            result=self.sensors.depth_roi(**args)
        elif operation in ('geometry_query','mark_point','placement_query'):
            # Explicit signatures reject extrinsics, file paths, scene IDs,
            # and all other fields. No simulator or ORA backend is reachable.
            result=getattr(self.geometry,operation)(**args)
        elif operation=='progress':
            # A claim is logged as a claim; never upgrades verification by itself.
            if set(args)-{'message','details'} or not isinstance(args.get('message'),str):
                raise ValueError('Invalid progress claim')
            result={'status':'claim_recorded','verified':False}
        elif operation in ('move_joints','gripper'):
            with self.lock:
                if self.revoked: raise RuntimeError('Execution revoked')
                lease_id=self.lease_id
            if self.actuator is None: raise RuntimeError('No live actuator connected')
            if self.last_observation is None: raise RuntimeError('Observe before requesting movement')
            if hasattr(self.actuator,'request_capture'): self.actuator.request_capture()
            value=self.sensors.read()
            if self.publish_observation:self.publish_observation(value)
            if time.monotonic_ns()-min(value['received_monotonic_ns'],value['packet']['timestamp_ns'])>2_000_000_000:
                raise RuntimeError('Sensor stream stale')
            args=dict(args);wait=args.pop('wait',True);rid=args.pop('request_id',None)
            if type(wait) is not bool:raise ValueError('wait must be boolean')
            if operation=='move_joints':
                if set(args)!={'positions','duration_s'}: raise ValueError('Invalid joint request')
                q=args['positions']
                if isinstance(q,list) and len(q)==6:q=q+list(value['packet']['robot']['joint_positions'][-2:])
            else:
                if not {'opening_m','duration_s'}<=set(args) or set(args)-{'opening_m','duration_s','mode','effort_limit_n'}: raise ValueError('Invalid gripper request')
                opening=args['opening_m']
                if type(opening) not in (float,int) or not math.isfinite(opening) or not 0<=opening<=.1:
                    raise ValueError('Invalid gripper displacement sum')
                q=list(value['packet']['robot']['joint_positions']);q[-2:]=[opening/2]*2
                if args.get('mode')=='maintain':q=list(value['packet']['robot']['joint_positions'])
            duration=args['duration_s']; limits=self.robot['execution_limits']
            if type(duration) not in (float,int) or not math.isfinite(duration) or not limits['min_duration_s']<=duration<=limits['max_duration_s']:
                raise ValueError('Invalid duration')
            if not isinstance(q,list) or len(q)!=8: raise ValueError('Expected eight joint coordinates')
            initial=value['packet']['robot']['joint_positions']
            for i,(position,joint) in enumerate(zip(q,self.robot['joints'][:8])):
                bound=joint['limits']
                if type(position) not in (float,int) or not math.isfinite(position) or not bound['lower']<=position<=bound['upper']:
                    raise ValueError('Joint limit exceeded')
                # Adapter uses smoothstep whose peak velocity is 1.5*delta/T.
                if 1.5*abs(position-initial[i])/duration>limits['velocity'][i]:
                    raise ValueError('Velocity limit exceeded')
            result=self.actuator.command(operation,args,lease_id,wait=wait,request_id=rid)
        else:
            raise ValueError('Operation outside approved data/control interface')
        self.audit.record('tool_response',canonical(result),ctx)
        if operation in ('geometry_query','mark_point','placement_query'):
            self.geometry.remember(result)
        return result
