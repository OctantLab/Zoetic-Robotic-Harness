"""Host-only read-only failure evidence. Never exported to the policy workspace.

Stop triggers are facts; possible physical causes remain hypotheses. Contact
identity and separation stay in this private recorder, never in action receipts.
"""
from collections import Counter
import gzip
import json
import time
from pathlib import Path
from isaac_storage import atomic_write_text
import numpy as np


def _tag(row, channel):
    """Private-marker test (robodojo_generic/private_marker.py); no effect unless that test is enabled."""
    try:
        import private_marker
        return private_marker.tag(row, channel)
    except Exception:
        return row


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def readback(session):
    from pxr import PhysxSchema
    import omni.usd
    stage=omni.usd.get_context().get_stage()
    result = {}
    manager = session.environment.robot_manager
    for arm, robot in session.robots.items():
        art = manager.robot_key[manager.robot_list.index(robot)]
        row = {'joint_names': list(art.joint_names), 'body_names': list(art.body_names),
               'gravity_disabled_config': bool(art.cfg.spawn.rigid_props.disable_gravity),
               'missing': {}}
        row['gravity_disabled_by_body']={}
        for path in art.root_physx_view.link_paths[0]:
            prim=stage.GetPrimAtPath(path)
            attr=PhysxSchema.PhysxRigidBodyAPI(prim).GetDisableGravityAttr()
            value=attr.Get() if attr else None
            row['gravity_disabled_by_body'][str(path)]=value
        for name, getter in {'effort_limit': 'get_dof_max_forces',
                             'velocity_limit': 'get_dof_max_velocities',
                             'stiffness': 'get_dof_stiffnesses',
                             'damping': 'get_dof_dampings',
                             'body_mass_kg': 'get_masses',
                             'body_inertia_kg_m2': 'get_inertias'}.items():
            try:
                row[name] = array(getattr(art.root_physx_view, getter)())[0].tolist()
            except Exception as exc:
                row[name] = None
                row['missing'][name] = type(exc).__name__ + ': ' + str(exc)
        result[arm] = row
    return result


def explain(receipt, samples=(), contacts=(), *, contact_available=False):
    """Evidence-conservative multi-cause explanation; no fabricated root cause."""
    codes = set()
    def visit(item):
        if isinstance(item, dict):
            for key, value in item.items():
                if key in ('failure_code', 'code') and isinstance(value, str):
                    codes.add(value)
                visit(value)
        elif isinstance(item, list):
            for value in item: visit(value)
    visit(receipt)
    arms = {}
    for arm, value in receipt.get('arms', {}).items():
        progress = value.get('motion_progress') or {}
        selected = [s['arms'][arm] for s in samples if arm in s.get('arms', {})]
        hints = []
        pd_limit_fraction = None
        if selected:
            flags = []
            for s in selected:
                q, target, velocity = (np.asarray(s[k]) for k in ('q', 'target', 'velocity'))
                k, d, limit = (np.asarray(s[k]) for k in ('stiffness', 'damping', 'effort_limit'))
                demand = k * (target - q) - d * velocity
                ids = s['arm_indices']
                flags.append(bool(np.any(np.abs(demand[ids]) >= limit[ids] * .98)))
            pd_limit_fraction = sum(flags)/len(flags)
            if pd_limit_fraction:
                hints.append('estimated_PD_demand_at_or_above_limit; not measured_drive_torque')
        force_peaks=[float(np.max(np.linalg.norm(s['net_contact_forces_w_N'],axis=-1)))
                     for s in selected if s.get('net_contact_forces_w_N') is not None]
        if force_peaks and max(force_peaks)>.1:
            hints.append('nonzero_robot_link_contact_force_observed; contact_identity_and_causality_unresolved')
        if progress.get('outcome') == 'still_moving_at_window_end':
            hints.append('execution_window_ended_before_arrival')
        if progress.get('outcome') == 'stalled':
            hints.append('low_joint_progress_rule_triggered; collision_vs_tracking_bias_unresolved')
        arms[arm] = {'trigger': progress.get('outcome'),
                     'progress': progress, 'pose_error': value.get('pose_error'),
                     'planning_diagnostics': value.get('planning_diagnostics'),
                     'estimated_PD_limit_fraction': pd_limit_fraction,
                     'peak_robot_link_net_contact_force_N':max(force_peaks) if force_peaks else None,
                     'possible_causes': hints}
    separations = [c['separation_m'] for e in contacts for c in e.get('contacts', [])
                   if c.get('separation_m') is not None]
    pairs={}
    for event in contacts:
        key=(event.get('actor0'),event.get('actor1'))
        pair=pairs.setdefault(key,{'actor0':key[0],'actor1':key[1],
            'sampled_events':0,'force_bearing_samples':0,'peak_reported_normal_force_N':None,
            'minimum_reported_separation_m':None,'first_physics_step':None,'last_physics_step':None})
        pair['sampled_events']+=1
        forces=[abs(c['normal_force_N']) for c in event.get('contacts',[]) if c.get('normal_force_N') is not None]
        separation=[c['separation_m'] for c in event.get('contacts',[]) if c.get('separation_m') is not None]
        if forces:
            pair['peak_reported_normal_force_N']=max(pair['peak_reported_normal_force_N'] or 0,max(forces))
            if max(forces)>.1:pair['force_bearing_samples']+=1
        if separation:
            previous=pair['minimum_reported_separation_m']
            pair['minimum_reported_separation_m']=min(separation) if previous is None else min(previous,min(separation))
        if event.get('source')=='physics_tensor_per_step':
            step=event['physics_step']
            if pair['first_physics_step'] is None:pair['first_physics_step']=step
            pair['last_physics_step']=step
    return {'schema': 'b601-private-stop-diagnosis.v1',
            'action_id': receipt.get('action_id'), 'action': receipt.get('action'),
            'status': receipt.get('execution_status'), 'trigger_codes': sorted(codes), 'arms': arms,
            'contact_reporting_active': contact_available, 'contact_events': len(contacts),
            'minimum_reported_separation_m': min(separations) if separations else None,
            'private_contact_pairs':list(pairs.values()),
            'root_cause_status': 'not_uniquely_identified',
            'limitations': ['contact presence alone does not prove it caused the stop',
                'no contact reports do not prove no collision or tunnelling',
                'implicit PD effort estimate is not a calibrated motor torque measurement',
                'old runs without telemetry cannot be retrospectively certified']}


# Keep every partner of a task subject, including unexpected supports and contacts.
# Other tasks retain the full subscribed scene until a narrower scope is verified.
SUBJECT_PATHS = {
    'stack_blocks': ('/rigid/block/',),
    'stack_bowls': ('/rigid/bowl/',),
    'deposit_coin': ('/rigid/coin/', '/geometry/piggy_bank/'),
    'play_Xylophone': ('/rigid/mallet/', '/geometry/xylophone/'),
}


def retain_pair(task, actors):
    scopes = SUBJECT_PATHS.get(task)
    return not scopes or any('robot' in actor.lower() or any(scope in actor for scope in scopes)
                             for actor in actors)


class DriveDiagnostics:
    def __init__(self, session):
        self.session = session
        self.root = Path(session.output_root)/'private-drive-diagnostics'
        self.root.mkdir(mode=0o700)
        self.config = readback(session)
        (self.root/'readback.json').write_text(json.dumps(self.config, indent=2))
        self.stream = gzip.open(self.root/'physics.jsonl.gz', 'wt', compresslevel=1)
        self.contact_enabled = session.config.get('contact_diagnostics', True)
        self.source_stream = gzip.open(self.root/'source-contacts.jsonl.gz', 'xt', compresslevel=1) if self.contact_enabled else None
        self.task = session.config.get('task')
        self.totals = {name: Counter(headers_seen=0, retained=0, filtered=0) for name in ('callback', 'current_step_buffer')}
        self.windows = {}
        self.interface = None
        self.context = None
        self.samples = []
        self.contacts = []
        self.errors = []
        self.count = 0
        self.subscription = None
        self.closed = False
        self.contact_views={}
        self.contact_paths={}
        self.last_context=None
        if self.contact_enabled:
            try:
                from omni.physx import get_physx_simulation_interface
                self.interface = get_physx_simulation_interface()
                self.subscription = self.interface.subscribe_contact_report_events(self.on_contacts)
            except Exception as exc:
                self.errors.append({'contact_subscription': repr(exc)})
        self.write_coverage('collecting', self.subscription is not None)
        manager=session.environment.robot_manager
        contact_capabilities={}
        for arm,robot in session.robots.items():
            if not self.contact_enabled:
                contact_capabilities[arm] = {'available': False, 'reason': 'contact_diagnostics_disabled'}
                continue
            art=manager.robot_key[manager.robot_list.index(robot)]
            try:
                from pxr import PhysxSchema,UsdPhysics
                import omni.usd
                paths=list(art.root_physx_view.link_paths[0])
                stage=omni.usd.get_context().get_stage()
                missing=[p for p in paths if not stage.GetPrimAtPath(p).HasAPI(PhysxSchema.PhysxContactReportAPI)]
                if missing:raise RuntimeError('Contact report schema missing on robot links: '+repr(missing))
                filters=[]
                for prim in stage.Traverse():
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        filters.append(str(prim.GetPath()))
                    elif prim.HasAPI(UsdPhysics.CollisionAPI):
                        ancestor=prim.GetParent()
                        while ancestor and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):ancestor=ancestor.GetParent()
                        if not ancestor:filters.append(str(prim.GetPath()))
                filters=sorted(set(filters))
                view=art._physics_sim_view.create_rigid_contact_view(paths,filter_patterns=[filters]*len(paths),max_contact_data_count=8192)
                if view.sensor_count!=len(paths):raise RuntimeError(f'Contact sensor count {view.sensor_count} != expected {len(paths)}')
                self.contact_views[arm]=view
                if view.filter_count==len(filters):self.contact_paths[arm]=(paths,filters)
                contact_capabilities[arm]={'available':True,'body_paths':paths,'sensor_count':view.sensor_count,
                                           'filter_paths':filters,'filter_count':view.filter_count,
                                           'pair_identity_mapping_verified':view.filter_count==len(filters),
                                           'known_contact_validation':'pending'}
            except Exception as exc:
                contact_capabilities[arm]={'available':False,'error':repr(exc)}
        (self.root/'contact-capabilities.json').write_text(json.dumps(contact_capabilities,indent=2))
        original = session.environment.sim_step
        def traced_step(*args, **kwargs):
            before = session._clock()
            result = original(*args, **kwargs)
            if self.context and not self.closed:
                after = session._clock()
                if self.contact_enabled:
                    self.sample_buffer(before, after)
                self.sample()
            return result
        session.environment.sim_step = traced_step

    def _record_reports(self, headers, data, *, source_step=None):
        from pxr import PhysicsSchemaTools
        direct = source_step is not None
        method = 'current_step_buffer' if direct else 'callback'
        stream = self.source_stream if direct else self.stream
        counts = self.totals[method]
        counts['headers_seen'] += len(headers)
        clock = self.session._clock()
        self.windows.setdefault(method, [clock, clock])[1] = clock
        context = self.context or ({} if direct else self.last_context) or {}
        for h in headers:
            actor0, actor1 = (str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0, h.actor1))
            if not retain_pair(self.task, (actor0, actor1)):
                counts['filtered'] += 1
                continue
            row = {'kind': 'contact', 'source': method, 'actor0': actor0, 'actor1': actor1,
                   'collider0': str(PhysicsSchemaTools.intToSdfPath(h.collider0)),
                   'collider1': str(PhysicsSchemaTools.intToSdfPath(h.collider1)),
                   'action_id': context.get('action_id'), 'contact_event_physics_step': source_step,
                   'contacts': []}
            if direct:
                row['buffer_read_physics_clock'] = clock
                row['action_association'] = 'sampled_action'
            else:
                row.update(callback_delivery_physics_clock=clock, delivered_outside_action=self.context is None,
                           action_association='live_segment' if self.context else 'last_segment_unverified')
            for i in range(h.contact_data_offset, h.contact_data_offset+h.num_contact_data):
                c = data[i]
                separation = getattr(c, 'separation', None)
                row['contacts'].append({'separation_m': float(separation) if separation is not None and np.isfinite(separation) else None,
                                        'impulse': list(c.impulse), 'normal': list(c.normal), 'position': list(c.position)})
            _tag(row, 'source_contact' if direct else 'contact_report')
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            counts['retained'] += 1
            if not direct and self.context:
                self.contacts.append(row)

    def on_contacts(self, headers, data):
        if self.closed:
            return
        try:
            self._record_reports(headers, data)
        except Exception as exc:
            self.totals['callback']['failed_batches'] += 1
            if len(self.errors) < 30:
                self.errors.append({'contact_callback': repr(exc)})

    def sample_buffer(self, before, after):
        # The native API exposes a one-step buffer. A callback has no source index.
        # Never assign this stamp to a deferred callback or to a multi-step interval.
        counts = self.totals['current_step_buffer']
        reason = None
        if after != before + 1:
            reason = 'physics_clock_did_not_advance_exactly_once'
        elif self.interface is None:
            reason = 'physx_contact_interface_unavailable'
        else:
            try:
                headers, data, *_ = self.interface.get_contact_report()
                if self.session._clock() != after:
                    raise ValueError('physics clock advanced during contact read')
                self._record_reports(headers, data, source_step=after)
            except Exception as exc:
                reason = repr(exc)
        counts['unavailable_steps' if reason else 'sampled_steps'] += 1
        marker = {'kind': 'source_sample', 'physics_step': after, 'previous_step': before,
                  'available': reason is None, 'missing_reason': reason}
        self.source_stream.write(json.dumps(marker)+'\n')

    def sample(self):
        try:
            manager = self.session.environment.robot_manager
            row = {'kind': 'physics', **self.context, 'physics_step': self.session._clock(),
                   'wall_time': time.time(), 'physics_dt_s': .004, 'arms': {}}
            for arm, robot in self.session.robots.items():
                art = manager.robot_key[manager.robot_list.index(robot)]
                fields = {'q': 'joint_pos', 'velocity': 'joint_vel', 'target': 'joint_pos_target',
                          'stiffness': 'joint_stiffness', 'damping': 'joint_damping',
                          'effort_limit': 'joint_effort_limits'}
                value = {name: array(getattr(art.data, field))[0].tolist() for name, field in fields.items()}
                value['arm_indices'] = [art.joint_names.index(n) for n in robot.arm_joints_name]
                value['tcp'] = self.session._proprioception()['end_effectors'][arm]['pose_xyz_xyzw']
                value['measured_joint_force'] = None
                value['net_contact_forces_w_N']=None
                if arm in self.contact_views:
                    value['net_contact_forces_w_N']=array(self.contact_views[arm].get_net_contact_forces(dt=.004)).tolist()
                    if arm in self.contact_paths:
                        try:self.sample_contacts(arm)
                        except Exception as exc:
                            if len(self.errors)<30:self.errors.append({'detailed_contacts':repr(exc)})
                try:
                    value['measured_joint_force'] = array(art.root_physx_view.get_dof_projected_joint_forces())[0].tolist()
                except Exception:
                    value['measured_joint_force_unavailable'] = True
                row['arms'][arm] = value
            self.samples.append(_tag(row, 'drive_sample'))
            self.stream.write(json.dumps(row, allow_nan=False)+'\n')
            self.count += 1
        except Exception as exc:
            if len(self.errors)<30: self.errors.append({'sample': repr(exc)})

    def sample_contacts(self,arm):
        forces,points,normals,separations,counts,starts=map(array,self.contact_views[arm].get_contact_data(dt=.004))
        body_paths,filters=self.contact_paths[arm]
        for i,j in np.argwhere(counts>0):
            actor0, actor1 = body_paths[i], filters[j]
            start=int(starts[i,j]);count=int(counts[i,j]);end=start+count
            if end>len(forces):raise RuntimeError('Contact buffer capacity exceeded')
            row={'kind':'contact','source':'physics_tensor_per_step',**self.context,
                 'physics_step':self.session._clock(),'actor0':actor0,'actor1':actor1,
                 'contacts':[{'normal_force_N':float(forces[k].item()),'position':points[k].tolist(),
                    'normal':normals[k].tolist(),'separation_m':float(separations[k].item())} for k in range(start,end)]}
            self.contacts.append(_tag(row, 'contact_tensor'))
            self.stream.write(json.dumps(row,allow_nan=False)+'\n')

    def receipt(self, value):
        aid = value['action_id']
        samples = [s for s in self.samples if s['action_id']==aid]
        contacts = [c for c in self.contacts if c['action_id']==aid]
        diagnosis = explain(value, samples, contacts, contact_available=self.subscription is not None)
        diagnosis['recorder_errors'] = self.errors; _tag(diagnosis, 'stop_diagnosis')
        with (self.root/'actions.jsonl').open('a') as stream:
            stream.write(json.dumps(diagnosis)+'\n')
        self.samples = []; self.contacts = []
        self.flush()

    def flush(self):
        self.stream.flush()
        if self.source_stream:
            self.source_stream.flush()

    def close(self):
        if self.closed:return
        self.closed = True
        subscribed = self.subscription is not None
        self.subscription = None
        self.stream.close()
        if self.source_stream:
            self.source_stream.close()
        self.write_coverage('finished', subscribed)
        (self.root/'completion.json').write_text(json.dumps({'samples': self.count, 'errors': self.errors,
            'complete': not self.errors, 'private_only': True}, indent=2))

    def write_coverage(self, state, subscribed):
        coverage = {
            'task': self.task, 'private_only': True, 'callback_subscribed': subscribed,
            'state': state if self.contact_enabled else 'not_collected',
            'missing_reason': None if self.contact_enabled else 'contact_diagnostics_disabled',
            'scope': 'robot and every contact involving task subjects' if self.task in SUBJECT_PATHS else 'all subscribed pairs',
            'subject_path_components': SUBJECT_PATHS.get(self.task),
            'capture_after': 'diagnostics attached after environment initialization',
            'source_scope': 'independent get_contact_report() read after each single native physics step of an active action',
            'callback_scope': 'all deliveries after subscription; callback header has no source index',
            'clock_bounds_by_channel': self.windows, 'counts': self.totals,
            'source_archive': 'source-contacts.jsonl.gz' if self.contact_enabled else None,
        }
        atomic_write_text(self.root/'contact-coverage.json', json.dumps(coverage, indent=2), mode=0o600)
