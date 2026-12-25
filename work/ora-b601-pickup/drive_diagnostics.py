"""Host-only read-only failure evidence. Never exported to the policy workspace.

Stop triggers are facts; possible physical causes remain hypotheses. Contact
identity and separation stay in this private recorder, never in action receipts.
"""
from collections import Counter
from contact_archive import ContactArchive
import json
import math
import sys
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


def _contact_vector(value, native_type):
    # Isaac's Float3 state is an owned tuple of the three component values.
    # Sequence-valued adapters and test fixtures keep their ordinary iteration semantics.
    if type(value) is native_type:
        return native_type.__getstate__(value)
    return list(value)


def _write_row(stream, row):
    if isinstance(stream, ContactArchive):
        stream.append(row)
    else:
        stream.write(json.dumps(row, allow_nan=False) + '\n')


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


SPECULATIVE_SEPARATION_M = 0.0015
STATIC_SCENE_TOKENS = ('/background/', '/table/', '/ground', '/room/', '/wall/')

# Keep every partner of a task subject, including unexpected supports and contacts.
# Tasks outside SUBJECT_PATHS retain robot pairs plus physically interacting non-distractor scene pairs.
SUBJECT_PATHS = {
    'stack_blocks': ('/rigid/block/',),
    'stack_blocks_random': ('/rigid/block/',),
    'stack_blocks_by_language': ('/rigid/block/', '/rigid/cube/'),
    'stack_bowls': ('/rigid/bowl/',),
    'stack_bowls_random': ('/rigid/bowl/',),
    'deposit_coin': ('/rigid/coin/', '/geometry/piggy_bank/'),
    'play_Xylophone': ('/rigid/mallet/', '/geometry/xylophone/'),
    'classify_objects': ('/rigid/', '/geometry/basket'),
    'insert_tubes': ('/rigid/test_tube/', '/rigid/tube/'),
    'hang_mugs': ('/rigid/mug/',),
    'hang_mugs_random': ('/rigid/mug/',),
    'push_T': ('/rigid/',),
}


def is_robot_pair(actors):
    return any('robot' in actor.lower() for actor in actors)


def _is_known_distractor(actor, distractor_paths=()):
    return any(actor == dp or actor.startswith(dp + '/') for dp in distractor_paths)


def _is_static_or_distractor(actor, distractor_paths=()):
    low = actor.lower()
    return _is_known_distractor(actor, distractor_paths) or any(tok in low for tok in STATIC_SCENE_TOKENS)


def retain_pair(task, actors, *, distractor_paths=()):
    if is_robot_pair(actors):
        return True
    if all(_is_static_or_distractor(actor, distractor_paths) for actor in actors):
        return False
    scopes = SUBJECT_PATHS.get(task)
    if scopes:
        return any(
            any(scope in actor for scope in scopes) and not _is_known_distractor(actor, distractor_paths)
            for actor in actors
        )
    return True


def has_physical_interaction(contacts, *, max_separation_m=SPECULATIVE_SEPARATION_M):
    """True when at least one contact point carries non-zero impulse or finite separation <= max_separation_m."""
    for c in contacts:
        imp = c.get('impulse') if isinstance(c, dict) else getattr(c, 'impulse', None)
        if imp is not None and any(float(v) != 0.0 for v in imp):
            return True
        sep = c.get('separation_m') if isinstance(c, dict) else getattr(c, 'separation', None)
        if sep is not None and math.isfinite(float(sep)) and float(sep) <= max_separation_m:
            return True
    return False


def _raw_contacts_interact(data, offset, count, *, max_separation_m=SPECULATIVE_SEPARATION_M, native_vector=None):
    if count <= 0:
        return False
    vec_state = native_vector.__getstate__ if native_vector is not None else None
    for i in range(offset, offset + count):
        c = data[i]
        imp = c.impulse
        if vec_state is not None and type(imp) is native_vector:
            ix, iy, iz = vec_state(imp)
            if ix != 0.0 or iy != 0.0 or iz != 0.0:
                return True
        else:
            if imp[0] != 0.0 or imp[1] != 0.0 or imp[2] != 0.0:
                return True
        sep = getattr(c, 'separation', None)
        if sep is not None and math.isfinite(float(sep)) and float(sep) <= max_separation_m:
            return True
    return False


def _extract_distractor_paths(session):
    try:
        lm = session.environment.scene_manager.layout_manager
        out = []
        for group in (lm.object_records_by_type or {}).values():
            records = getattr(group, 'layout_records_by_env', None) or []
            for row in (records[0] if records else ()):
                if isinstance(row, dict) and not row.get('label') and row.get('prim_path'):
                    out.append(str(row['prim_path']))
        return tuple(sorted(set(out)))
    except Exception:
        return ()


class DriveDiagnostics:
    distractor_paths = ()
    _defer_non_robot_callback = False

    def __init__(self, session):
        self.session = session
        self.root = Path(session.output_root)/'private-drive-diagnostics'
        self.root.mkdir(mode=0o700)
        self.config = readback(session)
        (self.root/'readback.json').write_text(json.dumps(self.config, indent=2))
        self.stream = ContactArchive(self.root/'physics.jsonl.gz', batch_rows=512)
        self.contact_enabled = session.config.get('contact_diagnostics', True)
        self.source_stream = ContactArchive(self.root/'source-contacts.jsonl.gz', exclusive=True, batch_rows=512) if self.contact_enabled else None
        self.task = session.config.get('task')
        self.distractor_paths = _extract_distractor_paths(session)
        self.totals = {
            'callback': Counter(headers_seen=0, retained=0, filtered=0, dropped_speculative_zero_impulse=0, deduped_to_source_buffer=0),
            'current_step_buffer': Counter(headers_seen=0, retained=0, filtered=0, dropped_speculative_zero_impulse=0),
        }
        self.action_filter_counts = Counter(headers_seen=0, retained=0, filtered=0, dropped_speculative_zero_impulse=0, deduped_to_source_buffer=0)
        self._path_cache = {}
        self._defer_non_robot_callback = False
        self._deferred_callback_rows = []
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
            active = bool(self.context and not self.closed)
            self._defer_non_robot_callback = bool(
                active and self.contact_enabled and self.source_stream is not None and self.interface is not None
            )
            self._has_stamped_callback = False
            self._deferred_callback_rows = []
            try:
                result = original(*args, **kwargs)
            except BaseException:
                self._flush_deferred_callbacks()
                self._defer_non_robot_callback = False
                raise
            if active and not self.closed:
                after = session._clock()
                written = Counter()
                try:
                    if self.contact_enabled and self.source_stream is not None:
                        self.sample_buffer(before, after, written=written)
                finally:
                    self._flush_deferred_callbacks(written)
                    self._defer_non_robot_callback = False
                self.sample()
            else:
                self._flush_deferred_callbacks()
                self._defer_non_robot_callback = False
            return result
        session.environment.sim_step = traced_step

    def _sdf_path(self, raw_id):
        if isinstance(raw_id, str):
            return raw_id
        cache = getattr(self, '_path_cache', None)
        if cache is None:
            cache = self._path_cache = {}
        found = cache.get(raw_id)
        if found is None:
            from pxr import PhysicsSchemaTools
            found = str(PhysicsSchemaTools.intToSdfPath(raw_id))
            cache[raw_id] = found
        return found

    @staticmethod
    def _contact_key(row, step):
        return (step, row['actor0'], row['actor1'], row['collider0'], row['collider1'],
                row.get('event_type'), json.dumps(row['contacts'], allow_nan=False))

    def _flush_deferred_callbacks(self, written=None):
        pending = getattr(self, '_deferred_callback_rows', None)
        if not pending:
            return
        counts = self.totals['callback']
        act_counts = getattr(self, 'action_filter_counts', None)
        for row, reported_step in pending:
            # Native callbacks carry a delivery clock, which can lag the event.
            # Only an explicit source stamp from a reporting adapter is comparable.
            if written and reported_step is not None:
                key = self._contact_key(row, reported_step)
                if written[key] > 0:
                    written[key] -= 1
                    counts['deduped_to_source_buffer'] += 1
                    if act_counts is not None:
                        act_counts['deduped_to_source_buffer'] += 1
                    continue
            _tag(row, 'contact_report')
            _write_row(self.stream, row)
            counts['retained'] += 1
            if act_counts is not None:
                act_counts['retained'] += 1
        pending.clear()

    def _record_reports(self, headers, data, *, source_step=None, written=None):
        direct = source_step is not None
        method = 'current_step_buffer' if direct else 'callback'
        stream = self.source_stream if direct else self.stream
        counts = self.totals[method]
        act_counts = getattr(self, 'action_filter_counts', None)
        counts['headers_seen'] += len(headers)
        if act_counts is not None:
            act_counts['headers_seen'] += len(headers)
        clock = self.session._clock()
        if hasattr(self, 'windows'):
            self.windows.setdefault(method, [clock, clock])[1] = clock
        context = self.context or ({} if direct else getattr(self, 'last_context', None)) or {}
        distractors = getattr(self, 'distractor_paths', ())
        defer_non_robot = (not direct) and bool(getattr(self, '_defer_non_robot_callback', False))
        native_vector = getattr(sys.modules.get('carb'), 'Float3', None)
        vec_state = native_vector.__getstate__ if native_vector is not None else None
        pair_cache = getattr(self, '_pair_cache', None)
        if pair_cache is None:
            pair_cache = self._pair_cache = {}
        for h in headers:
            actor0, actor1 = self._sdf_path(h.actor0), self._sdf_path(h.actor1)
            pair_key = (actor0, actor1)
            cached_pair = pair_cache.get(pair_key)
            if cached_pair is None:
                ret_flag = retain_pair(self.task, pair_key, distractor_paths=distractors)
                rob_flag = is_robot_pair(pair_key) if ret_flag else False
                if len(pair_cache) < 8192:
                    pair_cache[pair_key] = (ret_flag, rob_flag)
            else:
                ret_flag, rob_flag = cached_pair
            if not ret_flag:
                counts['filtered'] += 1
                if act_counts is not None:
                    act_counts['filtered'] += 1
                continue
            robot_involved = rob_flag
            start = h.contact_data_offset
            num_pts = h.num_contact_data
            if not robot_involved and not _raw_contacts_interact(data, start, num_pts, native_vector=native_vector):
                counts['dropped_speculative_zero_impulse'] += 1
                if act_counts is not None:
                    act_counts['dropped_speculative_zero_impulse'] += 1
                continue
            row = {'kind': 'contact', 'source': method, 'actor0': actor0, 'actor1': actor1,
                   'collider0': self._sdf_path(h.collider0),
                   'collider1': self._sdf_path(h.collider1),
                   'action_id': context.get('action_id'), 'contact_event_physics_step': source_step,
                   'event_type': str(h.type) if hasattr(h, 'type') else None, 'contacts': []}
            if direct:
                row['buffer_read_physics_clock'] = clock
                row['action_association'] = 'sampled_action'
            else:
                row.update(callback_delivery_physics_clock=clock, delivered_outside_action=self.context is None,
                           action_association='live_segment' if self.context else 'last_segment_unverified')
            if num_pts > 1:
                min_pos_sep = math.inf
                min_pos_entry = None
                keep = []
                for i in range(start, start + num_pts):
                    c = data[i]
                    raw_imp = c.impulse
                    imp = vec_state(raw_imp) if (vec_state is not None and type(raw_imp) is native_vector) else list(raw_imp)
                    raw_sep = getattr(c, 'separation', None)
                    sep = float(raw_sep) if raw_sep is not None and math.isfinite(raw_sep) else None
                    ix, iy, iz = imp
                    if ix != 0.0 or iy != 0.0 or iz != 0.0 or sep is None or sep <= 0.0:
                        keep.append((i, imp, sep))
                    elif sep < min_pos_sep:
                        min_pos_sep = sep
                        min_pos_entry = (i, imp, sep)
                if min_pos_entry is not None:
                    ins_i = min_pos_entry[0]
                    pos = 0
                    while pos < len(keep) and keep[pos][0] < ins_i:
                        pos += 1
                    keep.insert(pos, min_pos_entry)
                omitted = num_pts - len(keep)
                if omitted:
                    row['omitted_zero_impulse_points'] = omitted
                pts_out = row['contacts']
                for i, imp, sep in keep:
                    c = data[i]
                    pts_out.append({
                        'separation_m': sep,
                        'impulse': imp,
                        'normal': _contact_vector(c.normal, native_vector),
                        'position': _contact_vector(c.position, native_vector),
                    })
            else:
                for i in range(start, start + num_pts):
                    c = data[i]
                    separation = getattr(c, 'separation', None)
                    row['contacts'].append({
                        'separation_m': float(separation) if separation is not None and math.isfinite(separation) else None,
                        'impulse': _contact_vector(c.impulse, native_vector),
                        'normal': _contact_vector(c.normal, native_vector),
                        'position': _contact_vector(c.position, native_vector),
                    })
            if defer_non_robot and not robot_involved:
                reported_step = getattr(h, 'contact_event_physics_step', None)
                if reported_step is not None:
                    self._has_stamped_callback = True
                self._deferred_callback_rows.append((row, reported_step))
                continue
            _tag(row, 'source_contact' if direct else 'contact_report')
            _write_row(stream, row)
            counts['retained'] += 1
            if act_counts is not None:
                act_counts['retained'] += 1
            if (direct and written is not None and not robot_involved
                    and getattr(self, '_has_stamped_callback', False)):
                written[self._contact_key(row, source_step)] += 1
            if not direct and self.context and robot_involved:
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

    def sample_buffer(self, before, after, *, written=None):
        # The native API exposes a one-step buffer. A callback has no source index.
        # Never assign this stamp to a deferred callback or to a multi-step interval.
        counts = self.totals['current_step_buffer']
        reason = None
        header_count = None
        if after != before + 1:
            reason = 'physics_clock_did_not_advance_exactly_once'
        elif self.interface is None:
            reason = 'physx_contact_interface_unavailable'
        else:
            try:
                headers, data, *_ = self.interface.get_contact_report()
                header_count = len(headers)
                if self.session._clock() != after:
                    raise ValueError('physics clock advanced during contact read')
                self._record_reports(headers, data, source_step=after, written=written)
                cfg = getattr(self.session, 'config', {})
                if header_count == 0 and cfg.get('task') == 'fill_egg_holder' and str(cfg.get('physics_device')).startswith('cuda'):
                    reason = 'empty_native_read_on_cuda_unverified'
            except Exception as exc:
                reason = repr(exc)
        counts['unavailable_steps' if reason else 'sampled_steps'] += 1
        marker = {'kind': 'source_sample', 'physics_step': after, 'previous_step': before,
                  'available': reason is None, 'missing_reason': reason, 'native_header_count': header_count}
        _write_row(self.source_stream, marker)
        return reason is None

    def sample(self):
        try:
            manager = self.session.environment.robot_manager
            row = {'kind': 'physics', **self.context, 'physics_step': self.session._clock(),
                   'wall_time': time.time(), 'physics_dt_s': .004, 'arms': {}}
            proprio_ee = self.session._proprioception()['end_effectors'] if self.session.robots else {}
            for arm, robot in self.session.robots.items():
                art = manager.robot_key[manager.robot_list.index(robot)]
                fields = {'q': 'joint_pos', 'velocity': 'joint_vel', 'target': 'joint_pos_target',
                          'stiffness': 'joint_stiffness', 'damping': 'joint_damping',
                          'effort_limit': 'joint_effort_limits'}
                value = {name: array(getattr(art.data, field))[0].tolist() for name, field in fields.items()}
                value['arm_indices'] = [art.joint_names.index(n) for n in robot.arm_joints_name]
                value['tcp'] = proprio_ee[arm]['pose_xyz_xyzw']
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
            _write_row(self.stream, row)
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
            _write_row(self.stream, row)

    def receipt(self, value):
        aid = value['action_id']
        samples = [s for s in self.samples if s['action_id']==aid]
        contacts = [c for c in self.contacts if c['action_id']==aid]
        diagnosis = explain(value, samples, contacts, contact_available=self.subscription is not None)
        act_counts = getattr(self, 'action_filter_counts', None)
        if act_counts is not None:
            diagnosis['contact_filter'] = {
                'headers_seen': int(act_counts.get('headers_seen', 0)),
                'retained': int(act_counts.get('retained', 0)),
                'filtered': int(act_counts.get('filtered', 0)),
                'dropped_speculative_zero_impulse': int(act_counts.get('dropped_speculative_zero_impulse', 0)),
                'deduped_to_source_buffer': int(act_counts.get('deduped_to_source_buffer', 0)),
            }
            act_counts.clear()
            act_counts.update(headers_seen=0, retained=0, filtered=0, dropped_speculative_zero_impulse=0, deduped_to_source_buffer=0)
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
        try:
            self._flush_deferred_callbacks()
        except Exception as exc:
            self.errors.append({'deferred_callback_close': repr(exc)})
        subscribed = self.subscription is not None
        self.subscription = None
        for archive in (self.stream, self.source_stream):
            if archive is not None:
                try:
                    archive.close()
                except Exception as exc:
                    self.errors.append({'archive_close': repr(exc)})
        self.write_coverage('incomplete' if self.errors else 'finished', subscribed)
        (self.root/'completion.json').write_text(json.dumps({'samples': self.count, 'errors': self.errors,
            'complete': not self.errors, 'private_only': True}, indent=2))

    def write_coverage(self, state, subscribed):
        cb = self.totals.get('callback', {})
        sb = self.totals.get('current_step_buffer', {})
        coverage = {
            'task': self.task, 'private_only': True, 'callback_subscribed': subscribed,
            'state': state if self.contact_enabled else 'not_collected',
            'missing_reason': None if self.contact_enabled else 'contact_diagnostics_disabled',
            'scope': ('robot and every physically interacting contact involving task subjects'
                      if self.task in SUBJECT_PATHS else
                      'robot and every physically interacting contact involving non-distractor scene objects'),
            'subject_path_components': SUBJECT_PATHS.get(self.task),
            'speculative_separation_threshold_m': SPECULATIVE_SEPARATION_M,
            'distractor_paths_excluded': len(getattr(self, 'distractor_paths', ())),
            'capture_after': 'diagnostics attached after environment initialization',
            'source_scope': 'independent get_contact_report() read after each single native physics step of an active action',
            'callback_scope': 'robot contacts on every delivery; non-robot callbacks retained unless an explicit source step and complete contact payload match a written source row one-to-one',
            'clock_bounds_by_channel': self.windows, 'counts': self.totals,
            'contact_filter': {
                'headers_seen': int(cb.get('headers_seen', 0) + sb.get('headers_seen', 0)),
                'retained': int(cb.get('retained', 0) + sb.get('retained', 0)),
                'filtered': int(cb.get('filtered', 0) + sb.get('filtered', 0)),
                'dropped_speculative_zero_impulse': int(cb.get('dropped_speculative_zero_impulse', 0) + sb.get('dropped_speculative_zero_impulse', 0)),
                'deduped_to_source_buffer': int(cb.get('deduped_to_source_buffer', 0)),
            },
            'source_archive': 'source-contacts.jsonl.gz' if self.contact_enabled else None,
        }
        atomic_write_text(self.root/'contact-coverage.json', json.dumps(coverage, indent=2), mode=0o600)
