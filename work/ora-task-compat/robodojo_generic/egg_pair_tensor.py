"""M11 GPU PhysX egg-sensor normal matrices and separate friction patches."""
import math


def host(value):
    import numpy as np
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, 'detach') else value)


FILTERS = tuple(f'robot{arm}/gripper_{side}' for arm in (0, 1) for side in ('left', 'right')) + ('tray', 'lid')
EGGS = tuple(f'target{i}' for i in range(4))


class EggPairTensor:
    def __init__(self, sim, actors, dt):
        self.views = {}
        self.dt = dt
        self.scope = {'source': 'PhysX RigidContactView', 'sampling_phase': 'post_native_sim_step',
                      'dt_s': dt, 'frame': 'world', 'sensor_side': 'egg', 'force_unit': 'N', 'max_contact_data_count':1024,
                      'filter_mapping':'column order of unique literal filter paths supplied to PhysX',
                      'direction': 'native vector on egg sensor, world axes', 'position_unit': 'm',
                      'filter_keys': FILTERS, 'mappings': {}, 'unavailable': {}}
        for egg in EGGS:
            try:
                paths = [actors[k] for k in FILTERS]
                if not dt or dt <= 0 or not math.isfinite(dt):
                    raise ValueError('missing simulation timestep')
                if len(set(paths + [actors[egg]])) != len(paths) + 1 or any(
                        not p.startswith('/') or any(ch in p for ch in '*?[]') for p in paths + [actors[egg]]):
                    raise ValueError('expected distinct exact actor paths')
                view = sim.create_rigid_contact_view(actors[egg], paths, max_contact_data_count=1024)
                if (view.sensor_count, view.filter_count) != (1, len(paths)):
                    raise ValueError(f'view shape {view.sensor_count} x {view.filter_count}')
                self.views[egg] = view
                self.scope['mappings'][egg] = {'sensor_path': actors[egg], 'ordered_filter_paths': paths}
            except Exception as exc:
                self.scope['unavailable'][egg] = repr(exc)

    def sample(self, step):
        import numpy as np
        rows = {}
        for egg, view in self.views.items():
            row = rows[egg] = {}
            try:
                matrix = host(view.get_contact_force_matrix(self.dt))
                if matrix.shape != (1, len(FILTERS), 3) or not np.isfinite(matrix).all():
                    raise ValueError('invalid normal force matrix')
                row['normal_matrix_N'] = matrix[0].tolist()
            except Exception as exc:
                row['normal_error'] = repr(exc)
            try:
                forces, points, counts, starts = map(host, view.get_friction_data(self.dt))
                if counts.shape != (1,len(FILTERS)) or starts.shape != counts.shape:
                    raise ValueError('invalid pair index shape')
                patches = []
                for count, start in zip(counts[0], starts[0]):
                    n, i = int(count), int(start)
                    if n < 0 or n and (i < 0 or i+n > min(len(forces),len(points))):
                        raise ValueError('invalid patch range')
                    f, p = forces[i:i+n], points[i:i+n]
                    if f.shape != (n,3) or p.shape != (n,3) or not np.isfinite(f).all() or not np.isfinite(p).all():
                        raise ValueError('invalid friction patches')
                    patches.append({'forces_N': f.tolist(), 'positions_m': p.tolist()})
                row['friction_patches'] = patches
            except Exception as exc:
                row['friction_error'] = repr(exc)
        return {'source_step': step, 'eggs': rows}


def observe(scope, poses, geometry, publication_id, findings):
    if not scope:
        return {'available': False, 'reason': 'GPU pair tensor scope absent'}
    summary = {egg: {'normal_steps':0, 'friction_steps':0, 'nonzero_normal_steps_by_filter': [0]*len(FILTERS)}
               for egg in scope['mappings']}
    pairs = {}
    read_errors = {}
    for step, pose in sorted(poses.items()):
        sample = pose.get('gpu_pair_tensor', {})
        if sample.get('source_step') != step or pose.get('source_step') != step:
            continue
        for egg, row in sample['eggs'].items():
            stats = summary[egg]
            for channel in ('normal_error', 'friction_error'):
                if channel in row:
                    read_errors.setdefault(egg, {}).setdefault(channel, {'first_step':step, 'reason':row[channel]})
            if 'friction_patches' in row:
                stats['friction_steps'] += 1
            if 'normal_matrix_N' in row:
                stats['normal_steps'] += 1
                for i, vec in enumerate(row['normal_matrix_N']):
                    if any(vec):
                        stats['nonzero_normal_steps_by_filter'][i] += 1
                        key = (egg, FILTERS[i], pose.get('action_id'))
                        reading = {'source_step':step, 'normal_force_N':math.hypot(*vec), 'vector_N':vec}
                        rec = pairs.setdefault(key, {'first':reading, 'peak':reading})
                        if reading['normal_force_N'] > rec['peak']['normal_force_N']:
                            rec['peak'] = reading
    positive = []
    for (egg, actor, action), rec in pairs.items():
        for reading in rec.values():
            step = reading['source_step']
            visible = geometry(step, actor, egg)
            reading['visible'] = visible
            gap = visible.get('gap_mm')
            depth = visible.get('penetration_lower_bound_mm')
            if (gap or 0) > 0 or (depth or 0) > 0:
                kind = 'gpu_tensor_uncalibrated_' + ('visible_intersection' if (depth or 0)>0 else 'separated_surfaces')
                key = publication_id(kind, egg, actor, action, step)
                findings[key] = {'id':key, 'kind':kind, 'actor':actor.replace('/','.'),
                                 'egg':egg, 'action_id':str(action).replace('/','.') if action is not None else None,
                                 'source_step':step, 'normal_force_N':reading['normal_force_N'],
                                 'distance_m':gap/1000 if gap is not None else None,
                                 'penetration_m':depth/1000 if depth is not None else None,
                                 'channel':'gpu_tensor_normal_uncalibrated'}
        positive.append({'egg':egg, 'actor':actor, 'action_id':action, **rec})
    return {'scope': scope, 'observations': summary, 'pose_steps': len(poses),
            'first_read_errors':read_errors, 'first_and_peak_nonzero_by_action':positive, 'calibrated':False,
            'zero_interpretation':'zero normal matrix does not establish absence of physical load'}
