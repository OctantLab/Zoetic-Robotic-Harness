"""Benchmark worker: identical scripted joint motion under the configured PhysX device.

Phases (simulated seconds from bench-request.json):
  A  physics only      both arms follow the same sinusoidal joint targets, sim_step(render=False)
  B  physics + render  same motion, render on every native RoboDojo tick (0.04 s), fetch all camera buffers
  C  observe           full harness observe() (3 cameras RGB-D written to disk), physics paused
  D  idle              no new targets, physics only (objects resting)
Host-only diagnostic; nothing here is policy-visible. Object poses are read for a GPU/CPU consistency check.
"""
import argparse, json, math, os, resource, subprocess, sys, threading, time, traceback
from pathlib import Path


def save(p, v):
    t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(v, indent=2, ensure_ascii=False, default=str) + '\n'); t.replace(p)


class GpuSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.stop = False; self.pid = os.getpid(); self.samples = []
    def run(self):
        while not self.stop:
            try:
                apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                                '--format=csv,noheader,nounits'], text=True, timeout=10)
                tot = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                               '--format=csv,noheader,nounits'], text=True, timeout=10)
                mine = sum(int(b) for a, b in (l.split(',') for l in apps.strip().splitlines() if l.strip())
                           if int(a) == self.pid)
                used, util = [int(x) for x in tot.strip().splitlines()[0].split(',')]
                self.samples.append((time.time(), mine, used, util))
            except Exception:
                pass
            time.sleep(0.5)
    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return {}
        return {'process_vram_peak_MiB': max(x[1] for x in s), 'device_vram_peak_MiB': max(x[2] for x in s),
                'gpu_util_mean_pct': round(sum(x[3] for x in s) / len(s), 1), 'samples': len(s)}


def stats(ts):
    ts = sorted(ts); n = len(ts)
    if not n:
        return {}
    return {'steps': n, 'mean_ms': 1e3 * sum(ts) / n, 'p50_ms': 1e3 * ts[n // 2], 'p95_ms': 1e3 * ts[int(n * .95) - 1 if n > 1 else 0],
            'max_ms': 1e3 * ts[-1], 'total_s': sum(ts)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', type=Path, required=True); a = ap.parse_args()
    run = a.run.resolve(); cfg = json.loads((run / 'config.json').read_text()); req = json.loads((run / 'bench-request.json').read_text())
    from ora.environment.backends.robodojo import start_gate
    cache = run / 'runtime/cache/start-gate'; cache.mkdir(parents=True, exist_ok=True); start_gate.root = lambda: cache
    sampler = GpuSampler(); sampler.start()
    out = {'device': cfg['physics_device'], 'task': cfg['task'], 'layout_id': cfg['layout_id'], 'request': req,
           'host': {'cpu_count': os.cpu_count(), 'cpu_model': next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), None)},
           'phases': {}, 'notes': []}
    session = None; code = 1
    try:
        from adapter import make_session
        import backend_isaac
        import torch
        from truth_tools import scene_truth
        t0 = time.time(); c0 = os.times()
        session = make_session(cfg, run); session.start()
        t1 = time.time(); c1 = os.times()
        out['startup'] = {'wall_s': t1 - t0, 'cpu_s': (c1.user + c1.system) - (c0.user + c0.system), **sampler.window(t0, t1)}
        policy, host = backend_isaac.attach(session, run, 'acceptance')
        env = session.environment
        try:
            import carb
            st = carb.settings.get_settings()
            keys = ('/rtx/rendermode', '/rtx/translucency/enabled', '/rtx/reflections/enabled', '/rtx/indirectDiffuse/enabled',
                    '/rtx/post/aa/op', '/rtx/post/dlss/execMode', '/rtx/pathtracing/spp', '/rtx/shadows/enabled',
                    '/rtx/ambientOcclusion/enabled', '/rtx-transient/resourcemanager/enableTextureStreaming',
                    '/rtx-transient/resourcemanager/texturestreaming/memoryBudget', '/rtx-transient/dlssg/enabled',
                    '/app/window/hideUi', '/app/runLoops/main/rateLimitFrequency', '/physics/cudaDevice', '/physics/suppressReadback')
            out['render_settings_live'] = {k: st.get(k) for k in keys}
        except Exception as e:
            out['render_settings_live'] = {'error': repr(e)}
        dt = float(env.sim.sim.get_physics_dt()); ticks = max(1, round(0.04 / dt))
        out['physics_dt_s'] = dt; out['physics_steps_per_native_tick'] = ticks
        arms = {}
        for name, robot in sorted(session.robots.items()):
            art = env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
            names = list(art.joint_names)
            idx = [names.index(j) for j in ('joint1', 'joint2', 'joint3')]
            arms[name] = dict(art=art, idx=idx, q0=art.data.joint_pos.clone(), names=names)
        out['arm_joints'] = {k: v['names'] for k, v in arms.items()}
        out['articulation_device'] = {k: str(v['art'].device) for k, v in arms.items()}

        def poses(label):
            try:
                return scene_truth(session, {}, host_bench=True)   # host bench, no policy model (v0.4.9 guard)
            except Exception as e:
                return {'error': repr(e), 'at': label}

        def command(t):
            for k, (name, arm) in enumerate(sorted(arms.items())):
                q = arm['q0'].clone()
                for j, i in enumerate(arm['idx']):
                    q[0, i] = q[0, i] + 0.12 * math.sin(2 * math.pi * t / 4.0 + 0.7 * j + math.pi * k)
                arm['art'].set_joint_position_target(q)

        def tracking():
            err = {}
            for name, arm in arms.items():
                tgt = arm['art'].data.joint_pos_target[0, arm['idx']]; cur = arm['art'].data.joint_pos[0, arm['idx']]
                err[name] = float((tgt - cur).abs().max())
            return err

        def phase(label, sim_seconds, move, render_every):
            steps = int(round(sim_seconds / dt)); times = []; render_times = []
            k0 = session._clock(); w0 = time.time(); c0 = os.times(); track = []
            for s in range(steps):
                if move:
                    command(s * dt)
                do_render = bool(render_every) and (s % render_every == render_every - 1)
                ts = time.perf_counter(); env.sim_step(render=do_render)
                if do_render:
                    for view in env.capture_manager.tiled_cameras:
                        for kind in ('rgba', 'depth', 'distance_to_image_plane'):
                            try:
                                view.get_data(kind)
                            except Exception:
                                pass
                    render_times.append(time.perf_counter() - ts)
                else:
                    times.append(time.perf_counter() - ts)
                if move and s % 50 == 49:
                    track.append(tracking())
            w1 = time.time(); c1 = os.times()
            row = {'sim_seconds': steps * dt, 'wall_s': w1 - w0, 'real_time_factor': steps * dt / (w1 - w0),
                   'cpu_s': (c1.user + c1.system) - (c0.user + c0.system), 'physics_steps_counted': session._clock() - k0,
                   'physics_only_steps': stats(times), 'render_steps': stats(render_times), **sampler.window(w0, w1)}
            if track:
                row['tracking_max_abs_err_rad'] = {n: max(t[n] for t in track) for n in arms}
            out['phases'][label] = row; save(run / 'bench-results.json', out)
            print('PHASE', label, json.dumps({k: row[k] for k in ('wall_s', 'real_time_factor', 'cpu_s')}), flush=True)

        out['poses_initial'] = poses('initial')
        phase('A_physics_motion', req['physics_seconds'], True, 0)
        out['poses_after_A'] = poses('after_A')
        phase('B_render_motion', req['render_seconds'], True, ticks)
        out['poses_after_B'] = poses('after_B')
        diagnostics = getattr(session, 'drive_diagnostics', None)
        start_drain = time.perf_counter()
        if diagnostics:
            diagnostics.flush()
        out['observe_boundary'] = {'drain_s': time.perf_counter() - start_drain,
                                   'diagnostics_present': diagnostics is not None}
        parts = {}
        restores = []
        def measure(obj, name, key):
            original = getattr(obj, name)
            def timed(*args, **kwargs):
                tic = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    item = parts.setdefault(key, {'s': 0.0, 'calls': 0})
                    item['s'] += time.perf_counter() - tic
                    item['calls'] += 1
            setattr(obj, name, timed)
            restores.append((obj, name, original))
        from ora.environment.backends.robodojo import observation
        from PIL import Image
        import numpy as np
        if hasattr(session, '_read_observation_sensors'):
            measure(session, '_read_observation_sensors', 'sensor_read_inclusive')
        else:
            measure(env, 'get_obs', 'sensor_read_inclusive')
        measure(Image.Image, 'save', 'rgb_encode_and_write')
        measure(np, 'save', 'depth_write')
        measure(observation, 'write_json', 'metadata_write')
        measure(observation, 'file_hash', 'file_hash_read')
        w0 = time.time(); obs = []
        try:
            for i in range(req['observes']):
                ts = time.perf_counter()
                session.observe(run / 'bench-observe' / f'{i:02d}')
                obs.append(time.perf_counter() - ts)
        finally:
            for obj, name, original in reversed(restores):
                setattr(obj, name, original)
        out['phases']['C_observe'] = {'calls': len(obs), 'timers': parts, **stats(obs), **sampler.window(w0, time.time())}
        parts, restores = {}, []
        phase('D_idle', req['idle_seconds'], False, 0)
        # Time the production action recorder on the same scripted motion in a host-only fixture.
        if req.get('motion_recorder'):
            import isaac_storage
            from formal_execution import Recorder
            from PIL import Image
            measure(Recorder, 'on_step', 'recorder_inclusive')
            measure(Recorder, 'take', 'motion_frame_inclusive')
            measure(host, 'camera_frames', 'video_render_and_readback')
            measure(host, 'object_poses', 'object_poses')
            measure(policy, 'proprioception', 'robot_state')
            measure(Image.Image, 'save', 'frame_encode')
            measure(isaac_storage, 'atomic_write_bytes', 'atomic_write')
            recorder = Recorder(run, session, host)
            measure(recorder.motion, 'append', 'motion_journal_append_inclusive')
            measure(recorder.motion, 'wait_first', 'pending_chunk_wait')
            try:
                recorder.active = 'probe-sine'
                phase('E_motion_with_action_recorder', req['physics_seconds'], True, 0)
                out['action_recorder'] = {'timers': parts, 'frames_per_camera': recorder.count,
                                          'physics_rows': recorder.steps, 'note': 'Inclusive timers overlap. Drive/action-channel context and model waits are not included.'}
            finally:
                recorder.active = None
                drain_start = time.perf_counter()
                recorder.close()
                out['action_recorder']['final_drain_wall_s'] = time.perf_counter() - drain_start
                for obj, name, original in restores:
                    setattr(obj, name, original)
        out['poses_final'] = poses('final')
        out['joint_pos_final'] = {n: [float(x) for x in arm['art'].data.joint_pos[0]] for n, arm in arms.items()}
        out['max_rss_MiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        out['passed'] = True; code = 0
    except BaseException:
        out['error'] = traceback.format_exc(); print(out['error'], flush=True)
    finally:
        sampler.stop = True; out['vram_overall'] = sampler.window(0, time.time() + 1); save(run / 'bench-results.json', out)
        if session is not None:
            timer = threading.Timer(45, lambda: os._exit(code)); timer.daemon = True; timer.start()
            try:
                if getattr(session, 'drive_diagnostics', None):
                    session.drive_diagnostics.close()
                session.close()
            except BaseException:
                traceback.print_exc()
            finally:
                timer.cancel()
    return code


if __name__ == '__main__':
    c = main(); sys.stdout.flush(); sys.stderr.flush(); os._exit(c)
