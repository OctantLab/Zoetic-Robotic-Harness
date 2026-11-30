"""Memory switches of a task run (user decision 2026-11-12). Pure Python, no simulator imports.

Two independent switches, both off by default, valid in every information mode:

* ``--single-run-memory-hindsight``  the model works in one continuous conversation for the whole task run: every earlier
  round and every single request stays in its context, billed as cached input. Off = today's behaviour: each round is a new
  conversation that gets the last round's full tool results and a digest of the earlier rounds.
* ``--todos-run-memory-hindsight``   experience collected from other task runs (our own dataset) is given to the model.
  This is the user's explicit exception to the run-isolation rule in AGENTS.md: the run manifest lists where the
  experience came from, and results are reported separately from runs without it.

This module is the single place that says what each switch means, what the run manifest must state, and where the pieces
live. ``IMPLEMENTED`` gates the launcher: a switch that is not finished cannot start a run.
"""
import json
import os
import shutil
import uuid
from pathlib import Path


def _atomic_write_text(path, text, *, mode=0o644):
    """Sibling temp (0o600) + fsync + close + chmod + os.replace (fuse2fs O_TRUNC safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex[:8] + '.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path

SINGLE = 'single_run_memory_hindsight'
ALL_RUNS = 'todos_run_memory_hindsight'
#: A switch may start a run only when its whole path is finished and checked.
IMPLEMENTED = {SINGLE: True, ALL_RUNS: False}
REMAINING = {
    SINGLE: '',
    ALL_RUNS: 'read-only mount of the selected cards in the sandbox, source list in the run manifest, isolation check, one paired model run '
              '(dataset and selection rule exist: tools/experience_extract.py; user decisions of 2026-11-12 are recorded there)'}


def switches(config):
    return {SINGLE: bool((config or {}).get(SINGLE)), ALL_RUNS: bool((config or {}).get(ALL_RUNS))}


def require_implemented(config):
    """Launcher gate. Raises ValueError naming what is still missing."""
    for name, on in switches(config).items():
        if on and not IMPLEMENTED[name]:
            raise ValueError(f'--{name.replace("_", "-")} is not available yet; still to do: {REMAINING[name]}')


def manifest_fields(config, experience_sources=None):
    """What public/task/manifest.json states about memory. With both switches off the two values are exactly the ones
    written since v0.2 ('prior_history_imported': False, 'memory_scope': 'this run only')."""
    on = switches(config)
    scope = 'this run only'
    if on[SINGLE]: scope = 'this run only; one continuous conversation across rounds'
    if on[ALL_RUNS]: scope += '; plus experience from other task runs (listed in experience_sources)'
    fields = {'prior_history_imported': bool(on[ALL_RUNS]), 'memory_scope': scope}
    if on[ALL_RUNS]: fields['experience_sources'] = list(experience_sources or [])
    return fields


def describe(config):
    """Plain record for config.json / reports: which switches are on and what the model gets about earlier rounds."""
    on = switches(config)
    return {'switches': on,
            'earlier_rounds': 'full conversation (every round and request)' if on[SINGLE] else 'last round in full + digest of earlier rounds',
            'other_task_runs': 'experience dataset' if on[ALL_RUNS] else 'nothing',
            'comparison_rule': 'compare only with a run of the same task, seed and model that differs in this switch alone'}


class Conversation:
    """Single-run memory: the CLI conversation of one task run.

    The CLI home lives in the run's private directory (Test container) and is mounted into the sandbox of this run only.
    ``request()`` is what a model call passes as ``conversation``; ``update()`` stores the thread id the call reports.
    ``checkpoint()`` / ``restore()`` keep a copy of the home as it was after the last finished round, so an attempt that is
    voided (memory guard, start failure) does not leave half a round in the conversation. Nothing here raises on a file
    problem: when the conversation cannot be kept or rolled back it is given up openly (``invalidate``), written to
    ``memory-events.jsonl``, and the next round is told that it starts a new conversation."""

    def __init__(self, run):
        self.run = Path(run); self.home = self.run / 'private-cli-home'; self.state_file = self.run / 'private-cli-thread.json'
        self.backup = self.run / 'private-cli-home.last-round'; self.events = self.run / 'memory-events.jsonl'

    def state(self):
        try: return json.loads(self.state_file.read_text())
        except Exception: return {'thread_id': None, 'rounds': []}

    def _save(self, state):
        try: _atomic_write_text(self.state_file, json.dumps(state, indent=1))
        except OSError: pass

    def event(self, kind, **fields):
        import time
        try:
            with self.events.open('a') as stream: stream.write(json.dumps({'unix_s': time.time(), 'event': kind, **fields}) + '\n')
        except OSError: pass

    def continued(self):
        """True when there is a conversation to resume."""
        return self.state()['thread_id'] is not None

    def request(self):
        return {'home': str(self.home), 'thread_id': self.state()['thread_id']}

    def update(self, message, round_index=None):
        reported = (message or {}).get('conversation') or {}
        state = self.state()
        if not reported.get('thread_id'):
            self.event('no_thread_reported', round=round_index, had_thread=state['thread_id'])
        elif state['thread_id'] not in (None, reported['thread_id']):
            state.setdefault('thread_changes', []).append({'round': round_index, 'from': state['thread_id'], 'to': reported['thread_id']})
            self.event('thread_changed', round=round_index, previous=state['thread_id'], now=reported['thread_id'])
        if reported.get('thread_id'): state['thread_id'] = reported['thread_id']
        state['rounds'].append({'round': round_index, 'thread_id': reported.get('thread_id'), 'resumed_thread_id': reported.get('resumed_thread_id'),
                                'audit_session': (message or {}).get('audit_session')})
        self._save(state)
        return state

    def sanitize(self):
        """Remove symbolic links from the CLI home (the model can write there; a link could point at a host path that a
        later host tool would follow). Returns how many were removed."""
        import os
        removed = []
        try:
            for folder, directories, files in os.walk(self.home, followlinks=False):
                for name in directories + files:
                    path = Path(folder) / name
                    if path.is_symlink():
                        try: path.unlink(); removed.append(str(path.relative_to(self.home)))
                        except OSError: pass
        except OSError: pass
        if removed: self.event('symlinks_removed', count=len(removed), examples=removed[:5])
        return len(removed)

    def checkpoint(self):
        """Copy of the home after a finished round. On failure the old copy is dropped (it would be a round behind)."""
        if not self.home.is_dir(): return False
        try:
            if self.backup.exists(): shutil.rmtree(self.backup)
            shutil.copytree(self.home, self.backup, symlinks=True)
            return True
        except OSError as exc:
            shutil.rmtree(self.backup, ignore_errors=True); self.event('checkpoint_failed', error=str(exc)[:200])
            return False

    def invalidate(self, reason):
        """Give the conversation up: later rounds start a new one and are told so."""
        state = self.state(); lost = state['thread_id']
        state['thread_id'] = None; state.setdefault('given_up', []).append({'thread_id': lost, 'reason': reason}); self._save(state)
        shutil.rmtree(self.home, ignore_errors=True); shutil.rmtree(self.backup, ignore_errors=True)
        self.event('conversation_given_up', thread_id=lost, reason=reason)

    def restore(self):
        """Back to the state after the last finished round (an empty home before the first). Never raises. Returns True
        when a conversation can be resumed afterwards."""
        import time
        had_thread = self.continued()
        for attempt in range(4):
            try:
                if self.home.exists(): shutil.rmtree(self.home)       # the killed CLI may still be writing for a moment
                if not had_thread: return False                        # nothing finished yet: start clean
                if not self.backup.is_dir():
                    self.invalidate('no copy of the last finished round to roll back to'); return False
                shutil.copytree(self.backup, self.home, symlinks=True)
                self.event('rolled_back'); return True
            except OSError as exc:
                error = str(exc)[:200]; time.sleep(.5)
        self.invalidate('roll back failed: ' + error)
        return False


class Experience:
    """All-runs memory: experience from other task runs. Contract only; nothing is mounted yet.

    When built, ``sources()`` names every task run the experience came from (goes into the run manifest), and ``mount()``
    returns a read-only directory for the sandbox. With the switch off no experience directory may exist in the sandbox;
    that is checked with a marker the same way as the private channels (private_marker.py)."""

    def __init__(self, config): self.config = config

    def sources(self): raise NotImplementedError(REMAINING[ALL_RUNS])

    def mount(self): raise NotImplementedError(REMAINING[ALL_RUNS])


def _strip_symlinks(root):
    if not Path(root).is_dir():
        return
    for folder, dirs, files in os.walk(root, topdown=True, followlinks=False):
        keep = []
        for d in dirs:
            p = Path(folder) / d
            if p.is_symlink():
                try: p.unlink()
                except OSError: pass
            else:
                keep.append(d)
        dirs[:] = keep
        for f in files:
            p = Path(folder) / f
            if p.is_symlink():
                try: p.unlink()
                except OSError: pass


def _clear_dir_contents(target):
    target = Path(target)
    if not target.is_dir():
        return
    def _on_err(func, path, _exc_info):
        try:
            os.chmod(os.path.dirname(path), 0o700)
            os.chmod(path, 0o700)
            func(path)
        except OSError:
            pass
    for child in list(target.iterdir()):
        if child.is_symlink() or not child.is_dir():
            try:
                child.unlink()
            except PermissionError:
                os.chmod(target, 0o700)
                os.chmod(child, 0o600)
                child.unlink()
        else:
            shutil.rmtree(child, onerror=_on_err)


class WorkspaceSnapshot:
    """Per-round backup & rollback of public/work and public/memory across voided/retried CLI attempts."""

    DIRS = ('work', 'memory')

    def __init__(self, run, public):
        self.run = Path(run)
        self.public = Path(public)
        self.snap_root = self.run / 'runtime' / f'.snap-{uuid.uuid4().hex[:10]}'
        self.captured = {}

    def take(self):
        self.snap_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        for name in self.DIRS:
            src = self.public / name
            if src.is_symlink() or not src.is_dir():
                continue
            _strip_symlinks(src)
            dst = self.snap_root / name
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst, symlinks=False)
            self.captured[name] = dst
        return self

    def restore(self):
        for name in self.DIRS:
            target = self.public / name
            snap_dir = self.captured.get(name)
            if target.is_symlink():
                target.unlink()
            if snap_dir is None:
                if target.is_dir():
                    _strip_symlinks(target)
                    _clear_dir_contents(target)
                    try:
                        target.rmdir()
                    except OSError:
                        pass
                continue
            target.mkdir(parents=True, exist_ok=True)
            _strip_symlinks(target)
            _clear_dir_contents(target)
            for item in snap_dir.iterdir():
                dest = target / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, symlinks=False)
                else:
                    shutil.copy2(item, dest)

    def cleanup(self):
        shutil.rmtree(self.snap_root, ignore_errors=True)

    def __enter__(self):
        return self.take()

    def __exit__(self, exc_type, exc, tb):
        self.cleanup()
