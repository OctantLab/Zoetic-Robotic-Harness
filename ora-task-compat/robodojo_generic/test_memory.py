"""Memory groundwork (v0.4.13) offline tests: the two switches, the continuous-conversation path of the model launcher,
and the guarantee that a run with both switches off is started and described exactly as before.

Run: PYTHONPATH=$R/ORA:$R/work $R/ora-runtime/robodojo-runtime/env/bin/python -m pytest -q -p no:cacheprovider test_memory.py
"""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'ora-codex-cli/runtime'))
import memory_modes as M  # noqa: E402
import native_codex as N  # noqa: E402

THREAD = '01a1d21d-8d61-7aa0-99a6-316d04f6bf86'
JOB = {'model': 'gpt-6-astra', 'system': 'SYS', 'reasoning_effort': 'high', 'image_names': ['approved-image-0.jpg'], 'output_schema': {'type': 'object'}}
SETTINGS = [('model_provider', 'audited'), ('model_providers.audited.name', 'Audited isolated Codex'), ('model_catalog_json', '/model-catalog.json'),
            ('model_providers.audited.base_url', 'http://x'), ('model_providers.audited.wire_api', 'responses'),
            ('model_providers.audited.requires_openai_auth', False), ('model_providers.audited.env_key', 'B601_DUMMY_GATEWAY_TOKEN'),
            ('model_providers.audited.supports_websockets', False), ('features.responses_websockets', False),
            ('features.responses_websockets_v2', False), ('web_search', 'disabled'), ('developer_instructions', 'SYS'), ('model_reasoning_effort', 'high')]
TAIL = [x for key, value in SETTINGS for x in ('-c', key + '=' + json.dumps(value))] + ['--image', '/workspace/approved-image-0.jpg',
                                                                                         '--output-schema', '/workspace/output-schema.json', '-']
V0411 = ['/native-codex', 'exec', '--ignore-user-config', '--ignore-rules', '--ephemeral', '--skip-git-repo-check',
         '--dangerously-bypass-approvals-and-sandbox', '--json', '--color', 'never', '--cd', '/workspace',
         '--output-last-message', '/workspace/final.txt', '--model', 'gpt-6-astra'] + TAIL


def test_command_line_without_memory_is_the_v0411_one():
    assert N.cli_argv(dict(JOB), 'http://x', '/native-codex') == V0411


def test_first_round_of_a_conversation_only_drops_ephemeral():
    argv = N.cli_argv(dict(JOB, conversation={'thread_id': None}), 'http://x', '/native-codex')
    assert argv == [a for a in V0411 if a != '--ephemeral']


def test_later_rounds_resume_the_same_thread():
    argv = N.cli_argv(dict(JOB, conversation={'thread_id': THREAD}), 'http://x', '/native-codex')
    assert argv[:4] == ['/native-codex', 'exec', 'resume', THREAD] and argv[-1] == '-'
    assert not {'--ephemeral', '--color', '--cd'} & set(argv) and '/workspace/final.txt' in argv and argv[-len(TAIL):] == TAIL


def test_conversation_request_is_validated(tmp_path):
    N.validate_conversation({'home': str(tmp_path / 'h'), 'thread_id': None}); N.validate_conversation({'home': str(tmp_path / 'h'), 'thread_id': THREAD})
    for bad in ({'home': 'relative', 'thread_id': None}, {'home': str(tmp_path), 'thread_id': 'x; rm -rf /'}, {'home': str(tmp_path)}, 'x',
                {'home': str(tmp_path), 'thread_id': None, 'extra': 1}):
        with pytest.raises(N.NativeError): N.validate_conversation(bad)
    value = {'model': 'gpt-6-astra', 'system': 's', 'prompt': 'p', 'images': [], 'episode_id': 'e', 'context': None}
    N.validate_generate(dict(value)); N.validate_generate(dict(value, conversation={'home': str(tmp_path), 'thread_id': None}))
    with pytest.raises(N.NativeError): N.validate_generate(dict(value, conversation={'home': 'x', 'thread_id': None}))


def test_sandbox_keeps_the_cli_home_only_when_asked(tmp_path):
    plain = N.sandbox_command(tmp_path, tmp_path / 'g.sock', 'tok')
    at = plain.index('/codexhome'); assert plain[at - 1] == '--dir'
    kept = N.sandbox_command(tmp_path, tmp_path / 'g.sock', 'tok', conversation_home=tmp_path / 'home')
    at = kept.index('/codexhome'); assert kept[at - 2:at + 1] == ['--bind', str(tmp_path / 'home'), '/codexhome']
    expected = list(plain); spot = expected.index('/codexhome'); expected[spot - 1:spot + 1] = ['--bind', str(tmp_path / 'home'), '/codexhome']
    assert kept == expected


def test_thread_id_is_read_from_the_cli_events(tmp_path):
    events = tmp_path / 'e.jsonl'; events.write_text('not json\n{"type":"thread.started","thread_id":"%s"}\n{"type":"turn.started"}\n' % THREAD)
    assert N.conversation_thread(events) == THREAD and N.conversation_thread(tmp_path / 'missing') is None


def test_manifest_statement_is_unchanged_with_both_switches_off():
    assert M.manifest_fields({}) == {'prior_history_imported': False, 'memory_scope': 'this run only'}
    assert M.manifest_fields({M.SINGLE: False, M.ALL_RUNS: False}) == M.manifest_fields({})
    single = M.manifest_fields({M.SINGLE: True}); assert single['prior_history_imported'] is False and 'continuous conversation' in single['memory_scope']
    both = M.manifest_fields({M.SINGLE: True, M.ALL_RUNS: True}, ['deposit_coin/formal-1'])
    assert both['prior_history_imported'] is True and both['experience_sources'] == ['deposit_coin/formal-1']


def test_public_manifest_file_is_the_same_as_before(tmp_path):
    import formal_io
    run = tmp_path / 'run'; run.mkdir(); (run / 'config.json').write_text(json.dumps({'task': 't'}))
    # The manifest is written before the robot design is published; publishing hard-links meshes from the data container,
    # which cannot work into pytest's temporary directory (other device) or in a git worktree without the robot files.
    try: formal_io.initialize_public(run)
    except OSError: pass
    if not (run / 'public/task/manifest.json').is_file(): pytest.skip('manifest was not reached in this checkout')
    manifest = json.loads((run / 'public/task/manifest.json').read_text())
    assert list(manifest) == ['run_id', 'prior_history_imported', 'cameras', 'native_resolution', 'memory_scope']
    assert manifest['prior_history_imported'] is False and manifest['memory_scope'] == 'this run only'


def test_unfinished_switches_cannot_start_a_run():
    M.require_implemented({}); M.require_implemented({M.SINGLE: False, M.ALL_RUNS: False})
    for name in (M.SINGLE, M.ALL_RUNS):
        if not M.IMPLEMENTED[name]:
            with pytest.raises(ValueError): M.require_implemented({name: True})
    source = (HERE / 'launch_formal.py').read_text()
    assert "'--single-run-memory-hindsight'" in source and "'--todos-run-memory-hindsight'" in source and 'memory_modes.require_implemented(config)' in source
    with pytest.raises(NotImplementedError): M.Experience({}).mount()


def test_conversation_state_checkpoint_and_rollback(tmp_path):
    c = M.Conversation(tmp_path); assert c.request() == {'home': str(tmp_path / 'private-cli-home'), 'thread_id': None}
    c.home.mkdir(); (c.home / 'session').write_text('round 0')
    c.update({'conversation': {'thread_id': THREAD, 'resumed_thread_id': None}, 'audit_session': 'a0'}, 0); assert c.checkpoint()
    assert c.request()['thread_id'] == THREAD
    (c.home / 'session').write_text('round 0 + half of round 1'); (c.home / 'junk').write_text('x')
    assert c.restore() and (c.home / 'session').read_text() == 'round 0' and not (c.home / 'junk').exists()
    c.update({'conversation': {'thread_id': THREAD, 'resumed_thread_id': THREAD}, 'audit_session': 'a1'}, 1)
    state = c.state(); assert [r['round'] for r in state['rounds']] == [0, 1] and 'thread_changes' not in state
    fresh = M.Conversation(tmp_path / 'other'); (tmp_path / 'other').mkdir(); assert fresh.restore() is False and fresh.request()['thread_id'] is None


def test_worker_passes_the_conversation_only_when_the_switch_is_on():
    source = (HERE / 'formal_worker.py').read_text()
    assert "memory_modes.Conversation(run) if memory_modes.switches(session.config)[memory_modes.SINGLE] else None" in source
    assert M.switches({}) == {M.SINGLE: False, M.ALL_RUNS: False} and M.describe({})['earlier_rounds'].startswith('last round in full')
