import gzip
import json
from types import SimpleNamespace

import pytest
from zoetic.raw_contacts import RawContacts, action_scope, native_header


def test_native_payload_dual_clocks_and_partial_flush(tmp_path):
    point = SimpleNamespace(position=[1., 2., 3.], normal=[0, 0, 1], impulse=[0, 0, .25], separation=-.001)
    h = SimpleNamespace(actor0=1, actor1=2, collider0=3, collider1=4, type='PERSIST',
                        contact_data_offset=0, num_contact_data=2)
    record = native_header(h, [point, point], str)
    point.position[0] = 0
    assert record['contacts'][0]['position'] == (1., 2., 3.)
    assert record['contacts'][0] == record['contacts'][1]
    assert record['paths']['actor0'] == '1' and record['ids']['collider1'] == 4
    recorder = RawContacts(tmp_path, 'cpu', batch_rows=1, max_batches=1)
    recorder.active_action = 'act-0001'
    for delivery, source in [(8, None), (None, 9)]:
        recorder.append({'delivery_step': delivery, 'source_step': source, 'headers': [record]})
    recorder.close()
    files = sorted(recorder.root.glob('*.gz'))
    copied = [json.loads(gzip.decompress(p.read_bytes())) for p in files]
    assert len(files) == 2 and [(v['delivery_step'], v['source_step']) for v in copied] == [(8, None), (None, 9)]
    assert copied[0]['action_id'] == 'act-0001'


def test_worker_interruption_preserves_committed_chunks(tmp_path):
    recorder = RawContacts(tmp_path, 'cuda:0', batch_rows=4)
    recorder.append({'channel': 'direct', 'available': False})
    recorder.flush()
    recorder.worker.kill()
    recorder.worker.wait()
    recorder.append({'channel': 'callback'})
    with pytest.raises(OSError):
        recorder.close()
    files = list(recorder.root.glob('contacts-*.jsonl.gz'))
    assert len(files) == 1 and json.loads(gzip.decompress(files[0].read_bytes()))['available'] is False


def test_action_association_clears_on_exception():
    backend = SimpleNamespace(_raw_contacts=SimpleNamespace(active_action=None), _action_seq=3)
    @action_scope
    def fail(backend):
        assert backend._raw_contacts.active_action == 'act-0004'
        raise ValueError
    with pytest.raises(ValueError):
        fail(backend)
    assert backend._raw_contacts.active_action is None
