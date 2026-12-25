import gzip
import json
from types import SimpleNamespace

import pytest
from zoetic.raw_contacts import RawContacts, action_scope, native_header, iter_records, copy_native_vector, speculative_only, verified_native_read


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
    copied = list(iter_records(recorder.root))
    assert len(list(recorder.root.iterdir())) == 2
    assert [(v['delivery_step'], v['source_step']) for v in copied] == [(8, None), (None, 9)]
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
    assert list(iter_records(recorder.root))[0]['available'] is False


def test_action_association_clears_on_exception():
    backend = SimpleNamespace(_raw_contacts=SimpleNamespace(active_action=None), _action_seq=3)
    @action_scope
    def fail(backend):
        assert backend._raw_contacts.active_action == 'act-0004'
        raise ValueError
    with pytest.raises(ValueError):
        fail(backend)
    assert backend._raw_contacts.active_action is None

def test_equal_payload_keeps_channels_clocks_and_distinct_geometry(tmp_path):
    with pytest.raises(ValueError):
        RawContacts(tmp_path, 'cpu', batch_rows=0)
    recorder = RawContacts(tmp_path, 'cpu')
    for channel, sep in [('callback', -.01), ('direct', -.01), ('direct', -.02)]:
        recorder.append(dict(channel=channel, read_step=7, headers=[{'contacts':[{'separation':sep}]}]))
    recorder.close()
    raw = [json.loads(s) for s in gzip.decompress((recorder.root/'contacts.jsonl.gz').read_bytes()).splitlines()]
    assert raw[1]['headers'][0]['contacts_ref'] == [0,0]
    assert 'contacts_ref' not in raw[2]['headers'][0]
    assert [r['headers'][0]['contacts'][0]['separation'] for r in iter_records(recorder.root)] == [-.01,-.01,-.02]

def test_unresponsive_writer_has_bounded_close(tmp_path):
    import os
    import signal
    import time
    recorder = RawContacts(tmp_path, 'cpu', writer_timeout=.3)
    os.kill(recorder.worker.pid, signal.SIGSTOP)
    recorder.append({'headers': []})
    started = time.monotonic()
    with pytest.raises(OSError):
        recorder.close()
    assert time.monotonic()-started < 3
    assert recorder.worker.poll() is not None

def test_native_device_coverage_geometry_and_type_guard():
    assert verified_native_read('cpu', 0)
    assert not verified_native_read('cuda:0', 0)
    assert verified_native_read('cuda:0', 1)
    class Native:
        def __getstate__(self):
            return (4,5,6)
    assert copy_native_vector(Native(), Native) == (4,5,6)
    assert copy_native_vector([1,2,3], Native) == (1,2,3)
    header = dict(type='CONTACT_PERSIST', contacts=[dict(separation=.002, impulse=[0,0,0])])
    assert speculative_only(header)
    for separation in [None, -.001, .0015, float('nan')]:
        assert not speculative_only(dict(header, contacts=[dict(separation=separation, impulse=[0,0,0])]))
    assert not speculative_only(dict(header, type='CONTACT_LOST'))
    assert not speculative_only(dict(header, num_friction_anchors_data=1))
