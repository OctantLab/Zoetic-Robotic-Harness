import gzip
import json
from threading import Event, Thread

import pytest

from contact_archive import ContactArchive, recover_members


def rows(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def test_backpressure_order_duplicate_flush_and_close(tmp_path):
    path = tmp_path / "test.gz"
    archive = ContactArchive(path, batch_rows=2, pending_batches=1)
    send = archive._send
    entered, resume, finished = Event(), Event(), Event()

    def blocked_send(chunk):
        entered.set()
        assert resume.wait(5)
        send(chunk)

    archive._send = blocked_send
    archive.append(1)
    archive.append(1)
    assert entered.wait(5)
    archive.append(3)

    def add_fourth():
        archive.append(4)
        finished.set()

    producer = Thread(target=add_fourth)
    producer.start()
    assert not finished.wait(0.05)
    resume.set()
    producer.join(5)
    assert finished.is_set()
    archive.flush()
    assert rows(path) == [1, 1, 3, 4]
    archive.append(5)
    archive.close()
    archive.close()
    assert rows(path) == [1, 1, 3, 4, 5]


def test_error_preserves_acknowledged_members(tmp_path):
    path = tmp_path / "test.gz"
    archive = ContactArchive(path, batch_rows=1, pending_batches=1)
    archive.append(1)
    archive.flush()
    archive.append(float("nan"))
    with pytest.raises(OSError):
        archive.append(2)
    with pytest.raises(OSError):
        archive.append(3)
    assert len(archive.rows) <= archive.batch_rows
    with pytest.raises(OSError):
        archive.close()
    assert archive.worker.poll() is not None
    assert rows(path) == [1]


def test_interrupt_recovers_only_complete_members(tmp_path):
    src, dst = tmp_path / "interrupted.gz", tmp_path / "recovered.gz"
    member = gzip.compress(b"1\n")
    src.write_bytes(member * 2 + gzip.compress(b"3\n")[:-3])
    assert recover_members(src, dst) == len(member) * 2
    assert rows(dst) == [1, 1]
    with pytest.raises(FileExistsError):
        recover_members(src, dst)
