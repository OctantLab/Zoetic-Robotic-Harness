"""M11 ordered JSONL/gzip batches. Worker input is a private, inherited pipe."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import pickle
import subprocess
import zlib
import sys


def write_members(path, input_stream, reply):
    with open(path, "ab") as archive:
        while True:
            try:
                rows = pickle.load(input_stream)
            except EOFError:
                return
            try:
                payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
                member = gzip.compress(payload.encode(), compresslevel=1, mtime=0)
                # Each acknowledgement covers a complete, independently readable member.
                archive.write(member)
                archive.flush()
            except Exception as error:
                reply.write((json.dumps({"error": repr(error)}) + "\n").encode())
                reply.flush()
                return
            reply.write(b"{}\n")
            reply.flush()


class ContactArchive:
    def __init__(self, path, *, exclusive=False, batch_rows=64, pending_batches=4):
        if min(batch_rows, pending_batches) < 1:
            raise ValueError("positive archive bounds required")
        with open(path, "xb" if exclusive else "wb") as stream:
            stream.write(gzip.compress(b"", mtime=0))
        self.worker = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).resolve()), str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        self.sender = ThreadPoolExecutor(max_workers=1)
        self.rows = []
        self.pending = deque()
        self.batch_rows = batch_rows
        self.pending_batches = pending_batches
        self.closed = False

    def _send(self, rows):
        pickle.dump(rows, self.worker.stdin, protocol=4)
        self.worker.stdin.flush()
        response = self.worker.stdout.readline()
        if not response:
            raise OSError("contact archive worker stopped before acknowledging the batch")
        error = json.loads(response).get("error")
        if error:
            raise OSError(error)

    def _submit(self):
        if len(self.pending) >= self.pending_batches:
            self.pending[0].result()
            self.pending.popleft()
        self.pending.append(self.sender.submit(self._send, self.rows))
        self.rows = []

    def append(self, row):
        if self.closed:
            raise ValueError("closed contact archive")
        if len(self.rows) >= self.batch_rows:
            self._submit()  # A prior failure must surface before another row is accepted.
        self.rows.append(row)
        if len(self.rows) >= self.batch_rows:
            self._submit()

    def flush(self):
        if self.rows:
            self._submit()
        while self.pending:
            self.pending[0].result()
            self.pending.popleft()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.flush()
        finally:
            self.sender.shutdown()
            try:
                self.worker.stdin.close()
            finally:
                self.worker.stdout.close()
                self.worker.wait()


def recover_members(path, destination):
    """Copy only complete CRC-verified gzip members into a new archive."""
    boundary = 0
    member = zlib.decompressobj(16 + zlib.MAX_WBITS)
    with open(path, "rb") as source, open(destination, "xb") as recovered:
        while chunk := source.read(65536):
            recovered.write(chunk)
            try:
                while chunk:
                    member.decompress(chunk)
                    if not member.eof:
                        break
                    chunk = member.unused_data
                    boundary = source.tell() - len(chunk)
                    member = zlib.decompressobj(16 + zlib.MAX_WBITS)
            except zlib.error:
                break
        recovered.truncate(boundary)
    return boundary


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "recover":
        print(recover_members(sys.argv[2], sys.argv[3]))
    else:
        write_members(sys.argv[1], sys.stdin.buffer, sys.stdout.buffer)
