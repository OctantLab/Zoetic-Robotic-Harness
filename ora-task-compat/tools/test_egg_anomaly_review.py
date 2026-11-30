import pytest

import egg_anomaly_review as review


def publish(audit, rows):
    review.write_json_atomic(audit, {"findings": rows, "scores": [99]})


def test_empty_incremental_batch_replay_and_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "IPC_ROOT", tmp_path / "ipc")
    monkeypatch.setattr(review, "MAX_BATCH", 1)
    root, audit = tmp_path / "review", tmp_path / "audit.json"
    calls = []

    def reviewer(run, directory, packet):
        calls.append(packet)
        review.write_json_atomic(directory / "review.json", {"reviews": [
            {"id": row["id"], "opinion": "证据不足。"} for row in packet]})

    publish(audit, [])
    assert review.consume(tmp_path, root, audit, reviewer) == 0
    assert not root.exists()
    a = {"id": "a", "kind": "collision", "source_step": 3, "password": "hidden", "score": 99,
         "geometry": {"separation_m": -0.001, "private_path": "/sensitive"}}
    b = {"id": "b", "kind": "stability"}
    publish(audit, [a, b, a])
    assert review.consume(tmp_path, root, audit, reviewer) == 2
    assert calls == [[{"id": "a", "kind": "collision", "source_step": 3, "geometry": {"separation_m": -0.001}}],
                     [b]]
    assert review.consume(tmp_path, root, audit, reviewer) == 0
    publish(audit, [{**a, "source_step": 9}])
    with pytest.raises(ValueError, match="changed payload"):
        review.consume(tmp_path, root, audit, reviewer)


def test_claim_crash_never_consumes_again(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "IPC_ROOT", tmp_path / "ipc")
    audit, root = tmp_path / "audit.json", tmp_path / "reviews"
    publish(audit, [{"id": "a", "kind": "missing"}])
    def fail(*args):
        raise OSError("interrupted")
    with pytest.raises(OSError):
        review.consume(tmp_path, root, audit, fail)
    with pytest.raises(RuntimeError, match="unresolved prior"):
        review.consume(tmp_path, root, audit, fail)


def test_only_references_present_in_packet():
    for ids in (["A", "foreign"], ["A", "A"]):
        with pytest.raises(ValueError):
            review.validate({"reviews": [{"id": i, "opinion": "复核意见"} for i in ids]}, ["A", "B"])


def test_trace_and_verified_chunk_thumbnail(tmp_path):
    import hashlib
    import io
    from zipfile import ZipFile
    from PIL import Image
    row = {"id":"x", "kind":"contact", "source_step":11, "actor":"robot0.gripper_left",
           "trace":[{"source_step":11,"impulse_Ns":.4,"separation_m":None}]}
    packet = [review.minimal(row)]
    assert packet[0]["trace"] == row["trace"]
    with pytest.raises(ValueError):
        review.minimal({**row, "trace":[{"source_step":99}]})
    frames, dest = tmp_path / "motion-frames", tmp_path / "review"
    frames.mkdir()
    dest.mkdir()
    rgb = Image.new("RGB", (100, 80), (12, 123, 200))
    encoded = io.BytesIO()
    rgb.save(encoded, "WEBP", lossless=True)
    payload = encoded.getvalue()
    with ZipFile(frames / "chunk.zip", "w") as out:
        out.writestr("head.webp", payload)
    motion = {"simulation_seconds": .04, "paths":{"head":"motion-frames/chunk.zip/head.webp"},
              "frame_hashes":{"head":hashlib.sha256(payload).hexdigest()},
              "rgb_sha256":{"head":hashlib.sha256(rgb.tobytes()).hexdigest()}}
    review.write_json_atomic(tmp_path / "temp.json", motion)
    from isaac_storage import atomic_write_bytes as write_atomic
    write_atomic(tmp_path / "motion-timeline.jsonl", review.encoded(motion) + b"\n")
    attachments = review.attach_references(tmp_path, dest, packet)
    assert attachments[0].is_file() and packet[0]["visual_reference"][0]["delta_simulation_seconds"] == -.004
    assert "missing_reason" in packet[0]["visual_reference"][1]
    motion["frame_hashes"]["head"] = "0" * 64
    write_atomic(tmp_path / "motion-timeline.jsonl", review.encoded(motion) + b"\n")
    assert not review.attach_references(tmp_path, dest, packet)
    sparse = frames / "oversized.jpg"
    with sparse.open("wb") as f:
        f.truncate(5 * 1024 * 1024)
    motion["paths"]["head"] = "motion-frames/oversized.jpg"
    write_atomic(tmp_path / "motion-timeline.jsonl", review.encoded(motion) + b"\n")
    assert not review.attach_references(tmp_path, dest, packet)
