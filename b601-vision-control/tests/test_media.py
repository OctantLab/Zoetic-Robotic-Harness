"""CPU integration tests: real HEVC and AV1 encode/decode, evidence and failure."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from media import RecordingError, VideoRecorder, codec_capabilities, find_ffmpeg
from depth_codec import load_depth


def frame(number: int, height: int = 64, width: int = 96) -> np.ndarray:
    image = np.full((height, width, 3), (32, 64, 96), dtype=np.uint8)
    image[12:44, 8 + number:40 + number] = (190, 160, 90)
    return image


class VideoIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.capabilities = codec_capabilities()
            cls.binary = cls.capabilities["binary"]
        except RecordingError as exc:
            raise unittest.SkipTest(str(exc))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="b601-media-test-")
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def _roundtrip(self, codec):
        if not self.capabilities[codec]:
            self.skipTest(f"local FFmpeg lacks {codec}")
        path = self.root / f"camera-{codec}.mkv"
        depth = np.arange(64 * 96, dtype=np.float32).reshape(64, 96) / 1000
        depth[0, :3] = [np.nan, np.inf, -np.inf]
        timestamps = [1_000_000_000 + i * 50_000_000 + (i % 3) * 10_000 for i in range(10)]
        recorder = VideoRecorder(path, codec=codec, fps=20, ffmpeg=self.binary, stream_id="wrist")
        with recorder:
            for index, timestamp in enumerate(timestamps):
                entry = recorder.add_frame(frame(index), timestamp, frame_id=f"wrist-{index}", depth=depth)
                self.assertEqual(entry["video_frame_index"], index)
        manifest = recorder.close()
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["codec"], codec)
        self.assertEqual(manifest["frame_count"], 10)
        self.assertFalse(manifest["depth_in_video"])
        self.assertFalse(recorder.partial.exists())
        entries = [json.loads(line) for line in recorder.index_path.read_text().splitlines()]
        self.assertEqual([item["capture_timestamp_ns"] for item in entries], timestamps)
        self.assertEqual([item["video_pts_seconds"] for item in entries], [i / 20 for i in range(10)])
        for index, item in enumerate(entries):
            self.assertTrue(np.array_equal(np.load(item["rgb"]["path"]), frame(index)))
            self.assertEqual(load_depth(item["depth"]["path"]).tobytes(), depth.tobytes())
            for key in ("rgb", "depth"):
                self.assertEqual(hashlib.sha256(Path(item[key]["path"]).read_bytes()).hexdigest(), item[key]["sha256"])
        decoded = subprocess.run(
            [self.binary, "-hide_banner", "-i", str(path), "-map", "0:v:0",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, check=True, timeout=20,
        )
        self.assertIn(f"Video: {codec}".encode(), decoded.stderr)
        pixels = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(-1, 64, 96, 3)
        self.assertEqual(len(pixels), 10)
        error = np.abs(pixels.astype(float) - np.stack([frame(i) for i in range(10)]).astype(float)).mean()
        self.assertLess(error, 8)

    def test_hevc_encode_decode_and_exact_depth_evidence(self):
        self._roundtrip("hevc")

    def test_av1_encode_decode_and_exact_depth_evidence(self):
        self._roundtrip("av1")

    def test_odd_size_padding_is_only_in_video(self):
        recorder = VideoRecorder(self.root / "odd.mp4", ffmpeg=self.binary)
        source = frame(0, 65, 97)
        recorder.add_frame(source, 1)
        manifest = recorder.close()
        self.assertEqual(manifest["source_shape"], [65, 97, 3])
        self.assertEqual(manifest["video_shape"], [66, 98, 3])
        self.assertTrue(np.array_equal(np.load(recorder.archive / "00000000.rgb.npy"), source))
        decoded = subprocess.run([self.binary, "-v", "error", "-i", str(recorder.output),
                                  "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                                 capture_output=True, check=True, timeout=20)
        self.assertEqual(len(decoded.stdout), 66 * 98 * 3)

    def test_invalid_inputs_do_not_mutate_recording(self):
        with VideoRecorder(self.root / "validated.mkv", ffmpeg=self.binary) as recorder:
            with self.assertRaises(ValueError):
                recorder.add_frame(np.zeros((64, 96), np.float32), 1)
            with self.assertRaises(ValueError):
                recorder.add_frame(frame(0), True)
            with self.assertRaises(ValueError):
                recorder.add_frame(frame(0), 1, depth=np.zeros((64, 96), dtype=object))
            recorder.add_frame(frame(0), 100)
            with self.assertRaises(ValueError):
                recorder.add_frame(frame(1), 99)
            with self.assertRaises(ValueError):
                recorder.add_frame(frame(1, 64, 98), 101)
        self.assertEqual(recorder.close()["frame_count"], 1)

    def test_budget_rejects_new_frame_but_previous_segment_can_finalize(self):
        recorder = VideoRecorder(self.root / "bounded.mkv", ffmpeg=self.binary, max_frames=1)
        recorder.add_frame(frame(0), 1)
        with self.assertRaisesRegex(RecordingError, "budget"):
            recorder.add_frame(frame(1), 2)
        self.assertTrue(recorder.close()["complete"])
        self.assertEqual(len(list(recorder.archive.glob("*.npy"))), 1)

    def test_raw_byte_budget_applies_before_evidence_write(self):
        recorder = VideoRecorder(self.root / "small.mkv", ffmpeg=self.binary, max_archive_bytes=1000)
        with self.assertRaisesRegex(RecordingError, "budget"):
            recorder.add_frame(frame(0), 1)
        self.assertEqual(recorder.close()["status"], "empty")
        self.assertEqual(list(recorder.archive.iterdir()), [])

    def test_caller_failure_aborts_and_preserves_evidence(self):
        recorder = VideoRecorder(self.root / "aborted.mkv", ffmpeg=self.binary)
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            with recorder:
                recorder.add_frame(frame(0), 1)
                raise RuntimeError("cancelled")
        manifest = recorder.close()
        self.assertEqual(manifest["status"], "failed")
        self.assertFalse(manifest["complete"])
        self.assertFalse(recorder.output.exists())
        self.assertTrue((recorder.archive / "00000000.rgb.npy").exists())
        self.assertIsNotNone(recorder._process.poll())

    def test_no_overwrite_of_completed_recording(self):
        output = self.root / "existing.mkv"
        output.write_bytes(b"preserve me")
        with self.assertRaises(FileExistsError):
            VideoRecorder(output, ffmpeg=self.binary)
        self.assertEqual(output.read_bytes(), b"preserve me")


class CapabilityAndFailureTests(unittest.TestCase):
    def test_codec_unavailable_does_not_fallback(self):
        capabilities = {"binary": "/unused", "version": "test", "hevc": False, "av1": True}
        with mock.patch("media.codec_capabilities", return_value=capabilities):
            with self.assertRaisesRegex(RecordingError, "no fallback"):
                VideoRecorder("/tmp/should-not-be-created.mkv", codec="hevc")

    def test_h264_and_depth_video_are_not_accepted(self):
        with self.assertRaisesRegex(ValueError, "no fallback"):
            VideoRecorder("/tmp/unused.mp4", codec="h264")
        with self.assertRaises(ValueError):
            VideoRecorder("/tmp/unused.webm", codec="hevc")

    def test_missing_explicit_binary_is_actionable(self):
        with self.assertRaisesRegex(RecordingError, "executable"):
            find_ffmpeg("/definitely-not-an-ffmpeg-binary")

    def test_stalled_encoder_times_out_and_leaves_failed_manifest(self):
        with tempfile.TemporaryDirectory(prefix="b601-media-stall-") as temporary:
            root = Path(temporary)
            binary = root / "fake_ffmpeg"
            binary.write_text("#!/usr/bin/python3\nimport sys,time\n"
                              "if '-encoders' in sys.argv: print(' V....D libx265 test')\n"
                              "elif '-version' in sys.argv: print('ffmpeg fake-stall-test')\n"
                              "else: time.sleep(20)\n")
            binary.chmod(0o700)
            recorder = VideoRecorder(root / "stall.mkv", ffmpeg=binary, write_timeout=0.1)
            start = time.monotonic()
            with self.assertRaisesRegex(RecordingError, "timed out"):
                recorder.add_frame(frame(0, 256, 256), 1)
            self.assertLess(time.monotonic() - start, 4)
            self.assertEqual(recorder.close()["status"], "failed")
            self.assertIsNotNone(recorder._process.poll())
            self.assertTrue((recorder.archive / "00000000.rgb.npy").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
