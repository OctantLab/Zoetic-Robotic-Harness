"""Bounded CPU RGB video recording; lossless evidence remains separate.

One recorder represents one camera. Video is a constant-frame-rate review
derivative, NOT a replacement for exact RGB/depth arrays or capture timestamps.
FFmpeg is discovered locally; this module never downloads a codec or substitutes
H.264. See media_notes.txt for the clock and evidence contracts.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import time
from typing import Any

import numpy as np


class RecordingError(RuntimeError):
    """Encoding or evidence durability failed; do not report a complete video."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_ffmpeg(explicit: str | Path | None = None) -> str:
    """Resolve a locally installed binary without attempting a download."""
    if explicit is not None:
        candidate = shutil.which(str(explicit)) or str(explicit)
        if not Path(candidate).is_file() or not os.access(candidate, os.X_OK):
            raise RecordingError(f"FFmpeg is not executable: {candidate}")
        return str(Path(candidate).resolve())
    candidate = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if candidate:
        return find_ffmpeg(candidate)
    try:
        import imageio_ffmpeg
        return find_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError, OSError) as exc:
        raise RecordingError("No local FFmpeg; set FFMPEG_BINARY or install a runtime with imageio-ffmpeg") from exc


def codec_capabilities(ffmpeg: str | Path | None = None) -> dict[str, Any]:
    """Return advertised software encoder availability; actual encode may fail."""
    binary = find_ffmpeg(ffmpeg)
    try:
        result = subprocess.run(
            [binary, "-hide_banner", "-encoders"], capture_output=True,
            text=True, timeout=10, check=True,
        )
        version = subprocess.run(
            [binary, "-version"], capture_output=True, text=True,
            timeout=10, check=True,
        ).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError) as exc:
        raise RecordingError(f"Could not inspect FFmpeg: {exc}") from exc
    names = {line.split()[1] for line in result.stdout.splitlines()
             if len(line.split()) >= 2 and line.lstrip().startswith("V")}
    return {"binary": binary, "version": version,
            "hevc": "libx265" in names, "av1": "libaom-av1" in names,
            "software_encoders": sorted(names & {"libx265", "libaom-av1"})}


class VideoRecorder:
    """Stream uint8 RGB frames to HEVC/AV1 and archive exact RGB NPY / lossless depth NPZ.

    The class is synchronous (back-pressure, no unbounded frame queue), intended
    for a recorder worker rather than a real-time motor-control loop. A stalled
    encoder has a bounded write timeout. Call close(), or use a context manager.
    Each call must carry a strictly increasing integer capture timestamp in ns.
    Depth is optional numeric HxW data, never passed to the lossy video encoder.
    """

    def __init__(
        self, output: str | Path, *, codec: str = "hevc", fps: float = 30,
        stream_id: str = "camera", ffmpeg: str | Path | None = None,
        archive_dir: str | Path | None = None, threads: int = 2,
        write_timeout: float = 15, close_timeout: float = 30,
        max_pixels: int = 3840 * 2160, max_frames: int = 108_000,
        max_archive_bytes: int = 8 * 1024**3, crf: int | None = None,
    ) -> None:
        if codec not in {"hevc", "av1"}:
            raise ValueError("codec must be 'hevc' (H.265) or 'av1'; no fallback codec")
        if not math.isfinite(fps) or not 0 < fps <= 240:
            raise ValueError("fps must be finite and in (0, 240]")
        if not 1 <= threads <= 16 or min(max_pixels, max_frames, max_archive_bytes) <= 0:
            raise ValueError("resource limits must be positive; threads must be 1..16")
        if not all(math.isfinite(v) and v > 0 for v in (write_timeout, close_timeout)):
            raise ValueError("timeouts must be finite and positive")
        quality = (26 if codec == "hevc" else 32) if crf is None else crf
        if not isinstance(quality, int) or not 0 <= quality <= (51 if codec == "hevc" else 63):
            raise ValueError("CRF is outside the selected encoder's range")
        self.output = Path(output).absolute()
        suffix = self.output.suffix.lower()
        formats = {".mp4": "mp4", ".mkv": "matroska", ".webm": "webm"}
        if suffix not in formats or (suffix == ".webm" and codec != "av1"):
            raise ValueError("use .mp4 or .mkv; AV1 also supports .webm")
        if not isinstance(stream_id, str) or not 1 <= len(stream_id) <= 200:
            raise ValueError("stream_id must be a nonempty string up to 200 characters")
        self.capabilities = codec_capabilities(ffmpeg)
        if not self.capabilities[codec]:
            raise RecordingError(f"FFmpeg has no software encoder for requested {codec}; no fallback")
        self.codec, self.fps, self.stream_id = codec, float(fps), stream_id
        self.encoder = "libx265" if codec == "hevc" else "libaom-av1"
        self.container, self.threads, self.crf = formats[suffix], threads, quality
        self.write_timeout, self.close_timeout = write_timeout, close_timeout
        self.max_pixels, self.max_frames = max_pixels, max_frames
        self.max_archive_bytes = max_archive_bytes
        self.partial = self.output.with_name(self.output.name + ".partial")
        self.manifest_path = self.output.with_name(self.output.name + ".manifest.json")
        self.index_path = self.output.with_name(self.output.name + ".frames.jsonl")
        self.log_path = self.output.with_name(self.output.name + ".ffmpeg.log")
        self.archive = Path(archive_dir).absolute() if archive_dir else self.output.with_name(self.output.name + ".evidence")
        for path in (self.output, self.partial, self.manifest_path, self.index_path, self.log_path, self.archive):
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite recording: {path}")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.archive.mkdir(parents=True, exist_ok=False)
        self._index = self.index_path.open("x", encoding="utf-8")
        self._log = self.log_path.open("xb")
        self._process: subprocess.Popen | None = None
        self._shape: tuple[int, int, int] | None = None
        self._first_ts: int | None = None
        self._last_ts: int | None = None
        self._count, self._archive_bytes = 0, 0
        self._closed = False
        self._manifest: dict[str, Any] | None = None
        self._write_manifest("recording")

    def _write_manifest(self, status: str, error: str | None = None) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "schema": "b601.camera-video.v1", "status": status,
            "complete": status == "complete", "stream_id": self.stream_id,
            "codec": self.codec, "encoder": self.encoder,
            "ffmpeg_version": self.capabilities["version"],
            "video_path": str(self.output), "frame_index": str(self.index_path),
            "evidence_directory": str(self.archive), "frame_count": self._count,
            "fps": self.fps, "source_shape": list(self._shape) if self._shape else None,
            "video_shape": ([self._shape[0] + self._shape[0] % 2,
                             self._shape[1] + self._shape[1] % 2, 3] if self._shape else None),
            "capture_start_ns": self._first_ts, "capture_end_ns": self._last_ts,
            "timeline": "constant_frame_rate_review; source timestamps in frame_index are authoritative",
            "video_is_lossy_derivative": True, "depth_in_video": False,
            "archive_bytes": self._archive_bytes,
            "resource_limits": {"threads": self.threads, "max_pixels": self.max_pixels,
                                "max_frames": self.max_frames, "max_archive_bytes": self.max_archive_bytes},
        }
        if status != "recording":
            manifest["frame_index_sha256"] = _sha256(self.index_path)
        if status == "complete":
            manifest["video_sha256"] = _sha256(self.output)
        if error:
            manifest["error"] = error[:4096]
        temporary = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.manifest_path)
        self._manifest = manifest
        return manifest

    def _start(self, shape: tuple[int, int, int]) -> None:
        height, width, _ = shape
        command = [self.capabilities["binary"], "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                   "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                   "-framerate", str(self.fps), "-i", "pipe:0", "-an",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", self.encoder,
                   "-threads", str(self.threads), "-pix_fmt", "yuv420p", "-crf", str(self.crf)]
        if self.codec == "hevc":
            command += ["-preset", "ultrafast", "-x265-params",
                        f"pools={self.threads}:frame-threads=1:log-level=error"]
            if self.container == "mp4":
                command += ["-tag:v", "hvc1"]
        else:
            command += ["-cpu-used", "8", "-row-mt", "1", "-lag-in-frames", "0", "-b:v", "0"]
        if self.container == "mp4":
            command += ["-movflags", "+faststart"]
        command += ["-f", self.container, str(self.partial)]
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                         stdout=subprocess.DEVNULL, stderr=self._log, bufsize=0)
        os.set_blocking(self._process.stdin.fileno(), False)

    def _write_pipe(self, rgb: np.ndarray) -> None:
        assert self._process is not None and self._process.stdin is not None
        remaining = memoryview(rgb).cast("B")
        deadline = time.monotonic() + self.write_timeout
        with selectors.DefaultSelector() as poller:
            poller.register(self._process.stdin, selectors.EVENT_WRITE)
            while remaining:
                wait = deadline - time.monotonic()
                if wait <= 0 or not poller.select(wait):
                    raise RecordingError("FFmpeg input write timed out")
                if self._process.poll() is not None:
                    raise RecordingError("FFmpeg exited while receiving RGB")
                try:
                    sent = os.write(self._process.stdin.fileno(), remaining[:65536])
                    remaining = remaining[sent:]
                except BlockingIOError:
                    continue

    def _array_evidence(self, array: np.ndarray, name: str) -> dict[str, Any]:
        path = self.archive / name
        with path.open("xb") as handle:
            if name.endswith('.npz'):
                from depth_codec import encode_depth
                handle.write(encode_depth(array))
            else:
                np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        size = path.stat().st_size
        self._archive_bytes += size
        return {"path": str(path), "sha256": _sha256(path), "bytes": size,
                "dtype": str(array.dtype), "shape": list(array.shape)}

    def add_frame(self, rgb: np.ndarray, timestamp_ns: int, *, frame_id: str | None = None,
                  depth: np.ndarray | None = None, depth_unit: str = "m") -> dict[str, Any]:
        """Durably save original arrays, index the frame, then send RGB to encoder.

        No resizing, normalization, or lossy encoding is applied to evidence.
        A return value means bytes entered the encoder, not that finalization has
        succeeded; only close()['complete'] confirms the video completed.
        """
        if self._closed:
            raise RecordingError("Recorder is closed")
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB must be a uint8 HxWx3 ndarray; float/depth images are rejected")
        if min(rgb.shape[:2]) < 16 or rgb.shape[0] * rgb.shape[1] > self.max_pixels:
            raise ValueError("RGB dimensions must be >=16 and within max_pixels")
        if self._shape is not None and rgb.shape != self._shape:
            raise ValueError("Resolution changed; start a new recording segment")
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, (int, np.integer)) or timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a nonnegative integer")
        timestamp_ns = int(timestamp_ns)
        if self._last_ts is not None and timestamp_ns <= self._last_ts:
            raise ValueError("capture timestamps must be strictly increasing per stream")
        if frame_id is not None and (not isinstance(frame_id, str) or not 1 <= len(frame_id) <= 200):
            raise ValueError("frame_id must be a nonempty string up to 200 characters")
        if depth is not None:
            if not isinstance(depth, np.ndarray) or depth.ndim != 2 or depth.dtype.kind not in "uif":
                raise ValueError("Depth must be a numeric HxW ndarray, never RGB video")
            if min(depth.shape) <= 0 or depth.size > self.max_pixels:
                raise ValueError("Depth dimensions exceed resource limits")
            if depth_unit not in {"m", "mm"}:
                raise ValueError("depth_unit must explicitly be 'm' or 'mm'")
        # NPY headers are small; conservative budget reserve prevents overrun.
        estimate = rgb.nbytes + (0 if depth is None else depth.nbytes) + 8192
        if self._count >= self.max_frames or self._archive_bytes + estimate > self.max_archive_bytes:
            raise RecordingError("Recording resource budget exhausted; close this segment")
        rgb = np.ascontiguousarray(rgb)
        try:
            if self._process is None:
                self._shape = rgb.shape
                self._start(self._shape)
            index = self._count
            entry = {"stream_id": self.stream_id, "frame_id": frame_id or f"frame-{index:08d}",
                     "video_frame_index": index, "video_pts_seconds": index / self.fps,
                     "capture_timestamp_ns": timestamp_ns,
                     "rgb": self._array_evidence(rgb, f"{index:08d}.rgb.npy")}
            if depth is not None:
                entry["depth"] = self._array_evidence(depth, f"{index:08d}.depth.npz")
                entry["depth"]["encoding"] = "lossless_npz_depth_key"
                entry["depth"]["unit"] = depth_unit
                entry["depth"]["invalid_values"] = "preserved without reinterpretation"
            self._index.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
            self._index.flush()
            os.fsync(self._index.fileno())
            self._write_pipe(rgb)
            self._count += 1
            self._first_ts = timestamp_ns if self._first_ts is None else self._first_ts
            self._last_ts = timestamp_ns
            return entry
        except Exception as exc:
            self.abort(str(exc))
            raise RecordingError(f"Video frame failed; evidence retained: {exc}") from exc

    write_frame = add_frame

    def _stop_process(self) -> None:
        if self._process is not None:
            if self._process.stdin is not None and not self._process.stdin.closed:
                self._process.stdin.close()
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=3)

    def abort(self, reason: str = "caller aborted") -> dict[str, Any]:
        """Stop encoding, keep raw evidence and partial output, mark incomplete."""
        if self._closed:
            return self._manifest or {}
        self._stop_process()
        self._index.close()
        self._log.close()
        self._closed = True
        return self._write_manifest("failed", reason)

    def close(self) -> dict[str, Any]:
        if self._closed:
            return self._manifest or {}
        try:
            if self._process is None:
                self._index.close()
                self._log.close()
                self._closed = True
                return self._write_manifest("empty")
            self._process.stdin.close()
            result = self._process.wait(timeout=self.close_timeout)
            self._index.close()
            self._log.close()
            if result != 0 or not self.partial.exists() or self.partial.stat().st_size == 0:
                tail = self.log_path.read_bytes()[-4096:].decode("utf-8", "replace")
                raise RecordingError(f"FFmpeg finalization failed (exit {result}): {tail}")
            os.replace(self.partial, self.output)
            self._closed = True
            return self._write_manifest("complete")
        except Exception as exc:
            self.abort(str(exc))
            raise RecordingError(f"Recording did not complete: {exc}") from exc

    def __enter__(self) -> "VideoRecorder":
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is not None:
            self.abort(f"caller exception: {exc}")
        else:
            self.close()
        return False
