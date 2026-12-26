# Experiment storage and reporting

M13 Audit and storage · M14 Replay and reporting · Original maintenance procedure dated 2026-11-02

These are host operations. Keep storage instructions, private diagnostics, and project rules outside model workspaces and memory. Follow the run’s evidence contract and current operator instructions.

## Storage layout

Set `ZRH_STORAGE_UUID` to the filesystem UUID of the experiment drive and `ZRH_STORAGE_MOUNT` to its absolute mount point outside the repository. Pass both to simulation subprocesses. The historical directory name is spelled `Issac Sim Storage`.

```bash
S="$ZRH_STORAGE_MOUNT/Issac Sim Storage"
python3 work/isaac_storage.py
```

`isaac_storage.ensure_storage()` checks the UUID, mount, write access, and free capacity. Stop on failure. Never fall back to the system drive.

| Contents | Location |
| --- | --- |
| Persistent experiment data | `$S/Test/_linux-data.ext4` mounted as `.isaac-test-data/` |
| Rebuildable caches | `.isaac-test-data/shared-cache/driver-<version>-<GPU>/` |
| Read-only robot assets | `.isaac-test-data/shared-assets/sha256/<hash>/` |
| October 25–27 outputs and deliveries | `$S/Test/legacy-outputs/` and `$S/Test/legacy-deliverables/` |
| Runtime and B601 assets | `$S/Robotics/ora-runtime/` and `$S/Robotics/work/b601-rs-20261022/` |
| Maintenance records | `$S/Test/_storage-audit/` |

The original 200 GiB image uses 4 KiB ext4 blocks. Reclaiming space inside it leaves its external file size unchanged. Direct writes of small files to the original exFAT drive consumed 512 KiB per cluster. The November 2 survey found 342 GB of data occupying 532 GB.

## Before launch

1. Allocate a fresh ID with `isaac_storage.new_run(project, prefix)`.
2. `ora-b601-pickup/bootstrap.py` calls `bind_shared_caches()` from `bind_process_paths()`. It links `cache/ov`, `cache/cuda`, `cache/optix`, `cache/gl`, `cache/curobo`, `cache/xdg/warp`, `kit/cache`, and `data/ov/exts` to shared storage and records `runtime/shared-cache-binding.json`.
3. Share only rebuildable host caches. Keep them outside the model sandbox. Existing nonempty private directories are preserved. For private-cache comparisons set `ISAAC_SHARED_CACHE=0`.
4. Older launchers that bypass bootstrap need equivalent links under their runtime root. The historical `isaac_adapter.py` used `--portable-root` for `<output>/kit-runtime`.
5. Regenerate native tool and isolation proofs after relevant code changes. The November 2 changes affected `isaac_storage.py`, `bootstrap.py`, and three task-specific `formal_io.py` files.

## During a run

- Keep model input bytes exactly as specified. The early B601 contract used 1280×960 JPEG quality 75 with a 56 px footer. RoboDojo has its own image configuration. Audit blobs use content addressing.
- Save other images with `Image.save(..., "WEBP", lossless=True, method=4, exact=True)`. Legacy PNGs can be converted after rendering.
- Use `FrameDeduper(log).should_write(stream, payload_bytes, index)` with the run ID and camera in the stream key. Keep the first ten byte-identical frames per stream and record subsequent indices and hashes. Never merge across runs or seeds.
- Depth, masks, and point clouds may use DEFLATE-1 NPZ during capture and LZMA NPZ afterward. Preserve shape, dtype, bytes, and NaN/Inf bit patterns. Depth remains accessible as `np.load(path)["depth"]`.
- Use `isaac_storage.link_shared_asset(src, dest)` for immutable manufacturer meshes and URDFs. Preserve `geometry-index.json` hashes.

## Finalization order

1. Wait for worker, Kit, and CLI processes to exit. Never force cleanup of an active run.
2. Generate video and reports before converting frames because older renderers read PNG.
3. Preview the operation with `--dry-run`. For approved runs, execute the command below with `RUN_DIR` set to the absolute run path.

   ```bash
   ora-runtime/robodojo-runtime/env/bin/python -B work/storage_maintenance.py finalize-run "$RUN_DIR"
   ```

4. The tool reclaims private rebuildable caches, deduplicates frames, then converts eligible PNG and depth data. Each stage writes a manifest and verifies files before removal. Inspect `storage-finalize.json` and `$S/Test/_storage-audit/<tag>/`.
5. Record ownership and release of shared work in the project coordination log.

## Evidence and retention

Report the run ID, absolute data directory, mount and backing image, cache binding, evidence IDs, observations, uncertainty, and success criteria. Identify motion-only, wall-clock, or full-frame coverage and specify lossless or lossy encoding. Report duplicate counts and bytes, conversion counts and sizes, and reasons for retained files (`kept_*`). Resolve deleted duplicates through the retained path and SHA-256. Cite files that still exist. Label unverified results explicitly.

Automatic maintenance is limited to verified rebuildable caches of finished runs, same-stream duplicates beyond ten copies, lossless conversions, legacy exFAT packing, and hard-linking matching assets. Keep manifests for all changes.

**Explicit operator authorization is required** for removing unique numerical evidence, encoding image sequences as H.265, deleting original RGB, or handling incomplete runs. Keep live data intact. Before any approved image deletion, verify coverage of all cameras and timestamps, decode the video, check frame counts, map original hashes to frame indices, and preserve exact originals when required. Motion-only video omits waiting periods. Lossy video cannot establish pixel equality.

| Encoding | Verification |
| --- | --- |
| `libx265 -x265-params lossless=1 -pix_fmt gbrp` | Compare every decoded RGB frame pixel by pixel. |
| H.265 CRF 25 | Document irreversible loss and retain the mapping. |

In the historical sample, lossless H.265 occupied about 31% of PNG size. CRF 25 occupied about 0.5% with 37 dB PSNR and a maximum pixel error of 206.

## Reading legacy archives

Under `$S/Test/_storage-audit/2026-11-02-maintenance/`, `frames/*.jsonl` maps `path` to `identical_to` and `convert/*.jsonl` maps `path` to `new_path`. PNG became WebP and NPY became NPZ. Existing NPZ paths stayed unchanged.

Legacy output subdirectories may contain `_packed-smallfiles.zip` and `_packed-smallfiles.index.json` with member names, sizes, and hashes. Read members with `zipfile.ZipFile(z).read(member)`. Reports, video, `delivery/`, and summaries in the first two levels remained unpacked. Identical checked-out copies allowed removal of redundant `.asset-lfs-cache` objects. Fetch missing assets from their source repository.

The maintenance pass retained 26 sixteen-bit depth PNGs, 20 previously truncated NPY files with EOF errors, and eight NPZ files with no compression benefit. The survey is under `$S/Test/_storage-audit/2026-11-02-dedup-survey/`.

## Command reference

The following historical command forms use placeholders. Review scope and approvals before applying changes. Each phase writes `manifest-*.jsonl` and `*.summary.json` under the audit directory.

```text
P=ora-runtime/robodojo-runtime/env/bin/python
$P -B work/storage_maintenance.py finalize-run <run> [--dry-run]
$P -B work/storage_maintenance.py caches [--dry-run]
$P -B work/storage_maintenance.py frames --inventory <inv.tsv>
$P -B work/storage_maintenance.py convert --inventory <inv.tsv>
$P -B work/storage_maintenance.py hardlink
$P -B work/storage_maintenance.py pack
$P -B work/storage_maintenance.py resolve <old-path>
```
