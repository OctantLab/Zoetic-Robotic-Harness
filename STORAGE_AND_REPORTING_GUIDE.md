# Isaac 实验运行、存储与报告说明（给 Codex，2026-11-02）

本说明落实用户 2026-11-02 的存储决定。优先级：用户当次指令 > 项目根 `AGENTS.md` > `work/b601-vision-control/HARNESS_RULES.txt` > 本说明。规则文件、本说明和宿主诊断不得进入受限模型的 run 文件系统或记忆。

## 1. 数据放在哪里

M13 审计与存储从运行环境读取外接盘设置。将 `ZRH_STORAGE_UUID` 设为指定实验盘的文件系统 UUID，将 `ZRH_STORAGE_MOUNT` 设为该盘的绝对挂载路径。请在仓库外设置这些变量，并让仿真子进程继承。未设置 UUID、挂载不符或只读时禁止启动。

`S="$ZRH_STORAGE_MOUNT/Issac Sim Storage"`

| 内容 | 位置 | 文件系统 |
|---|---|---|
| 新实验的全部持久数据 | `S/Test/_linux-data.ext4`，挂载点 `.isaac-test-data/`（`work/isaac_storage.py` 负责挂载与检查） | ext4，块 4 KiB |
| 共享可重建缓存 | `.isaac-test-data/shared-cache/driver-<版本>-<GPU>/` | ext4 |
| 共享机器人资产（只读、哈希固定） | `.isaac-test-data/shared-assets/sha256/<sha>/<文件名>` | ext4 |
| 2026-10-25～10-27 旧实验记录 | `S/Test/legacy-outputs/`（工作区链接 `outputs`） | exFAT，簇 512 KiB |
| 旧交付/场景资产 | `S/Test/legacy-deliverables/`（工作区链接 `deliverables`） | exFAT |
| ORA/RoboDojo 运行环境与资产库、B601 通用资产 | `S/Robotics/ora-runtime/`、`S/Robotics/work/b601-rs-20261022/` | exFAT |
| 存储审计与清单 | `S/Test/_storage-audit/` | exFAT |

- 不要把实验数据直接写到 exFAT：一个 2 KB 的 json 也占 512 KiB。2026-11-02 普查时，exFAT 上 342 GB 的数据实际占了 532 GB。
- 容器文件固定 200 GiB。在容器内删除文件只增加容器内部的空闲空间，不会缩小外层文件。
- 启动前用 `isaac_storage.ensure_storage()` 检查；挂载缺失、只读或空间不足时停止，不回退到系统盘。

## 2. 启动前

1. 每次运行用 `isaac_storage.new_run(project, prefix)` 分配新的 run_id。
2. 走 `work/ora-b601-pickup/bootstrap.py` 的启动器，由 `bind_process_paths()` 调用 `bind_shared_caches()`。它把 run 内的 `cache/ov`、`cache/cuda`、`cache/optix`、`cache/gl`、`cache/curobo`、`cache/xdg/warp`、`kit/cache`、`data/ov/exts` 改为指向共享缓存的符号链接，并写出 `runtime/shared-cache-binding.json`。
   - 这些只是宿主侧可重建的着色器、纹理、CUDA 和 pip 缓存，不含模型记忆或真值，也不挂载给 CLI。
   - 需要私有缓存做对照时，设 `ISAAC_SHARED_CACHE=0`。
   - 如果 run 内已经存在非空的私有缓存目录，会原样保留，不会被替换。
3. 不经过 bootstrap 的旧启动器（例如 `work/b601-vision-control/isaac_adapter.py`，其 `--portable-root` 是 `<output>/kit-runtime`）尚未接入共享缓存。改造时对 `<portable-root>/cache` 调用同样的链接逻辑，不要复制缓存。
4. 2026-11-02 修改了以下共用源码：`isaac_storage.py`、`ora-b601-pickup/bootstrap.py`、三个任务的 `formal_io.py`。旧的源码指纹、资格证明随之失效，正式 CLI 实验前必须按 AGENTS.md 重新做真实工具与隔离预检。

## 3. 运行中的写入规则

| 数据 | 规则 |
|---|---|
| 模型输入 RGB（合同规定的 JPEG75、1280×960、底部 56 px 时间栏） | 按合同原样写入，不重压缩。审计 blob 已按内容寻址，只存一份。 |
| 其他图像证据（采集帧、截图、叠加图） | 写 WebP 无损（`Image.save(..., 'WEBP', lossless=True, method=4, exact=True)`）。旧代码若仍写 PNG，结束后由 finalize-run 转换。 |
| 同一路逐字节相同的帧 | 用 `isaac_storage.FrameDeduper(log).should_write(stream, payload_bytes, index)` 判断：同一 stream 同一内容只写前 10 份，其余只在 log 里记录 index 和 sha256。stream 必须包含 run_id 与相机名，不同 run、不同 seed 不能合并。 |
| 深度、掩码、点云 | 采集时可写 DEFLATE-1 NPZ（`depth` 键）以保证速度，结束后 finalize-run 转为 LZMA NPZ。`np.load(p)['depth']` 的读法不变，float32、NaN/Inf 位模式、形状完全一致。 |
| 机器人厂家网格/URDF | 用 `isaac_storage.link_shared_asset(src, dest)` 硬链接到 run 的 public 目录，禁止 `copyfile`。`geometry-index.json` 中的哈希不变。 |
| Kit 等缓存 | 自动共享（见第 2 节），不要另设 run 私有缓存路径。 |

## 4. 运行结束后（顺序固定）

1. 确认 worker、Kit 和 CLI 进程都已退出。
2. 生成视频和报告。现有渲染脚本读 PNG 帧，所以必须先渲染、后转换。
3. 执行：
   ```bash
   ora-runtime/robodojo-runtime/env/bin/python -B work/storage_maintenance.py finalize-run <run 目录绝对路径>
   ```
   它会依次完成三件事，各自先写清单、核验后才删除：
   - 回收该 run 的可重建缓存；
   - 同一路相同帧只保留前 10 份；
   - PNG 转 WebP 无损，深度转 LZMA NPZ。

   结果写入 `<run>/storage-finalize.json`，详细清单在 `S/Test/_storage-audit/<tag>/`。可先加 `--dry-run` 预演。
4. 若仍有进程引用该 run，工具会拒绝执行，不要强行处理。
5. 在 `COORDINATION.md` 追加占用和释放记录。

## 5. 报告要求

每次运行的报告除实验本身的内容（按 AGENTS.md：观察、判断、不确定性、证据 ID、成功判据等）外，还要包含：

- run_id、数据目录绝对路径、实际挂载与后端文件、`shared-cache-binding.json` 的位置。
- 视频类型：motion_only、墙钟或全帧，以及有损（crf）还是无损。有损视频不能作为像素证据，也不能写成原图已全覆盖。
- `storage-finalize.json` 的摘要：删除的重复帧数和字节数、转换文件数、转换前后大小，以及未转换或保留的原因（`kept_*`）。
- 被删重复帧不是信息损失：清单里记录了同内容的保留文件路径，按 sha256 可以精确还原。报告中引用证据时，要按清单写出实际存在的文件。
- 不能把"文件已转换"或"视频存在"写成"实验成功"或"证据完整"。没有实际核验的事项要明确写"未验证"。

## 6. 什么可以自动做，什么必须等用户指令

可以自动执行（仍须写清单、逐文件核验）：
- 已退出 run 的可重建缓存回收；
- 同一路相同帧超过 10 份的删除；
- PNG 转 WebP 无损、深度转 LZMA NPZ 这类无损重编码；
- exFAT 旧记录的小文件打包；
- 机器人资产改为硬链接。

必须等用户手动下达指令：
- 删除任何唯一的深度、掩码、点云或其他数值证据；
- 把 WebP 或图像序列转成无损 H265，或 H265 crf25（有损，不可逆），以及转换后删除图像；
- 删除原始 RGB（另按 AGENTS.md 第 7 条，要求全覆盖、有映射，并记录不可逆性）；
- 删除任何未完成或仍在使用的运行数据。

用户下令做视频转码时的参考做法：

| 方式 | 编码参数 | 删除原图前的核验 |
|---|---|---|
| 无损 | `libx265 -x265-params lossless=1 -pix_fmt gbrp`（RGB 4:4:4） | 全部帧解码后逐像素相等 |
| crf25 | 项目现用参数 | 写入"有损、不可逆"声明 |

两种方式都必须保存原文件哈希到"视频帧序号"的映射，并核对解码帧数，然后才能删除图像。实测参考：无损 H265 约为 PNG 体积的 31%，逐像素一致；crf25 约为 0.5%，PSNR 37 dB，最大像素误差 206。

## 7. 2026-11-02 维护后的旧数据如何读取

- **重复帧**：`S/Test/_storage-audit/2026-11-02-maintenance/frames/*.jsonl` 中每行是 `path → identical_to`，用后者读取。
- **转换后的文件**：同目录下 `convert/*.jsonl` 列出 `path → new_path`，其中 `.png → .webp`，`.npy → .npz`；`.npz` 原地转为 LZMA，文件名不变。
- **小文件打包**：`legacy-outputs/<实验>/<子目录>/_packed-smallfiles.zip`，旁边的 `_packed-smallfiles.index.json` 记录成员路径、大小和 sha256。用 `zipfile.ZipFile(z).read(member)` 读取。报告、视频、`delivery/` 以及运行根下两层以内的汇总文件没有打包。
- **LFS 缓存**：`S/Robotics/ora-runtime/robodojo-runtime/assets/.asset-lfs-cache` 中与已检出文件逐字节相同的对象已删除。需要时可从资产仓库重新获取。
- 任一旧路径可用 `storage_maintenance.py resolve <旧路径>` 一步查到现位置。
- 未处理并保留原样：26 个 16 位深度 PNG（WebP 无法无损保存）、20 个维护前已截断的深度 `.npy`（读取报 EOFError，已随小文件打包保留）、8 个重编码无收益的 NPZ。
- 普查数据与脚本：`S/Test/_storage-audit/2026-11-02-dedup-survey/`。

## 8. 工具速查

```bash
P=ora-runtime/robodojo-runtime/env/bin/python
$P -B work/storage_maintenance.py finalize-run <run> [--dry-run]   # 每次运行结束后
$P -B work/storage_maintenance.py caches   [--dry-run]              # 全部实验根：回收已退出 run 的缓存
$P -B work/storage_maintenance.py frames   --inventory <inv.tsv>    # 重复帧（需普查清单）
$P -B work/storage_maintenance.py convert  --inventory <inv.tsv>    # WebP / LZMA NPZ
$P -B work/storage_maintenance.py hardlink                          # 容器内相同机器人/场景资产
$P -B work/storage_maintenance.py pack                              # 仅 exFAT legacy-outputs
$P -B work/storage_maintenance.py resolve <旧路径>                   # 查旧路径内容现在在哪（去重→转换→打包）
```

每个阶段都在 `S/Test/_storage-audit/<tag>/<phase>/` 写 `manifest-*.jsonl` 和 `*.summary.json`。
