# Infrastructure inventory for the main grid

2026-12-16, markov-2. Gathered for planning only: no code, config or data was changed, nothing was committed or pushed, no GPU job was started, and nothing was downloaded beyond HF/PhysioNet/UCI metadata.

**Protocol reference.** No "protocol-v6" file exists on markov-2, the NAS paths searched or in the repo. The §-numbers below refer to `docs/PROTOCOL_V5.md`. If v6 renumbered or changed §2.4, §3.4, §4.2, §4.3 or §5.5, re-read §7 against it.

**Headlines**
- **/srv/disk00/ctadler holds about 1.6 TB, not < 128 GB.** 1.2 TB of it is `uni2ts/datasets/giftevalpretrain`, and 171 GB is `tsfm-uc`. tsfm-adapt itself needs only about 10 GB of it: the repo, giftevaltest, a few pretraining folders and `uni2ts/src`. /scratch/ctadler holds about 45 GB, which is fine.
- **The NAS is NFSv3.** Direct I/O runs at 178 MB/s write and 273 MB/s read, about 16–18× slower than /srv/disk00. Small-file operations cost 1–3 ms each, 40–100× slower. Copying the venv takes about 4 min, and `import torch` from a NAS copy takes 2.5–10 s against 1.5 s locally. O_EXCL create and rename-over were both atomic in the single-host test. For Denali, ship the venv as a tarball or an apptainer image rather than running it from an unpacked NAS directory (§2).
- **11 of the 31 named real datasets are missing locally and 2 are only partial.** All of them can be fetched without an account; 9 are in the 0.22 GB `Real-TSF/TIME` benchmark. **Leakage:** two hold-out datasets (Wind Farms, Azure VM 2019) and one dev dataset (MetroPT-3) are inside the local pretraining corpus (§3).
- **Every roster model is cached** (about 7.3 GB, plus chronos2-synth at 0.45 GB). Only FlowState pins a revision. chronos2-synth has **no adapter and has passed no gate** (§4).
- **torch 2.15.0+cu132 includes sm_120 (Blackwell).** Apptainer 1.4.5 is installed. There is no lockfile. huggingface.co, physionet.org, archive.ics.uci.edu and github.com are all reachable (§5).
- **The full grid needs about 2,250 A5000 GPU-h** (33 datasets, accepted rules, context mix 512/2048), or about 2,410 GPU-h after correcting Chronos-3 for its SDPA-math training kernel. FlowState alone is 26–28%. The top 5 models (FlowState, TiRex-2, Kairos, TimesFM-3, and Moirai-2, or Chronos-3-156M after the correction) are about two-thirds (§6).
- **The code does not yet meet several protocol items:**
  - the loss-scale floor uses each window's own target mean, not a pool mean;
  - budget draws are the same for every seed (data_seed fixed at 0);
  - there is no 1.5×-val divergence rule and no fp32 fallback;
  - no forecasts, checkpoints or ΔW are written;
  - a test-window cap of 1000 is in place (§7).
- **Git:** 16 commits are unpushed. SSH auth works, and a `--dry-run` push fast-forwards cleanly (§8).

---

## 1. Disk footprint on markov-2

### df -h
| Mount | Size | Used | Avail | Use% | FS |
|---|---|---|---|---|---|
| /srv/disk00 (`vg_01-lv_disk00`) | 5.8T | 5.2T | 353G | 94% | ext4 |
| /scratch (`vg_01-lv_scratch`) | 1008G | 658G | 299G | 69% | ext4 |
| /extra/datalab_scratch0 (`datalab-storage1.ics.uci.edu:/scratch_storage/extra/datalab_scratch0`) | 7.0T | 4.8T | 1.9T | 73% | nfs (v3) |

/srv/disk00 is shared and 94% full: 353 GB is left for everyone.

### du -sh, /srv/disk00/ctadler (total ≈ 1.6 TB)
| Item | Size | Notes |
|---|---|---|
| **uni2ts** | **1.3T** | see breakdown |
| ├ uni2ts/datasets/giftevalpretrain | **1.2T** | the full GiftEvalPretrain (151 folders, ~975 GB on HF) plus 106 locally built `rmisc_*` folders, tsmixup 41 GB, kernel-synth 3.9 GB, synth_* |
| ├ uni2ts/datasets/c2repro | 19G | c2-repro project data (chronos/fev parquet, leakage index) |
| ├ uni2ts/datasets/training_corpus_kernel_synth_1m | 7.8G | |
| ├ uni2ts/datasets/giftevaltest | 1.5G | **needed by tsfm-adapt** |
| ├ uni2ts/outputs | 43G | pretraining outputs. The MoiraiX checkpoint `outputs/pretrain/moiraix/.../moiraix_dec_cpm_0` is 485 MB, of which `HF_checkpoints/last` is 133 MB |
| ├ uni2ts/experiments | 16G | |
| ├ uni2ts/venv | 6.9G | |
| ├ uni2ts/slurm | 2.7G | |
| ├ uni2ts/src | 2.8M | **needed by tsfm-adapt** (Moirai-2 is imported through a `.pth`) |
| └ uni2ts/.git and the rest | ~0.2G | |
| tsfm-uc | 171G | other project |
| c2-repro | 39G | other project |
| tsfm-probabilistic-distillation | 22G | other project |
| distill_cache | 14G | |
| gemmaembedding-finetune | 13G | |
| moiraix | 12G | `outputs` 4.4G, `venv` 6.9G |
| timesfm | 9.0G | |
| ordinal-judge-public | 6.6G | |
| tsfm-icl-iwl | 5.5G | |
| timesfm_forecasting_examples | 2.2G | |
| oura_health_analysis | 1.5G | |
| tsfm-mi-experiments | 789M | |
| gift-eval | 515M | **`gift-eval/notebooks/dataset_properties.json` is read by tsfm-adapt** (§7) |
| ordinal-judge-calibration | 379M | |
| **tsfm-adapt (repo)** | **214M** | results 205M (diag4096 91M, timing 47M, pilot 43M, r3 26M, gates 136K), .git 4.9M, src 0.7M, docs 1.0M, logs 1.7M |
| granite-tsfm | 146M | |
| toto | 79M | |
| tmp, overleaf, scripts | < 1M | |

### du -sh, /scratch/ctadler (total ≈ 45 GB)
| Item | Size | Notes |
|---|---|---|
| .cache (HF_HOME) | 28G | |
| ├ .cache/uv | 15G | uv package cache; can be pruned (`uv cache prune`) |
| ├ .cache/blobs | 9.2G | shared HF/xet blob store |
| ├ .cache/datasets | 4.6G | HF `datasets` arrow builds (123 anonymous parquet builds plus 2 named ones) |
| ├ .cache/models--* | ~13 GB apparent (`du -L` over the snapshots) | roster models ≈ 7.3 GB, chronos2-synth 0.45 GB, non-project models (Qwen, embeddinggemma, patchtst-fm, chronos-bolt/t5) ≈ 5 GB. `du` without `-L` shows these folders as tens of KB, because their blobs are counted under `.cache/blobs` |
| ├ .cache/torchinductor, triton | 0.96G, 0.64G | compile caches |
| ├ .cache/chronos | 456M | |
| └ .cache/uv-python | 104M | `cpython-3.12.13` (used only for `Python.h`; the venv's interpreter is `/usr/bin/python3.12`) |
| venvs/tsfm-adapt | 6.3G | main venv (51,160 files) |
| venvs/kairos-ref | 6.5G | reference venv for Kairos parity (A1) |
| tmp | 1.7G | 233 `pymp-*` dirs left by multiprocessing; can be deleted |
| testfile | 1.1G | a 1 GiB file from April; can be deleted |
| tsfm-adapt-data | 110M | raw/mitdb 90M, pilot 20M |
| src_ext | 90M | granite-tsfm 65M, kairos 25M (imported through `.pth`) |

Outside both caps, `$HOME` (`/home/ctadler/.cache`) holds pip 48 GB, wandb 45 GB, uv 22 GB and torch 219 MB. These are not on /srv/disk00 or /scratch, but they may matter for home quota.

### What has to move to stay well under 128 GB
- **/scratch/ctadler (45 GB): already under the cap.** For headroom:
  - delete `testfile` (1.1 GB) and `tmp/pymp-*` (1.7 GB);
  - run `uv cache prune` (15 GB uv cache);
  - drop `venvs/kairos-ref` (6.5 GB) once Kairos parity no longer needs re-checking.

  That gives about 20 GB. For Denali, the venv, HF cache (models only, about 8 GB) and pilot data have to live on the NAS anyway.
- **/srv/disk00/ctadler (≈ 1.6 TB): about 1.5 TB over.** Even moving everything tsfm-adapt needs leaves over 1.4 TB from other projects. Options, from largest effect down:
  1. **`uni2ts/datasets/giftevalpretrain`, 1.2 TB.** It does not fit on the NAS either (2 TB free in total, and the main grid will need hundreds of GB for forecasts and ΔW, §7). tsfm-adapt needs only the dev/hold-out folders listed in §3 (London Smart Meters 635 MB, Wind Farms 657 MB, M5 224 MB, Wiki 157 MB, Pedestrian 12 MB, ILINet 1.3 MB, MetroPT-3/Azure only as leakage references), plus a reference-corpus sample for the C7 generic control. Copy those (about 2 GB) to the NAS. Whether the rest is kept, archived or deleted is your decision; it is uni2ts/MoiraiX pretraining data, and all 151 HF folders can be re-fetched individually.
  2. **tsfm-uc 171 GB, c2-repro 39 GB, uni2ts/outputs 43 GB, experiments 16 GB, distillation projects 36 GB, and the other venvs:** not tsfm-adapt. They are listed for your decision.
  3. **For tsfm-adapt itself, move to the NAS:** the repo (214 MB; results grow with the grid), `giftevaltest` (1.5 GB), `uni2ts/src` (2.8 MB), `gift-eval/notebooks/dataset_properties.json`, and the MoiraiX checkpoint (133 MB) if MoiraiX stays in scope (v5 §12.10 drops it).

---

## 2. NAS characteristics

Test directories: `/extra/datalab_scratch0/ctadler/_iotest` and `/srv/disk00/ctadler/_iotest`. The same script (`iotest.sh`) ran on each, one after the other, and both directories were removed at the end. The venv copied in both tests is `/scratch/ctadler/venvs/tsfm-adapt` (6.3 GB, 51,160 files). Page caches could not be dropped without root, so the reads and imports after a copy are "warm-ish" on both filesystems.

The first `import torch` test used `source <copy>/bin/activate`. uv's activate script hard-codes the original venv path, so that test silently ran the local venv. It was redone (`importtest.sh`) by calling the copy's own `bin/python` and asserting `sys.prefix`. Only the redone numbers are reported.

**Mount** (`findmnt -T` / `mount`):
```
/extra/datalab_scratch0  datalab-storage1.ics.uci.edu:/scratch_storage/extra/datalab_scratch0  nfs
rw,relatime,vers=3,rsize=32768,wsize=32768,namlen=255,hard,noacl,proto=tcp,timeo=600,retrans=2,sec=sys,
mountaddr=128.195.10.227,mountvers=3,mountport=892,mountproto=tcp,local_lock=none,addr=128.195.10.227
```
- NFSv3, `hard` mount, 32 KB rsize/wsize (small for NFS; it limits throughput per stream), `local_lock=none` (locks go to the server's NLM).
- /srv/disk00 and /scratch are local ext4 (`rw,relatime`) on LVM.

| Test | NAS (`/extra/datalab_scratch0`) | Local `/srv/disk00` (ext4) | NAS / local |
|---|---|---|---|
| `dd` write 4 GiB, bs 16M, `oflag=direct` | 24.1 s, **178 MB/s** | 1.5 s, 2.9 GB/s | 16× slower |
| `dd` read 4 GiB, `iflag=direct` | 15.7 s, **273 MB/s** | 0.88 s, 4.9 GB/s | 18× slower |
| 5,000 × 4 KB files, Python `open/write` | 14.6 s (2.9 ms/file) | 0.21 s | 70× |
| … `os.stat` | 1.98 s (0.4 ms/file) | 0.02 s | ~100× |
| … read | 4.4 s (0.9 ms/file) | 0.08 s | 55× |
| … `unlink` | 4.6 s (0.9 ms/file) | 0.11 s | 42× |
| 5,000 × 4 KB, shell loop (`cp` / `stat` per file; fork-bound) | create 40.3 s, stat 14.9 s, `cat *` 4.2 s, `rm -r` 5.0 s | create 7.1 s, stat 6.8 s, cat 0.09 s, rm 0.13 s | — |
| `cp -r` venv (6.3 GB, 51,160 files) | **242 s** | 13.2 s | 18× |
| `tar cf` of the local venv, written to the test dir (6.2 GB) | **44 s** | 10.7 s | 4× |
| `tar xf` of that tarball into the test dir | **265 s** | 11.9 s | 22× |
| `tar c \| tar x` pipe copy (second run) | 293 s | 11.2 s | 26× |
| `python -c "import torch"`, interpreter of the venv **copy** (5 runs) | **9.5, 2.7, 10.3, 2.5, 4.4 s** (median 4.4) | 1.50, 1.44, 1.44, 1.49, 1.43 s | 3× median, up to 7× |
| same, original venv on /scratch (local reference) | 1.66–1.68 s | 1.46–2.01 s | — |
| `rm -rf` of the test dir (venv + tar + untar ≈ 19 GB, ~100k files) | 172 s (venv-only copy: 77 s) | 7.4 s (2.5 s) | 23–30× |
| O_EXCL race: 8 processes × 300 rounds create the same file | **exactly 1 winner in 300/300** | 300/300 | same |
| rename-over-existing race: 4 writers × 2,000 `rename(tmp, target)`, 4 readers for 20 s | 22,775 reads: **0 ENOENT, 0 torn/partial** | 1,009,552 reads: 0 / 0 | same |

How to read this:
- **Bulk I/O is fine for checkpoints and forecasts.** At ~180 MB/s write, a 1.2 GB fp32 ΔW takes about 7 s. A6 measured a 662 MB bf16 delta at 2.7 s (buffered).
- **Metadata-heavy work is slow.** Each create, read or delete costs about 1–3 ms. A grid that writes about 5 small files per run × 30k runs costs only minutes in total. Directory scans over large `rows/` or `claims/` folders get slower as the folders grow, and many workers stat-polling the same directories add server load.
- **Run the venv from a tarball or an image, not from an unpacked NAS copy.**
  - Unpacking or copying it onto the NAS takes 4–5 min.
  - Importing torch from the NAS copy takes 2.5–10 s, against 1.5 s locally, and the time is erratic. Every run pays that, and so does every DataLoader worker if `spawn` is used.
  - Options: (a) keep `venv.tar` on the NAS (44 s to write) and `tar xf` it to node-local disk at job start (about 12 s on local ext4); (b) an apptainer SIF on the NAS, which is a single file read sequentially.
- **Atomicity.** NFSv3 `O_CREAT|O_EXCL` is performed atomically by the server, and `rename()` within one directory is atomic. Both behaved correctly here, but only from **one client host**. Across hosts, NFS attribute and lookup caching (the default `actimeo`, up to 60 s for directories) can delay when a second host sees another host's new file. A "skip if DONE exists" check from Denali can therefore miss a DONE that was just written on markov-2. With fixed per-array-task run lists (no shared claiming), that only causes an occasional duplicate run, never a lost one.

---

## 3. Dataset inventory

Gathered 2026-12-16. Read-only: no existing files were touched and no dataset files were downloaded. I only made HF API tree/info calls and fetched README/dataset_info.json files and PhysioNet/UCI/Dataverse/figshare metadata.

Roots used below:
- `GT` = `/srv/disk00/ctadler/uni2ts/datasets/giftevaltest`
- `GP` = `/srv/disk00/ctadler/uni2ts/datasets/giftevalpretrain`
- `C2` = `/srv/disk00/ctadler/uni2ts/datasets/c2repro`
- `PI` = `/scratch/ctadler/tsfm-adapt-data`

Formats:
- GT and GP folders are HF `datasets.save_to_disk` arrow (`data-*.arrow`, `dataset_info.json`, `state.json`) in uni2ts/GIFT schema: `item_id, start, freq, target[, past_feat_dynamic_real]`.
- C2/eval holds chronos/fev parquet (`id, timestamp, target...`). C2/real holds arrow.
- `PI/pilot` holds `.npz` plus `.json` meta.

Series counts (n) and date ranges come from `datasets.load_from_disk`. Ranges are computed from the first series, so they cover the full span only when series are aligned.

Key finding: **9 of the user's 31 non-synthetic datasets are in the TIME benchmark** (`Real-TSF/TIME`, GIFT-format arrow, 0.22 GB total, ungated), and none of the TIME copies is stored locally. The 9 are SG Carpark, IMOS Coastal T-S, IMOS Current Velocity, Oil prices, MetroPT-3, Smart Manufacturing, EWELD, Azure VM 2019 and, probably, US Treasury. THULab mirrors each of them in TsFile format. (TIME also has Global_Influenza, which is not ILINet.)

### 3.1 Development datasets (25)

| # | Dataset | Found locally? | Local path(s) and size | Format | n series | Freq | Date range | Source category | Upstream / if missing |
|---|---|---|---|---|---|---|---|---|---|
| 1 | London Smart Meters | yes | `GP/london_smart_meters_with_missing` 635 MB. Related: `GP/lcl` 37 MB (713 series, H, 2012-10-08 to 2013-12-31, Low Carbon London). | arrow | 5,520 | 30T | 2012-10-13 to 2014-02-22 (series 0; lengths vary) | GIFT-Eval-Pretrain | Also `autogluon/chronos_datasets` config `monash_london_smart_meters` (0.60 GB, not local) and THULab/london_smart_meters (610 MB TsFile). |
| 2 | Electricity | yes | `GT/electricity/{15T,H,D,W}`, 646 MB total. Also `C2/real/electricity_15min` 160 MB (chronos copy). | arrow | 370 per config | 15T / H / D / W-FRI | 2011-01-01 to 2014-12-31 | GIFT-Eval test | Original is UCI ElectricityLoadDiagrams. |
| 3 | Solar | yes | `GT/solar/{10T,H,D,W}` 33 MB | arrow | 137 per config | 10T / H / D / W-FRI | 2006-01-01 to 2006-12-31 | GIFT-Eval test | Similar but different: `C2/real/solar` 2.1 GB (chronos `solar`, the larger NREL set); `C2/eval/fev_datasets/solar` (1D/1W) and `solar_with_weather`; `GP/solar_power` (one 4-second series, 2019-08 to 2020-07). |
| 4 | Pedestrian | yes | `GP/pedestrian_counts` 12 MB | arrow | 66 | H | 2009-05-01 to 2018-12-12 (series 0; ragged) | GIFT-Eval-Pretrain | Also chronos `monash_pedestrian_counts` (12 MB, not local). |
| 5 | LOOP Seattle | yes | `GT/LOOP_SEATTLE/{5T,H,D}` 141 MB. Also `C2/eval/fev_datasets/LOOP_SEATTLE` 216 MB parquet. | arrow | 323 per config | 5T / H / D | 2015-01-01 to 2015-12-31 | GIFT-Eval test | — |
| 6 | SG Carpark | **no** | — | — | 354 (TIME) | 15T | unknown | not found | `Real-TSF/TIME` `SG_Carpark/15T` (arrow, 21 MB). CSV version: `Real-TSF/TIME-ProcessedCSV/SG_Carpark` (30 MB). TsFile mirror: THULab/sg_carpark (6.2 MB). All ungated. TIME licence is CC BY-NC 4.0; the ProcessedCSV repo tag says apache-2.0. The original data is from data.gov.sg (not verified). |
| 7 | Wiki | yes (probably this one) | `GP/wiki-rolling_nips` 157 MB | arrow | 47,675 | D | 2012-01-01 to 2014-03 (series 0) | GIFT-Eval-Pretrain | Which "Wiki" is meant is ambiguous. Alternatives: chronos `wiki_daily_100k` (0.59 GB, not local); `GP/extended_web_traffic_with_missing` (1.5 GB); `GP/kaggle_web_traffic_weekly`. |
| 8 | BOOM | **partial** | Only the 15 BOOMLET sub-datasets in `C2/eval/fev_datasets/boomlet/<id>/` (41 MB parquet, multivariate). | parquet | 15 datasets | mixed | — | other (fev) | Full set: **`Datadog/BOOM`**, 2,807 per-dataset folders `ds-<id>-<freq>/` (arrow save_to_disk), 2.81 GB total, apache-2.0, ungated. Single datasets can be fetched with `allow_patterns`. |
| 9 | M5 | yes | `GP/m5` 224 MB. Also `C2/eval/chronos_datasets/m5` 75 MB and `C2/eval/fev_datasets/m5/{1D,1W,1M}` 93 MB (with covariates). | arrow / parquet | 30,490 | D | 2011-01-29 to 2016-04-24 | GIFT-Eval-Pretrain (+ chronos/fev) | — |
| 10 | Hierarchical Sales | yes | `GT/hierarchical_sales/{D,W}` 1.0 MB. Also `C2/eval/fev_datasets/hierarchical_sales`. | arrow | 118 | D / W-WED | 2014-01-02 to 2018-12-31 | GIFT-Eval test | — |
| 11 | FreshRetailNet-50K | **no** | — | — | 50K series (per its name) | H (per the paper; not verified) | unknown | not found | **`Dingdong-Inc/FreshRetailNet-50K`** exists: `data/train.parquet` 106 MB plus `data/eval.parquet` 8.4 MB (115 MB total), CC BY 4.0, ungated. Mirror: THULab/freshretailnet_50k (1.0 GB TsFile). |
| 12 | MIT-BIH | yes (raw + pilot) | Raw WFDB: `PI/raw/mitdb` 90 MB (48 records × .dat/.hea/.atr; download log `PI/raw/mitdb_dl.log`). Pilot: `PI/pilot/ecg.npz` 18 MB plus `ecg.json`. | WFDB / npz | 48 records; pilot has 288 series × 18,000 | 360 Hz raw; pilot 60 Hz ("S" label) | — | pilot data | PhysioNet `mitdb` v1.0.0, ODC-By 1.0, open access (73.5 MB zip / 104 MB uncompressed). Pilot recipe (`scripts/make_pilot_data.py`): channel 0 (MLII), FIR decimation 360→60 Hz, 300 s chunks. |
| 13 | Sleep-EDF | **no** | — | — | — | — | — | not found | PhysioNet `sleep-edfx` v1.0.0: 8.1 GB, ODC-By 1.0, open (no credentialing). Single EDF records can be fetched with `wget https://physionet.org/files/sleep-edfx/1.0.0/...`. |
| 14 | ILINet | yes | `GP/cdc_fluview_ilinet` 1.3 MB. Related: `GP/cdc_fluview_who_nrevss` 0.7 MB. | arrow | 75 items × 5 variates | W | 1997-10 to 2023-10 (series 0) | GIFT-Eval-Pretrain | Not to be confused with TIME `Global_Influenza/W` (15 countries, WHO-type) or fev `ecdc_ili`. |
| 15 | Jena | yes | `GT/jena_weather/{10T,H,D}`, plus a duplicate 10T copy at `GT/jena_weather/` root; 9.3 MB. Also `C2/eval/fev_datasets/jena_weather`. | arrow | 1 × 21 variates | 10T / H / D | 2020-01-01 to 2020-12-31 | GIFT-Eval test | Note: RMISC's BeutenbergWeather is the same station and was excluded from GP. |
| 16 | KDD Cup 2018 | yes | `GT/kdd_cup_2018_with_missing/{H,D}` 12 MB. Also `C2/real/monash_kdd_cup_2018` 12 MB. | arrow | 270 | H / D | 2017-01-01 to 2018-03-31 | GIFT-Eval test | (Different dataset: `GP/kdd2022` is KDD Cup 2022 wind, 134 series, 10T.) |
| 17 | IMOS Coastal T-S | **no** | — | — | 48 multivariate (TIME: 5T 18, 15T 5, 20T 1, H 24) | mixed | unknown | not found | `Real-TSF/TIME` `Coastal_T_S/{5T,15T,20T,H}` (18 MB arrow). CSV: `TIME-ProcessedCSV/Coastal_T_S` (64 MB; files such as NRSMAI.csv, NRSROT.csv). TsFile: THULab/coastal_t_s. Original is IMOS/AODN; licence there unknown. |
| 18 | IMOS Current Velocity | **no** | — | — | 64 multivariate (TIME: 10T 10, 15T 5, 20T 27, 5T 1, H 21) | mixed | unknown | not found | `Real-TSF/TIME` `current_velocity/*` (13 MB arrow). CSV: `TIME-ProcessedCSV/current_velocity` (37.5 MB; 65 CSVs, NRS ADCP moorings). TsFile: THULab/current_velocity. |
| 19 | M4 Daily | yes | `GT/m4_daily` 39 MB. Also `C2/real/m4_daily` 39 MB. | arrow | 4,227 | D | fake starts (1750-01-01) | GIFT-Eval test | — |
| 20 | M4 Monthly | yes | `GT/m4_monthly` 45 MB. Also `C2/real/m4_monthly` 44 MB. | arrow | 48,000 | M | fake starts (1750) | GIFT-Eval test | — |
| 21 | Oil prices | **no** | — | — | 1 multivariate (TIME) | B (business-daily) | unknown | not found | `Real-TSF/TIME` `Oil_Price/B` (60,420 long-format rows in the THULab conversion). CSV: `TIME-ProcessedCSV/Oil_Price` (0.4 MB). TsFile: THULab/oil_price. The original source is unknown. |
| 22 | MetroPT-3 | **partial, and it is in the pretraining corpus** | `GP/rmisc_Metropt3` 29 MB, built from RMISC. | arrow | 7 univariate channels | stored as "h" placeholder (true rate 10 s) | start set to a placeholder (2000-01-01); real timestamps lost | other uni2ts dataset (RMISC in GP) | Each channel has exactly 1,048,575 points, the Excel row cap, versus 1,516,948 rows at UCI, so this copy looks truncated. Clean sources: UCI id 791 (zip size unknown; licence not verified) or `Real-TSF/TIME` `MetroPT-3/5T` (1 multivariate series, resampled to 5T). **Leakage note:** MetroPT-3 is inside the local pretraining mix (rmisc). |
| 23 | Tennessee Eastman | **no** | — | — | — | — | — | not found | Harvard Dataverse doi:10.7910/DVN/6C3JR1 (Rieth et al. 2017): 4 .RData files, 1.40 GB, not restricted, but has a custom user agreement (whether a click-through or guestbook is required is unknown). HF `tqnnlabs/tqnn-tennessee-eastman-benchmark` has only a README. The original Braatz TEP files: URL unknown. |
| 24 | ETT | yes | `GT/ett1/{15T,H,D,W}` 2.5 MB and `GT/ett2/{15T,H,D,W}` 2.5 MB. Also raw `C2/eval/chronos_datasets_extra/raw/ETT{h1,h2,m1,m2}.csv`, `C2/eval/fev_datasets/ETT`, and HF cache `fev_datasets/ETT/1H`. | arrow / csv / parquet | 1 × 7 variates per config | 15T / H / D / W-THU | 2016-07-01 to 2018-06-26 | GIFT-Eval test | — |
| 25 | Smart Manufacturing | **no** | — | — | 34 machines (multivariate) | H | unknown | not found | `Real-TSF/TIME` `Smart_Manufacturing/H`. CSV: `TIME-ProcessedCSV/Smart_Manufacturing` (2.7 MB, files `machine_*.csv`). TsFile: THULab/smart_manufacturing. The original source is unknown (possibly Kaggle; not verified). |

### 3.2 Hold-out datasets (6)

| Dataset | Found locally? | Local path(s) and size | Format | n | Freq | Date range | Source category | Upstream / notes |
|---|---|---|---|---|---|---|---|---|
| EWELD | **no** | — | — | 1 multivariate (TIME) | 15T | unknown | not found | `Real-TSF/TIME` `EWELD_Load/15T` (205,440 long-format rows). CSV: `TIME-ProcessedCSV/EWELD_Load` (2.1 MB). TsFile: THULab/eweld_load. Original: figshare 21893808 (doi 10.6084/m9.figshare.21893808.v3), `EWELD.zip` 258 MB, licence unknown, no login needed for the download (not verified). |
| Wind Farms | yes (**in the pretraining corpus**) | `GP/wind_farms_with_missing` 657 MB | arrow | 337 | T (1 min) | 2019-08-01 to 2020-07-31 | GIFT-Eval-Pretrain | Also chronos `wind_farms_hourly` (12 MB) and `wind_farms_daily` (1 MB), not local; THULab/wind_farms_minutely. Hold-out leakage: this set is part of the GiftEvalPretrain mix. |
| Bitbrains | yes | `GT/bitbrains_fast_storage/{5T,H}` 313 MB and `GT/bitbrains_rnd/{5T,H}` 126 MB | arrow | fast_storage 1,250 × 2 variates; rnd 500 × 2 variates | 5T / H | fast_storage 2013-08-12 to 2013-09-11; rnd 2013-06-30 to 2013-07-30 | GIFT-Eval test | Also `gift_eval_train_split` in GP contains train cuts of these (a local build). |
| Azure VM 2019 | yes, but only as a pretraining-corpus derivative | `GP/rmisc_AzurePublicDatasetV2` 19 GB (40 shards) | arrow | 661,517 univariate rows from 221,061 source series | 5min | timestamps set to a placeholder (2000-01) | other uni2ts dataset (RMISC; AzurePublicDataset V2 is the 2019 trace) | **Leakage:** this set is in the local pretraining mix. Small clean subsets: `Real-TSF/TIME` `azure2019_D/5T` (989 series, 102 MB), `azure2019_I/5T` (492, 51 MB), `azure2019_U/5T` (78, 1 MB). Original: github.com/Azure/AzurePublicDataset (V2); size unknown. (`GP/azure_vm_traces_2017` is the 2017/V1 trace: 159,472 series, 5T, 2016-11-15 to 2016-12-13, 10 GB; it is not the 2019 trace.) |
| PPG-DaLiA | **no** | — | — | 15 subjects (original) | 64 Hz PPG / 32 Hz ACC (original; not verified) | — | not found | UCI id 495 (zip size unknown; UCI licence not verified). HF mirror `dronefreak/PPG-DaLiA`: 3.7 GB, 15 parquet shards, CC BY 4.0, ungated. |
| US Treasury | **no** | — | — | 1 multivariate (TIME) | B | unknown | not found | Probable match (contents not verified): `Real-TSF/TIME` `US_Term_Structure/B` (373,040 long-format rows; TsFile: THULab/us_term_structure). Other options: `benbind/daily_treasury` (0.6 MB parquet: bill, par-yield and real curves), treasury.gov or FRED (open). Exactly which series is meant is unknown. |

### 3.3 Synthetic / exploratory

| Dataset | Path | Size | n | Length | Freq label | How it was made |
|---|---|---|---|---|---|---|
| nar_pos | `PI/pilot/nar_pos.npz` and `.json` | 0.9 MB | 64 | 4,000 | H (seasonality 24) | `tsfm_adapt.data.synthetic.NonlinearAR` (k=24, hidden=32, gain=2.5, c=1.5, sigma=0.3, period=24, seed 0, series_seed 1). The meta file stores the Monte-Carlo oracle test metrics. |
| dysts | `PI/pilot/dysts.npz` and `.json` | 1.1 MB | 100 | 3,000 | H | `dysts` systems Lorenz, Rossler, Thomas, Halvorsen, Chen, LorenzStenflo, HindmarshRose and SprottB; 4 initial conditions each; pts_per_period=24; 600-step transient dropped; each state dimension stored as its own series. |

These are generated by `scripts/make_pilot_data.py`, and configured in `configs/pilot.yaml` as `custom:<name>`, short term, context 512. (A separate and different `THULab/dysts` exists on HF, 102 MB.)

### 3.4 Every folder in `GT` (GIFT-Eval test, 28 dataset folders plus README.md and gifteval.png; ~1.5 GB, matching the 1.59 GB of `Salesforce/GiftEval` on HF)

| Folder | Configs | Size | n | Freq(s) | Range (series 0) |
|---|---|---|---|---|---|
| bitbrains_fast_storage | 5T, H | 313M | 1250 (2-var) | 5T/H | 2013-08-12 to 09-11 |
| bitbrains_rnd | 5T, H | 126M | 500 (2-var) | 5T/H | 2013-06-30 to 07-30 |
| bizitobs_application | root | 1.3M | 1 (2-var) | 10S | 2023-03-13 to 03-14 |
| bizitobs_l2c | 5T, H | 1.3M | 1 (7-var) | 5T/H | 2020-11-01 to 2021-02-19 |
| bizitobs_service | root | 26M | 21 (2-var) | 10S | 2023-03-13 to 03-14 |
| car_parts_with_missing | root | 616K | 2674 | M | 1998-01 to 2002-03 |
| covid_deaths | root | 240K | 266 | D | 2020-01-22 to 08-20 |
| electricity | 15T, D, H, W | 646M | 370 | 15T/D/H/W-FRI | 2011-01-01 to 2014-12-31 |
| ett1 | 15T, D, H, W | 2.5M | 1 (7-var) | 15T/D/H/W-THU | 2016-07-01 to 2018-06-26 |
| ett2 | 15T, D, H, W | 2.5M | 1 (7-var) | same as ett1 | same as ett1 |
| hierarchical_sales | D, W | 1.0M | 118 | D/W-WED | 2014-01-02 to 2018-12-31 |
| hospital | root | 284K | 767 | M | 2000-01 to 2006-12 |
| jena_weather | 10T, D, H (+ root copy of 10T) | 9.3M | 1 (21-var) | 10T/D/H | 2020 |
| kdd_cup_2018_with_missing | D, H | 12M | 270 | D/H | 2017-01-01 to 2018-03-31 |
| LOOP_SEATTLE | 5T, D, H | 141M | 323 | 5T/D/H | 2015 |
| m4_daily / m4_hourly / m4_monthly / m4_quarterly / m4_weekly / m4_yearly | root | 39M / 1.5M / 45M / 9.9M / 1.5M / 3.9M | 4227 / 414 / 48000 / 24000 / 359 / 22974 | D/H/M/Q/W/A | fake 1750 starts |
| M_DENSE | D, H | 17M | 30 (has past_feat_dynamic_real) | D/H | 2018-01-01 to 2019-12-31 |
| restaurant | root | 1.2M | 807 | D | from 2016-01-13 |
| saugeenday | D, M, W | 160K | 1 | D/M/W | 1915 to 1979 |
| solar | 10T, D, H, W | 33M | 137 | 10T/D/H/W | 2006 |
| SZ_TAXI | 15T, H | 2.3M | 156 | 15T/H | 2015-01 |
| temperature_rain_with_missing | root | 90M | 32072 | D | 2015-05-02 to 2017-04-25 |
| us_births | D, M, W | 84K | 1 | D/M/W | 1969 to 1988 |

The 23 GIFT-Eval-test datasets named in the brief are all present: electricity, solar, ett1/2, m4_daily/m4_monthly, LOOP_SEATTLE, SZ_TAXI, jena_weather, bitbrains ×2, kdd_cup_2018, hierarchical_sales, car_parts, saugeen, temperature_rain, bizitobs ×3, restaurant, us_births, hospital, covid_deaths and M_DENSE.

### 3.5 `GP` top level (GIFT-Eval-Pretrain plus local additions)

**From `Salesforce/GiftEvalPretrain`: all 151 HF folders are present locally (none missing).**

- HF total is 975 GB in 6,682 files.
- Format is arrow `save_to_disk` per folder: `data-000NN-of-000MM.arrow`, `dataset_info.json`, `state.json`. Repo is apache-2.0 and ungated.
- **Individual datasets can be fetched without the rest of the corpus**: `snapshot_download(repo_id, repo_type="dataset", allow_patterns="<folder>/*")`.
- Most of the size is in a few groups:
  - cmip6_1850…cmip6_2010: 33 folders, about 469 GB
  - era5_1989…era5_2018: 30 folders, about 387 GB
  - buildings_900k: 63 GB
  - borg_cluster_data_2011: 15 GB
  - azure_vm_traces_2017: 10.6 GB
  - largest_2017…largest_2021: 17.8 GB
  - alibaba_cluster_trace_2018: 3.0 GB
  - everything else: under 2 GB each, about 10 GB in total

HF folders with sizes in GB:
BEIJING_SUBWAY_30MIN (0.023), HZMETRO (0.002), LOS_LOOP (0.028), PEMS03 (0.038), PEMS04 (0.063), PEMS07 (0.100), PEMS08 (0.036), PEMS_BAY (0.068), Q-TRAFFIC (1.059), SHMETRO (0.020), alibaba_cluster_trace_2018 (3.049), australian_electricity_demand (0.005), azure_vm_traces_2017 (10.632), bdg-2_bear (0.006), bdg-2_fox (0.009), bdg-2_panther (0.004), bdg-2_rat (0.019), beijing_air_quality (0.019), bitcoin_with_missing (0.000), borealis (0.000), borg_cluster_data_2011 (15.059), buildings_900k (63.020), bull (0.012), cdc_fluview_ilinet (0.001), cdc_fluview_who_nrevss (0.001), china_air_quality (0.138), cif_2016_12, cif_2016_6, cmip6_1850 (63.397), cmip6_1855…cmip6_2010 (12.680 each), cockatoo, covid19_energy (0.001), covid_mobility (0.001), elecdemand, elf, era5_1989…era5_2018 (12.884 each), extended_web_traffic_with_missing (1.488), favorita_sales (0.560), favorita_transactions, fred_md, gfc12_load (0.013), gfc14_load, gfc17_load (0.002), godaddy (0.001), hog (0.010), ideal (0.005), kaggle_web_traffic_weekly (0.071), kdd2022 (0.189), largest_2017 (3.446), largest_2018 (3.544), largest_2019 (3.616), largest_2020 (3.610), largest_2021 (3.595), lcl (0.038), london_smart_meters_with_missing (0.665), m1_monthly, m1_quarterly, m1_yearly, m5 (0.235), monash_m3_monthly (0.001), monash_m3_other, monash_m3_quarterly, monash_m3_yearly, nn5_daily_with_missing, nn5_weekly, oikolab_weather (0.003), pdb, pedestrian_counts (0.013), project_tycho (0.006), residential_load_power (1.752), residential_pv_power (1.504), rideshare_with_missing (0.003), sceaux, smart, solar_power (0.030), spain (0.001), subseasonal (0.227), subseasonal_precip (0.039), sunspot_with_missing, taxi_30min (0.222), tourism_monthly, tourism_quarterly, tourism_yearly, traffic_hourly (0.060), traffic_weekly, uber_tlc_daily, uber_tlc_hourly (0.005), vehicle_trips_with_missing, weather (0.172), wiki-rolling_nips (0.164), wind_farms_with_missing (0.689), wind_power (0.030). Folders shown without a size are under 1 MB.

**Local-only additions in `GP`.** These are not part of the HF corpus. Together with the corpus they explain the ~1.2 TB `du`.
- **106 `rmisc_*` folders.** Built locally by `uni2ts/src/uni2ts/data/builder/lotsa_v1/rmisc.py` from HF `nju-zhangsq/RMISC` (197 dirs, 816 GB of parquet). The builder excluded GIFT-test overlaps, duplicates of LOTSA/GP sets, RMISC's own test split and simulations. `rmisc_build_summary.json` reports 1,947,098 series. The 106 folders are:
  ACSF1, AliCar, AMarketChina, AMarketChinaKnownOpen, ApplianceEnergy, AzurePublicDatasetV2 (19 GB), BatteryRUL, BCI_Competetion_IV_1/2a/2b, BooksPerPerson, BoschCNC, BrainInvadersBi2014b, BritainCoal, BTS, Car, CausalEffects, ChengduTaxi, ChinaMinuteStock, CinCECGTorso, Computers, Cryptocurrency(+KnownOpen), CSE-CIC-IDS2018, CSI500, CSTSNonnormalTrain, CSTSNormalTrain, Dominick, EbayServer, EigenWorms, EMG4Gestures, ERCOT, ExchangeRate, FordA, FrothFlotation, Gait, GasPipeline, GasSensorDynamic, GasSensorTemperature, GlobalClimateChange, HAR70Plus, HARTH, HetergeneousHAR, HouseholdPower, HungarianChickenpoxCases, IndoorLocalisation, InlineSkate, KeplerLightCurves, LBNL, Metropt3, MetroTraffic, MiniApp, MotionSense, MotorTemperature, MZVAV, NAB, NIFTYStock(+KnownOpen), OccupancyDetection, OilWell (933 MB; oil wells, not oil prices), OPSD, OPSD-Household, OPSD-PV-Wind, OPSD-When2Heat, PAMAP2, PM25FiveCities, PUMP, Rebound, Rohlik_orders_1D/1W, RoomOccupancy, Rossmann_1D/1W, Satellite, ServerMachineDataset, ShellHackathon, SmartMeterAus30m/60m, SmellSensor, SP500(+KnownOpen), StarLightCurves, StockFactorsCleaned, StockMarketData, SWAT, T-Drive, TetuanPowerConsumption, Tigge, TimeMMD, TushareETFDaily, TushareIndexDaily, TushareStockDaily, TushareStockDailyMetrics, TushareStockWeekly, UK-DALE, UKEconomy, USAirPollution, WADI, WeeklyFuelPricesItaly, WeeklyRoadFuelPrices, WindElec, WISDM_V1/V2/V3, Worms, XiamenAirQuality. The build summary file `rmisc_build_summary.json` is also in this folder.
  - Caveat: rmisc folders use placeholder starts (2000-01-01) and often a placeholder freq "h".
  - RMISC has no MIT-BIH, Sleep-EDF, PPG-DaLiA or TEP.
- `chronos_kernel_synth_1m` (3.9 GB) and `chronos_tsmixup_10m` (41 GB). These come from chronos_datasets `training_corpus`.
- `gift_eval_train_split` (628 MB, 97,177 series) and `gift_eval_train_split_ew0` (653 MB). Local train cuts of the GIFT test configs; see `split_manifest.json`.
- `synth_backbone_v0`, `synth_backbone_v1`, `synth_mixed_v1`, `synth_sarima2_v0`, `synth_sarima2_v1`, `synth_sde_v0`, `synth_stress_v0`, `synth_stress_v1`.
- `README.md`.

I did not measure per-folder sizes for the local-only additions. A `du` over them was blocked by the permission classifier; only the sizes quoted above were measured.

### 3.6 Other local copies (c2repro, training_corpus, HF cache)

- **`C2/real`** (18 GB, arrow, chronos training subsets): electricity_15min 160M, m4_daily 39M, m4_hourly 1.5M, m4_monthly 44M, m4_weekly 1.5M, mexico_city_bikes 148M, monash_kdd_cup_2018 12M, monash_temperature_rain 90M, solar 2.1G, ushcn_daily 899M, weatherbench_daily 13G, weatherbench_weekly 1.8G.
- **`C2/eval/chronos_datasets`** (344 MB parquet): dominick, ercot, exchange_rate, m4_quarterly, m4_yearly, m5, monash_{australian_electricity, car_parts, cif_2016, covid_deaths, fred_md, hospital, m1_monthly/quarterly/yearly, m3_monthly/quarterly/yearly, nn5_weekly, tourism_monthly/quarterly/yearly, traffic, weather}, nn5.
- **`C2/eval/chronos_datasets_extra`**: raw ETTh1/h2/m1/m2.csv.
- **`C2/eval/fev_datasets`** (629 MB parquet): ETT, LOOP_SEATTLE, M_DENSE, SZ_TAXI, australian_tourism, bizitobs_l2c, boomlet (15 BOOM datasets), ecdc_ili, entsoe, epf_{be,de,fr,np,pjm}, ercot, favorita_{stores,transactions}, fred_{md,qd}_2025, gvar, hermes, hierarchical_sales, hospital, hospital_admissions, jena_weather, kdd_cup_2022, m5, proenfo_{bull,cockatoo,gfc12,gfc14,gfc17,hog,pdb}, redset, restaurant, rohlik_{orders,sales}, rossmann, solar, solar_with_weather, uci_air_quality, uk_covid_{nation,utla}, us_consumption, walmart, world_{co2_emissions,life_expectancy,tourism}.
- **`C2/eval/mirror`**: 3.5 MB.
- **`C2/leakage_index`**: 223 MB.
- **`/srv/disk00/ctadler/uni2ts/datasets/training_corpus_kernel_synth_1m`**: 7.8 GB.
- **HF hub cache `/scratch/ctadler/.cache/`**:
  - `datasets--autogluon--chronos_datasets` (213 MB on disk): only README and `monash_m1_yearly` parquet are actually present. The electricity_15min, m4_*, solar and similar folders are empty, left by an incomplete download.
  - `datasets--autogluon--fev_datasets`: only ETT/1H.
  - `datasets--autogluon--chronos_datasets_extra` and `datasets--Salesforce--GiftEval`: empty stubs.
  - `/scratch/ctadler/.cache/datasets/`: arrow builds of `autogluon___chronos_datasets/monash_m1_yearly` and `autogluon___fev_datasets/ETT_1H`, plus 123 anonymous `parquet/default-*` builds (4.6 GB) with the chronos schema (`id, timestamp, target`). Their source paths are not recorded; they are probably C2 parquet loads.

### 3.7 Reference-corpus sources

| Corpus | Local? | Size (HF) | Layout and partial fetch | Access |
|---|---|---|---|---|
| `Salesforce/GiftEvalPretrain` | Yes, complete: all 151 folders in `GP` | 975 GB, 6,682 files | One arrow `save_to_disk` folder per dataset. Single folders can be fetched with `allow_patterns="<name>/*"`. | apache-2.0, ungated |
| `Salesforce/GiftEval` (test) | Yes, `GT` (28 folders) | 1.59 GB, 175 files | Per dataset/frequency arrow folders | apache-2.0, ungated |
| `autogluon/chronos_datasets` | Partial: C2/real (12 configs, arrow), C2/eval/chronos_datasets (27 parquet configs), tsmixup/kernel-synth in GP; HF cache has only m1_yearly | 895 GB, 1,243 files: weatherbench_hourly 779 GB, training_corpus 90.5 GB, weatherbench_daily 18.9 GB, rest ≈ 6 GB | One parquet per config (1–910 shards), so configs can be fetched individually. Configs relevant here and not local: monash_london_smart_meters 0.60 GB, monash_pedestrian_counts 12 MB, wiki_daily_100k 0.59 GB, wind_farms_hourly 12 MB, wind_farms_daily 1 MB, monash_electricity_hourly 31 MB, monash_saugeenday. | licence "other", ungated |
| `autogluon/fev_datasets` | Complete mirror in C2/eval/fev_datasets (47 configs) | 0.66 GB | parquet per config/frequency | licence "other", ungated |
| `nju-zhangsq/RMISC` | 106 of 197 dirs converted into `GP/rmisc_*`; raw parquet deleted after conversion | 816 GB (per the builder header) | One parquet dir per dataset | — |
| `Real-TSF/TIME` | No | 0.22 GB, 152 files (ProcessedCSV 1.15 GB) | GIFT-format arrow per `<dataset>/<freq>/`, so it can be loaded by our gift loader with little change | CC BY-NC 4.0 per the TIME README (2026-05-25 change); the ProcessedCSV repo is tagged apache-2.0 |
| `Datadog/BOOM` | No (only 15 BOOMLET sets via fev) | 2.81 GB, 2,807 dataset folders | arrow `save_to_disk` per `ds-<id>-<freq>` | apache-2.0, ungated |

### 3.8 What would have to be fetched (none needs an HF login or gated access; PhysioNet items are open, not credentialed)

| Missing item | Best source | Size | Account / licence |
|---|---|---|---|
| SG Carpark, IMOS Coastal T-S, IMOS Current Velocity, Oil prices, Smart Manufacturing, EWELD, US Treasury (probable), clean MetroPT-3, clean Azure 2019 (D/I/U subsets) | `Real-TSF/TIME` (fetch only the needed folders) | 0.22 GB for the whole repo; the needed folders total under 0.2 GB | No account. CC BY-NC 4.0 (non-commercial). |
| FreshRetailNet-50K | `Dingdong-Inc/FreshRetailNet-50K` | 115 MB | No account. CC BY 4.0. |
| BOOM (full) | `Datadog/BOOM` | 2.81 GB | No account. apache-2.0. |
| Sleep-EDF | PhysioNet `sleep-edfx` 1.0.0 | 8.1 GB, fetchable per record | Open, ODC-By 1.0. |
| PPG-DaLiA | UCI id 495, or HF `dronefreak/PPG-DaLiA` | UCI zip size unknown; HF 3.7 GB | No account. HF copy is CC BY 4.0; UCI licence not verified. |
| Tennessee Eastman | Harvard Dataverse doi:10.7910/DVN/6C3JR1 | 1.40 GB (4 .RData) | Files are not restricted; a custom terms-of-use agreement applies (whether a click-through is needed is unknown). |
| EWELD (original) | figshare 21893808 | 258 MB zip | Licence unknown. |
| Azure 2019 (full original) | github.com/Azure/AzurePublicDataset (V2) | unknown (large) | Licence unknown (not checked). |
| MetroPT-3 (original, full length) | UCI id 791 | unknown | Licence not verified. |

**Leakage flags for the plan.** Three items are already inside the local pretraining mix: Wind Farms (`GP/wind_farms_with_missing`), Azure VM 2019 (`GP/rmisc_AzurePublicDatasetV2`) and MetroPT-3 (`GP/rmisc_Metropt3`). The first two are hold-out datasets. London Smart Meters, Pedestrian, M5, Wiki and ILINet are dev datasets that are also in GiftEvalPretrain.

---

## 4. Models and HF cache

HF cache: `HF_HOME=/scratch/ctadler/.cache` (hub layout `models--*` directly under it). Jobs run with `HF_HUB_OFFLINE=1`. Sizes are `du -shL` of the snapshot (the bytes that would have to be copied).

| Roster ID | HF repo (code) | Revision pinned in code | Cached? | Cached revision (refs/main or named ref) | Size | Adapter |
|---|---|---|---|---|---|---|
| chronos2-28m | `autogluon/chronos-2-small` (`chronos.py:176`) | none (main) | yes | `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a` | 107M | yes |
| chronos2-120m | `amazon/chronos-2` (`chronos.py:171`) | none | yes | `29ec3766d36d6f73f0696f85560a422f50e8498c` | 456M | yes |
| chronos2-synth | `autogluon/chronos-2-synth` (cache only; **not in code**) | — | yes | `3607918a9fd027d5c465d8213e46b98e2c041cea` | 454M | **no** |
| chronos3-25m | `amazon/chronos-3-tiny` (`chronos.py:181`) | none | yes | `2e83f1493447bff4ff28c9e810298afca3d52273` | 48M | yes |
| chronos3-46m | `amazon/chronos-3-mini` (`chronos.py:186`) | none | yes | `5cb6b99d5bc3d8c2817dd54045e683835aba4746` | 89M | yes |
| chronos3-156m | `amazon/chronos-3-small` (`chronos.py:191`) | none | yes | `807c03969daac1d7048aa2af2b7dadcee11d4747` | 297M | yes |
| toto2-4m | `Datadog/Toto-2.0-4m` (`toto.py:126`) | none | yes | `8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9` | 16M | yes |
| toto2-22m | `Datadog/Toto-2.0-22m` (`toto.py:131`) | none | yes | `685e4ae3e2be8d8998025e53dd98e7fdcb296a89` | 84M | yes |
| toto2-313m | `Datadog/Toto-2.0-313m` (`toto.py:136`) | none | yes | `a7bab288f5e95f8606f8306f86659357e1c001ef` | 1.2G | yes |
| timestral-5m | `mistralai/Timestral-5M` (`timestral.py:115`) | none | yes | `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f` | 20M | yes |
| timestral-28m | `mistralai/Timestral-28M` (`timestral.py:120`) | none | yes | `49b26409ac87b5935539a5d8ffe7f397b720db47` | 107M | yes |
| timestral-123m | `mistralai/Timestral-123M` (`timestral.py:125`) | none | yes | `5a147287addda85f6acd8da3fb8858fe9af7e8f7` | 468M | yes |
| timestral-209m | `mistralai/Timestral-209M` (`timestral.py:130`) | none | yes | `9874d252ab0aae16f7f7c999f98f98d6ad7d8365` | 799M | yes |
| flowstate-r1.1 | `ibm-granite/granite-timeseries-flowstate-r1` (`flowstate.py:43`) | **`r1.1`** (`flowstate.py:44`) | yes | ref `r1.1` = `b80e0f1b1c2d90edebe3d4f243ad046a3f935daa` | 71M | yes |
| moirai2-11m | `Salesforce/moirai-2.0-R-small` (`moirai.py:122`) | none | yes | `30f43ff08c8494f4943ae1521e9d4e94a0fbb389` | 44M | yes |
| kairos-23m | `mldi-lab/Kairos_23m` (`kairos.py:222`) | none; `_snapshot()` takes whichever snapshot is in the cache (`kairos.py:103-108`) | yes | `5123edcc9d6ee6f495bef78ec9fb63bb00ce878d` | 88M | yes (also 10m/50m: 38M/192M cached) |
| tirex2-83m | `NX-AI/TiRex-2` (`tirex.py:52`) | none | yes | `352636173653592b6dceb3fbeee9224ca97952a9` | 678M | yes |
| timesfm25-200m | `google/timesfm-2.5-200m-pytorch` (`timesfm.py:89`) | none | yes | `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` | 883M | yes |
| timesfm3-331m | `google/timesfm-3.0-pytorch` (`timesfm.py:231`) | none | yes | `297aa8f81ab7e152fa70c00de64e2da596d50572` | 1.3G | yes |

- Roster total ≈ 7.3 GB (≈ 7.7 GB with chronos2-synth). Each cache has a single snapshot, so the cached hash is the revision every run so far used. To freeze them, pin these hashes as `revision=` in the adapters, or copy the snapshots to the NAS and keep `HF_HUB_OFFLINE=1`.
- Moirai-2 and MoiraiX load through the local uni2ts checkout (`/srv/disk00/ctadler/uni2ts/src` via `.pth`). Kairos loads through `/scratch/ctadler/src_ext/kairos` via `.pth`. Timestral's code is pinned to git commit `a534bdbd…` in `pyproject.toml`.
- **chronos2-synth:** the weights are cached, but there is **no registry entry and no adapter class** (`models/__init__.py` REGISTRY has no `chronos2-synth`). No rows exist for it in `results/r3/gates`, `results/r3/lrrange`, `configs/lr_grid.yaml`, the pilot or diag4096. It has therefore **not passed G-audit (C1), G-parity (C4), G-determinism (C5) or the LR range test (B2)**. As a Chronos-2 checkpoint it would most likely need only a 3-line subclass of `Chronos2Adapter` with `hf_id = "autogluon/chronos-2-synth"`, then the four gates on GPU. That is an inference, not verified.

---

## 5. Environment

| Item | markov-2 |
|---|---|
| Python | 3.12.16 (system `/usr/bin/python3.12`; venv `/scratch/ctadler/venvs/tsfm-adapt`, created by uv 0.12.4, `include-system-site-packages = false`) |
| torch | 2.15.0+cu132 |
| CUDA (torch build) | 13.2 |
| cuDNN | 9.26.0 (`92600`) |
| `torch.cuda.get_arch_list()` | `['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']`: **includes sm_120** (RTX PRO 6000 Blackwell) |
| NVIDIA driver | 595.112.07 (driver CUDA 13.2), 8× RTX A5000 24 GB. At the time of the check all 8 were at ~100% utilisation and 22–24 GB used by other jobs |
| Lockfile | **None.** No `uv.lock`, `requirements*.txt` or `pylock.toml`. `pyproject.toml` pins every direct dependency with `==` (and Timestral to a git commit), but transitive dependencies are unpinned |
| apptainer / singularity | `/usr/bin/apptainer`, `/usr/bin/singularity`: **apptainer 1.4.5** |
| uv | 0.12.4 (`~/.local/bin/uv`) |

**Making a lockfile.** The quickest option is `uv pip freeze --python /scratch/ctadler/venvs/tsfm-adapt/bin/python > requirements.lock`. That records the exact installed set, including the editable `tsfm-adapt` and the git Timestral. A cross-platform `uv.lock` would need `uv lock` on the project, plus a `[tool.uv.sources]` entry for Timestral and the `--extra-index-url` for the cu132 torch wheels. Then `uv sync --frozen` on Denali.

Two things a lockfile does not capture:
- the `.pth` hooks to `/srv/disk00/ctadler/uni2ts/src` and `/scratch/ctadler/src_ext/kairos`;
- the `Python.h` include path from `uv-python`, which Triton and inductor need for Chronos-3.

The interpreter is markov-2's system `/usr/bin/python3.12`, so the venv will not run on a Denali node unless that node has the same Python at the same path. A uv-managed Python on the NAS, or an apptainer image, avoids the dependency on the host Python.

**Network** (`curl -sI`, HTTP status, time):
- huggingface.co: 200 (0.04 s)
- physionet.org: 200 (0.70 s)
- archive.ics.uci.edu: 200 (0.07 s)
- github.com: 200 (0.13 s)

**Mail.**
- `mail`/`mailx` (`/usr/bin`) and `sendmail` (`/usr/sbin`, Postfix) are installed. Postfix is active with `inet_interfaces = loopback-only`, `relayhost =` empty (direct-to-MX) and `myhostname = markov-2.ics.uci.edu`.
- **Local delivery works.** A test message to the local user `ctadler` arrived in `/var/mail/ctadler`. That mailbox file now contains only this one test message; removing it was blocked by the tool's permission check, so delete it if you like.
- Outbound TCP port 25 to uci.edu's MX (`mxa-004d1a01.gslb.pphosted.com`) is open.
- **I did not send to an external address**, so whether Proofpoint accepts mail from markov-2 is untested. `/var/log/mail.log` is not readable to us. To test: `echo test | mail -s "tsfm-adapt test" <your address>`.
- Whether Denali nodes can send mail is unknown.

**Push notifications.** Claude Code has a `PushNotification` tool. I sent "tsfm-adapt inventory test"; the tool answered "Mobile push requested". Whether it reached your phone depends on Remote Control being connected; please confirm.

---

## 6. Cost model per model (A5000)

No new runs. Sources:
- **Measured:** pilot rows (`results/pilot/rows`, 2,200 runs, ctx 512, batch 32, eval 50 / patience 5, cap 2000); diag4096 Arm A/B/C rows (eval 25 / patience 6); Phase A micro-benchmarks (`results/timing/summary/phaseA.parquet`); A4 packing (`results/r3/packing/rows.jsonl`).
- **Extrapolated:** the A8 cost model (`scripts/estimate_grid_cost.py` fits and calibration 1.066, imported unchanged via `scripts/diag4096_cost.py` functions). I ran it read-only from a scratch script (`cost_inv.py`). It wrote nothing in the repo; `git status` is unchanged.

### 6.1 Per model and method: seconds per step, memory, micro-batch, packing

- **s/step pilot+diag** = median of `compute_s / steps` over non-shared runs in the pilot and diag4096 Arm A (ctx 512, H 48/60, batch 32, bf16; FlowState fp32). This includes the SDPA-math kernel Chronos-3 now trains with.
- **Phase A** = synchronized step time from the micro-benchmark. It predates the Chronos-3 determinism change, so Chronos-3's Phase A times are 1.2–2.1× lower than in the pilot. "—" means not measured: FlowState and Kairos were added after Phase A; some ctx-2048 cells OOMed or were skipped.
- **Peak MB** = `peak_mem_mb` max over pilot/diag runs (ctx 512).
- **Micro-batch** = `train_micro_batch` min over runs. It is 32 everywhere at ctx 512: no run needed micro-batching.
- **Packing** = aggregate throughput gain at k runs per GPU, relative to 1 run (A4, ctx 512, 300 steps). Measured for 5 models × {LoRA, full} only. The k=4 MPS figure is what the A8 model uses.

| model | method | s/step pilot+diag (median, p90) | Phase A s/step ctx 512 / 2048 | peak GPU MB (pilot, ctx 512) | Phase A peak MB ctx 2048 | micro-batch | packing plain k=2/4 | packing MPS k=4 |
|---|---|---|---|---|---|---|---|---|
| chronos2-28m | head | 0.016 (0.018) | 0.017 / 0.017 | 398 | 219 | 32 | not measured | — |
| chronos2-28m | lora | 0.048 (0.054) | 0.061 / 0.068 | 599 | 1109 | 32 | 1.90 / 3.04 | 3.60 |
| chronos2-28m | full | 0.036 (0.040) | 0.043 / 0.046 | 899 | 1482 | 32 | 1.74 / 2.23 | 2.80 |
| chronos2-120m | head | 0.027 (0.030) | 0.031 / 0.047 | 656 | 636 | 32 | not measured | — |
| chronos2-120m | lora | 0.094 (0.105) | 0.123 / 0.159 | 1,480 | 3462 | 32 | not measured | — |
| chronos2-120m | full | 0.074 (0.084) | 0.072 / 0.138 | 3,461 | 5033 | 32 | not measured | — |
| chronos3-25m | head | 0.046 (0.049) | 0.033 / 0.037 | 467 | 281 | 32 | not measured | — |
| chronos3-25m | lora | 0.116 (0.125) | 0.093 / 0.089 | 1,984 | 1308 | 32 | not measured | — |
| chronos3-25m | full | 0.105 (0.115) | 0.077 / 0.075 | 2,836 | 1929 | 32 | not measured | — |
| chronos3-46m | head | 0.068 (0.070) | 0.049 / 0.042 | 607 | 393 | 32 | not measured | — |
| chronos3-46m | lora | 0.179 (0.188) | 0.106 / 0.110 | 3,498 | 2335 | 32 | not measured | — |
| chronos3-46m | full | 0.166 (0.171) | 0.091 / 0.097 | 5,021 | 3408 | 32 | not measured | — |
| chronos3-156m | head | 0.185 (0.190) | 0.090 / 0.097 | 1,241 | 910 | 32 | not measured | — |
| chronos3-156m | lora | 0.523 (0.533) | 0.281 / 0.307 | 11,310 | 7335 | 32 | not measured | — |
| chronos3-156m | full | 0.497 (0.502) | 0.264 / 0.289 | 16,390 | 10791 | 32 | not measured | — |
| toto2-4m | head | 0.023 (0.025) | 0.026 / 0.026 | 73 | 71 | 32 | not measured | — |
| toto2-4m | lora | 0.040 (0.044) | 0.039 / 0.044 | 152 | 469 | 32 | not measured | — |
| toto2-4m | full | 0.038 (0.043) | 0.040 / 0.040 | 242 | 531 | 32 | not measured | — |
| toto2-22m | head | 0.030 (0.032) | 0.032 / 0.031 | 290 | 188 | 32 | not measured | — |
| toto2-22m | lora | 0.058 (0.063) | 0.062 / 0.062 | 469 | 1146 | 32 | 1.94 / 3.97 | 3.70 |
| toto2-22m | full | 0.056 (0.060) | 0.058 / 0.059 | 914 | 1376 | 32 | 1.93 / 3.59 | 3.99 |
| toto2-313m | head | 0.094 (0.099) | 0.106 / 0.111 | 3,940 | 1482 | 32 | not measured | — |
| toto2-313m | lora | 0.185 (0.197) | 0.223 / 0.235 | 4,199 | 6187 | 32 | not measured | — |
| toto2-313m | full | 0.197 (0.216) | 0.235 / 0.264 | 10,967 | 8834 | 32 | not measured | — |
| timestral-5m | head | 0.038 (0.045) | 0.037 / 0.062 | 74 | 87 | 32 | not measured | — |
| timestral-5m | lora | 0.101 (0.127) | 0.111 / 0.135 | 156 | 540 | 32 | 2.00 / 3.82 | 3.94 |
| timestral-5m | full | 0.072 (0.087) | 0.077 / 0.105 | 243 | 672 | 32 | 1.87 / 3.54 | 3.73 |
| timestral-28m | head | 0.045 (0.049) | 0.047 / 0.076 | 211 | 215 | 32 | not measured | — |
| timestral-28m | lora | 0.144 (0.160) | 0.156 / 0.184 | 542 | 1618 | 32 | not measured | — |
| timestral-28m | full | 0.102 (0.111) | 0.106 / 0.139 | 964 | 2121 | 32 | not measured | — |
| timestral-123m | head | 0.063 (0.070) | 0.070 / 0.112 | 655 | 647 | 32 | not measured | — |
| timestral-123m | lora | 0.238 (0.272) | 0.283 / 0.328 | 1,841 | 4706 | 32 | not measured | — |
| timestral-123m | full | 0.168 (0.181) | 0.181 / 0.219 | 3,640 | 6521 | 32 | not measured | — |
| timestral-209m | head | 0.073 (0.078) | 0.070 / 0.125 | 1,024 | 1006 | 32 | not measured | — |
| timestral-209m | lora | 0.276 (0.295) | 0.279 / 0.322 | 2,912 | 6992 | 32 | not measured | — |
| timestral-209m | full | 0.205 (0.228) | 0.207 / 0.316 | 5,907 | 9831 | 32 | not measured | — |
| flowstate-r1.1 | head | 0.132 (0.226) | — / — | 3,979 | — | 32 | not measured | — |
| flowstate-r1.1 | lora | 0.248 (0.397) | — / — | 4,138 | — | 32 | 1.80 / 2.71 | 3.29 |
| flowstate-r1.1 | full | 0.307 (0.469) | — / — | 6,290 | — | 32 | 1.74 / 2.43 | 3.08 |
| moirai2-11m | head | 0.016 (0.017) | 0.015 / 0.912 | 191 | 2285 | 32 | not measured | — |
| moirai2-11m | lora | 0.048 (0.051) | 0.046 / — | 283 | — | 32 | 1.85 / 3.18 | 3.64 |
| moirai2-11m | full | 0.037 (0.041) | 0.035 / — | 532 | — | 32 | 1.87 / 2.58 | 3.44 |
| kairos-23m | head | 0.083 (0.091) | — / — | 2,815 | — | 32 | not measured | — |
| kairos-23m | lora | 0.167 (0.194) | — / — | 3,176 | — | 32 | not measured | — |
| kairos-23m | full | 0.181 (0.200) | — / — | 1,329 | — | 32 | not measured | — |
| tirex2-83m | head | 0.199 (0.218) | 0.227 / 0.472 | 605 | 443 | 32 | not measured | — |
| tirex2-83m | lora | 0.695 (0.724) | 0.741 / 1.455 | 2,078 | 3804 | 32 | not measured | — |
| tirex2-83m | full | 0.714 (0.773) | 0.752 / 1.762 | 3,246 | 4539 | 32 | not measured | — |
| timesfm25-200m | head | 0.043 (0.047) | 0.049 / 0.402 | 1,857 | 2077 | 32 | not measured | — |
| timesfm25-200m | lora | 0.111 (0.125) | 0.113 / — | 2,703 | — | 32 | not measured | — |
| timesfm25-200m | full | 0.122 (0.129) | 0.126 / — | 6,913 | — | 32 | not measured | — |
| timesfm3-331m | head | 0.112 (0.119) | 0.108 / 0.484 | 1,500 | 1533 | 32 | not measured | — |
| timesfm3-331m | lora | 0.241 (0.246) | 0.243 / 1.048 | 5,270 | 17083 | 32 | not measured | — |
| timesfm3-331m | full | 0.286 (0.290) | 0.290 / — | 10,467 | — | 32 | not measured | — |

On a 96 GB Blackwell card every model fits at batch 32 without micro-batching, including at ctx 2048: the largest Phase A peak at ctx 2048 is 17.1 GB (TimesFM-3 LoRA). Many runs per GPU are possible memory-wise. Throughput per run on Blackwell was not measured.

### 6.2 Step distributions under the accepted rules (patience 6, eval every 25, cap 2000 @ ≤4096, 5000 @ 32768)

| Budget | Source | Measured? | head: median / p90 | LoRA: median / p90 | full: median / p90 |
|---|---|---|---|---|---|
| 64 | A8 fit (Phase B, cap 2000, eval 50/5) × 0.8, floor 175 | extrapolated | ≈ 240–390 (per model, 6.3) | ≈ 240–290 | ≈ 240–520 |
| 512 | pilot, **eval 50 / patience 5**, cap 2000 | measured (old cadence) | 400 / 1,550 (n = 360) | 300 / 600 (n = 360) | 300 / 500 (n = 380) |
| 512 | as used in the projection: A8 fit × 0.8 | extrapolated | 240–515 | 240–436 | 240–545 |
| 4096 | diag4096 Arm A, patience 6, **cap 2000**, all LRs on the 3/5-point grid, ecg + nar_pos | measured | 1,000 / 2,000 (n = 144) | 750 / 2,000 | 525 / 1,925 |
| 4096 | ecg only / nar_pos only | measured | 738 / 2,000 · 1,588 / 2,000 | 575 / 2,000 · 1,212 / 2,000 | 450 / 1,525 · 700 / 2,000 |
| 32768 | diag4096 Arm B, no-stop runs replayed at patience 6, cap 5000 (7 models, LoRA/full only, ecg) | measured (emulated) | (uses LoRA) | 925 / 1,175 (n = 7) | 925 / 1,310 (n = 7) |
| 32768 | pilot, eval 50 / patience 5, cap 2000, epoch sampler | measured (old rules) | 1,650 / 2,000 | 1,700 / 2,000 | 1,450 / 2,000 |
| 32768 | as used in the projection: 4096 steps (cap 5000) × Arm B/C ratio (head and LoRA 0.90, full 2.31), capped at 5000 | extrapolated | 835–1,775 | 496–1,786 | 713–4,490 |

Per-model steps used in the projection (LR-stage mean, ctx 512, head / LoRA / full):

| model | steps 64 | steps 512 | steps 4096 (cap 2000) | steps 32768 (cap 5000) |
|---|---|---|---|---|
| chronos2-28m | 240 / 240 / 240 | 242 / 287 / 337 | 1033 / 1292 / 1129 | 933 / 1237 / 2621 |
| chronos2-120m | 240 / 240 / 240 | 240 / 283 / 245 | 850 / 1192 / 829 | 835 / 1094 / 1917 |
| chronos3-25m | 268 / 240 / 240 | 473 / 301 / 306 | 1275 / 1175 / 838 | 1414 / 1278 / 2187 |
| chronos3-46m | 240 / 240 / 240 | 351 / 240 / 253 | 1021 / 858 / 646 | 996 / 801 / 1493 |
| chronos3-156m | 240 / 240 / 240 | 294 / 240 / 240 | 1029 / 796 / 479 | 1380 / 718 / 1108 |
| toto2-4m | 255 / 240 / 240 | 334 / 363 / 406 | 1104 / 1038 / 1262 | 1275 / 1357 / 4490 |
| toto2-22m | 287 / 240 / 289 | 447 / 356 / 545 | 1296 / 1038 / 1279 | 1327 / 1158 / 4182 |
| toto2-313m | 245 / 245 / 240 | 450 / 308 / 280 | 925 / 592 / 608 | 966 / 534 / 1407 |
| timestral-5m | 284 / 240 / 240 | 345 / 357 / 308 | 1212 / 1058 / 667 | 1380 / 1098 / 1542 |
| timestral-28m | 240 / 240 / 240 | 251 / 281 / 272 | 1217 / 838 / 529 | 1617 / 760 / 1224 |
| timestral-123m | 240 / 240 / 240 | 299 / 275 / 294 | 1083 / 638 / 333 | 1553 / 575 / 771 |
| timestral-209m | 240 / 240 / 240 | 240 / 257 / 240 | 1238 / 550 / 308 | 1530 / 496 / 713 |
| flowstate-r1.1 | 283 / 285 / 516 | 335 / 338 / 419 | 1350 / 1271 / 812 | 1775 / 1463 / 1879 |
| moirai2-11m | 386 / 266 / 246 | 515 / 310 / 275 | 1417 / 1029 / 679 | 1797 / 1090 / 1571 |
| kairos-23m | 285 / 273 / 240 | 495 / 436 / 365 | 967 / 1525 / 1204 | 933 / 1786 / 3546 |
| tirex2-83m | 316 / 245 / 240 | 430 / 275 / 272 | 1350 / 821 / 517 | 1380 / 741 / 1195 |
| timesfm25-200m | 242 / 245 / 240 | 328 / 259 / 270 | 1112 / 688 / 371 | 1301 / 620 / 858 |
| timesfm3-331m | 240 / 240 / 240 | 242 / 279 / 240 | 1054 / 804 / 538 | 951 / 726 / 1243 |

### 6.3 Projected A5000 GPU-hours for the full grid

**Assumptions** (M = measured input, E = extrapolated or assumed):
- Datasets: 25 dev + 6 hold-out + nar_pos + dysts = **33**. Every dataset gets the full grid. (E)
- 4 budgets × 3 methods. Runs per cell = LRs at seed 0 + 2 seeds:
  - 4 LRs at 64 and 512, i.e. {1/16, 1/4, 1, 4}, as in the diag4096 projection, so 6 runs per cell. (E: whether 64/512 use 3 or 4 LRs is not stated in the accepted outcomes. With 3 LRs the total drops by about 4%.)
  - 3 LRs at 4096 and 32768, so 5 runs per cell.
- Steps: 6.2 above. The extra seeds use the selected-LR run's steps. (M at 4096 and 32768 for the 18 models on ecg/nar_pos; E elsewhere)
- Per step and per inference window: the A8 Phase A/B fits × calibration 1.066. (M fit, E for unseen contexts)
- **Context: 50/50 mix of 512 and 2048** (v5 §3.3), H = 48 for every dataset. (E: real horizons follow §3.2, and long horizons cost more for rollout models.)
- Validation: 512 windows at step 0 and every 25 steps. Test: 1000 windows for the deployed checkpoint. Plus 5 s overhead per run. (E)
- **"Early evals at 64/512"** is read as 2 extra test-set evaluations (1000 windows each) per run, taken at training steps 64 and 512. This adds < 2%. (E: please confirm the meaning)
- ZS: one evaluation per (model, dataset), validation 512 + test 1000 windows. (E)
- Part 2 extras, for the 10 Part 2 models (kairos = kairos-23m), with ≤ 21 eligible dev datasets:
  - **ΔW:** no GPU time. It is a CPU-side difference of the ft_effect checkpoint. Storage is ≈ 250 GB per v5 §5.5.
  - **C5 transplants:** 21 × 20 ordered pairs × {4096, 32768}, each a test-set inference of 1000 windows.
  - **C7a pooled:** per target B, full FT at 4096 with 3 LRs and seed 0, at that model's 4096 full-FT step count.
  - **Generic control:** 3 LRs full FT at 4096, evaluated on 21 targets.
  - **Not included:** C7b and its controls (mean update, random directions ×5, α sweep ×5, LOO). These are inference only, about 14 test evaluations per (model, B), roughly +1–5 GPU-h per Part 2 model. Shapley and recalibration are also not included.
- **No packing** is applied in the GPU-h figures; they are plain single-run GPU-hours.

| # | model | Part 2 | grid head / LoRA / full | grid total | ZS | C5 | C7a | generic | **total GPU-h** | cumulative | cum. % | Chronos-3 adj. total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | flowstate-r1.1 | yes | 185 / 185 / 231 | 601 | 0.29 | 5.3 | 20.8 | 1.1 | **628** | 628 | 28% | 628 |
| 2 | tirex2-83m |  | 56 / 76 / 119 | 251 | 0.08 | 0.0 | 0.0 | 0.0 | **251** | 880 | 39% | 251 |
| 3 | kairos-23m | yes | 34 / 69 / 118 | 222 | 0.07 | 1.5 | 9.8 | 0.5 | **233** | 1,113 | 49% | 233 |
| 4 | timesfm3-331m |  | 58 / 69 / 105 | 232 | 0.12 | 0.0 | 0.0 | 0.0 | **232** | 1,345 | 60% | 232 |
| 5 | moirai2-11m | yes | 54 / 40 / 42 | 136 | 0.20 | 3.8 | 3.8 | 0.3 | **144** | 1,489 | 66% | 144 |
| 6 | chronos3-156m |  | 26 / 48 / 48 | 122 | 0.07 | 0.0 | 0.0 | 0.0 | **122** | 1,612 | 72% | 233 |
| 7 | timesfm25-200m |  | 33 / 26 / 31 | 91 | 0.11 | 0.0 | 0.0 | 0.0 | **91** | 1,702 | 76% | 91 |
| 8 | timestral-209m | yes | 21 / 33 / 23 | 78 | 0.07 | 1.5 | 1.7 | 0.1 | **81** | 1,783 | 79% | 81 |
| 9 | toto2-313m |  | 18 / 24 / 28 | 69 | 0.06 | 0.0 | 0.0 | 0.0 | **69** | 1,853 | 82% | 69 |
| 10 | timestral-123m | yes | 17 / 24 / 18 | 59 | 0.06 | 1.4 | 1.3 | 0.1 | **62** | 1,915 | 85% | 62 |
| 11 | chronos3-46m |  | 11 / 20 / 20 | 52 | 0.06 | 0.0 | 0.0 | 0.0 | **52** | 1,967 | 87% | 87 |
| 12 | chronos3-25m | yes | 11 / 18 / 19 | 48 | 0.05 | 1.3 | 1.9 | 0.1 | **51** | 2,018 | 90% | 67 |
| 13 | timestral-28m | yes | 12 / 19 / 15 | 46 | 0.05 | 1.3 | 1.3 | 0.1 | **49** | 2,067 | 92% | 49 |
| 14 | chronos2-120m |  | 8 / 20 / 19 | 47 | 0.05 | 0.0 | 0.0 | 0.0 | **47** | 2,114 | 94% | 47 |
| 15 | toto2-22m | yes | 9 / 11 / 21 | 40 | 0.05 | 1.2 | 1.6 | 0.1 | **43** | 2,157 | 96% | 43 |
| 16 | timestral-5m | yes | 9 / 15 / 13 | 37 | 0.05 | 1.2 | 1.1 | 0.1 | **39** | 2,197 | 98% | 39 |
| 17 | chronos2-28m | yes | 4 / 9 / 12 | 25 | 0.05 | 1.2 | 1.0 | 0.1 | **28** | 2,224 | 99% | 28 |
| 18 | toto2-4m |  | 5 / 7 / 15 | 27 | 0.05 | 0.0 | 0.0 | 0.0 | **27** | 2,251 | 100% | 27 |
| | **total** | | | 2,183 | 1.5 | 19.8 | 44.2 | 2.6 | **2,251** | | | 2,413 |

Notes on the table:
- The **"Chronos-3 adj."** column scales Chronos-3's grid GPU-h by the measured pilot/Phase A step-time ratio (1.24–2.05), because the A8 fits come from Phase A, which predates the SDPA-math kernel. This is an upper bound: inference is unaffected. With it, chronos3-156m moves from 7th to 4th.
- **chronos2-synth** has no measurements. If added, assume it costs the same as chronos2-120m (same architecture): ≈ 47 GPU-h (E).
- **Cross-checks:**
  - The diag4096 projection (25 datasets, one cap of 5000 at both 4096 and 32768, no early evals) gave 1,671 GPU-h. Scaling that to 33 datasets gives 2,206, close to the 2,251 here.
  - The A8 backtest ratio was 1.07–1.10 measured/predicted. The pilot's measured 89.9 GPU-h for 2,200 runs agrees with the model.
- **Wall time.** 2,250 GPU-h on 4 A5000s at 85% efficiency is about 27.6 days unpacked. A4's measured packing (×2.8–4.0 at k = 4 for small models) applies mainly to the bottom of the table.
- **How much the move buys.** Moving the top 5 rows to Denali removes about two-thirds: ≈ 1,490 GPU-h (66%) for FlowState, TiRex-2, Kairos, TimesFM-3 and Moirai-2, or ≈ 1,580 GPU-h (65% of 2,413) with Chronos-3-156M in place of Moirai-2 after the correction. The remaining 13 models are ≈ 760–840 GPU-h, about 9–10 days on 4 A5000s unpacked, or about 3–4 days with k = 3–4 packing (the measured gain is ×2.2–4.0 for the small models).
- **FlowState is the single largest item.** It is 0.13–0.31 s/step in fp32, with slow S5 inference at ctx 2048.

---

## 7. Code status against the protocol (v5 numbering; report only)

**Summary** (details and file:line citations below; written by a read-only code audit and spot-checked against `loop.py:134-141`, `windows.py:163-165`, `diag4096.py:305-314` and `cli.py:130-141`):

| Item | Protocol (v5) | Code now |
|---|---|---|
| §2.4 loss scale | s = max(mean\|y_ctx\|, 0.1 × pool mean \|y\|) | s = max(nanmean\|ctx\|, 0.1 × mean\|y\| of **the same window's target**), clamp 1e-6; weight 0 if no observed context. No pool statistic exists anywhere. Same for train and validation |
| §4.2 FlowState / Kairos | rows TBD | filled below (head = `model.decoder.` / `output_patch_embedding.`; LoRA on MLP+SSM gate / all attention+FFN; Kairos has 32 structurally dead tensors under full FT; the C1 summary miscounts them as 28 because of string truncation) |
| §3.4 per-seed draws | draw key `{dataset}\|budget\|{seed}` | **not seed-dependent**: pilot uses data_seed 0 for all seeds; diag4096 hard-codes `\|budget\|0` |
| §4.3 failure handling | 1.5×-val divergence, fp32 fallback, replacement seeds | non-finite stop + train-EMA > 5× rule + OOM micro-batch halving exist; **1.5×-val rule, fp32 fallback, replacement seeds missing** |
| §5.5 storage | forecasts float32 all levels, checkpoints, ΔW | **only row parquets (10–90 KB/run) and diag4096 index streams (≤ 640 KB/run)**; no forecasts/checkpoints/ΔW; test windows capped at 1000 |
| Queue | — | O_EXCL claims + "row parquet exists = DONE"; reusable, but needs array-index partitioning, atomic write (tmp + `os.replace`), error rows ≠ DONE, per-run tasks |

Repo: `/srv/disk00/ctadler/tsfm-adapt` (HEAD de4ab22). "protocol-v6" is not on disk, so the reference is `docs/PROTOCOL_V5.md`. Nothing in the repo was modified: `git status` matches the session-start snapshot. All Python runs were CPU-only reads of parquet/arrow files.

---

### 7.1 Loss scale (§2.4)

**The code now uses** `src/tsfm_adapt/finetune/loop.py:119-141`, `scaled_pinball`:
```python
131    q = q.float()
132    diff = y.unsqueeze(-1) - q
133    loss = torch.maximum(levels * diff, (levels - 1) * diff).mean(-1)
134    mask = ~torch.isnan(y)
135    loss = torch.where(mask, loss, 0.0).sum(1) / mask.sum(1).clamp(min=1)
136    ctx_scale = torch.nanmean(ctx.abs(), dim=1).nan_to_num(1.0)
137    tgt_scale = torch.where(mask, y.abs(), 0.0).sum(1) / mask.sum(1).clamp(min=1)
138    scale = torch.maximum(ctx_scale, 0.1 * tgt_scale)
139    observed = torch.isfinite(ctx).any(1)
140    per_window = torch.where((scale > 0) & observed, loss / scale.clamp(min=1e-6), 0.0)
141    return per_window.mean() if reduce else per_window
```
The formula is **s = max(nanmean|ctx|, 0.1 × mean|y_target of the same window|)**.

How this compares with v5's s = max(mean|y_ctx|, 0.1 × pool mean |y|):
- **Context term:** a mean of |ctx| over the context window that the loader hands over (`context_length` points, e.g. 512, left-padded with NaN; `windows.py:85-90`). It is not the model's internally truncated context. `nanmean` skips NaN (padding and missing values). For an all-NaN context, nanmean gives NaN, `nan_to_num(1.0)` turns it into 1, and the `observed` mask (`:139-140`) then sets the weight to 0.
- **The 0.1× floor exists, but it is not a pool mean.** It is 0.1 × the mean |y| over the observed **target (horizon) points of the same window** (`:137`). No pool, series or dataset statistic is computed anywhere in the repo: a grep for a pool mean finds nothing. The scale therefore depends on the window's own future values. They change only the weighting, never the model input, but this is not what v5 says. v5 does not define "pool" either (per series or per dataset is left open). DECISIONS.md:165 and PILOT_REPORT.md:149 describe the implemented variant as "0.1 × mean |target|".
- **NaN targets:** masked out of the pinball mean (`:134-135`) and out of the target scale (`:137`). The divisor is clamped to at least 1.
- **Epsilon:** `scale.clamp(min=1e-6)` (`:140`). Windows with scale == 0 (all-zero context and target) or with no observed context get weight 0.
- **Reduction:** pinball is averaged over levels, then over observed horizon steps, then over windows. The levels are the model's own `quantile_levels`.
- **Train vs validation use the same function and the same scale.**
  - Train: `loop.py:235`, `loss = scaled_pinball(q, t, c, levels) * (len(t) / len(y))`, on `forward_train`, i.e. teacher-forced (`:234`).
  - Validation: `loop.py:220`, `scaled_pinball(q, y, c, levels).item() * len(y)`, on the ZS/inference path `forward` (unless `teacher_forced=True`, which is only used for the `track_tf_val` gate C3).
  - The C1/C2 gates (`phases.py:131,234-235`) and diag4096 (through `val_loss`/`_train_step`) use the same function. The only train/val difference is the forward path (TF vs inference), not the scale.
- **Stale docstring:** `loop.py:4` repeats the target-floor wording correctly, but DECISIONS.md:22 still says "divided by mean abs(context)" (that is the pre-fix rule).

---

### 7.2 FlowState and Kairos: rows for the §4.2 adapter table

v5 §4.2 columns: Model | Head (= head-only set = G_head) | LoRA targets (r = 8, α = 16) | Notes. In v5 both rows are still "[TBD: mirror from repo]". DECISIONS.md:47-56 (the repo's own adapter table) has **no FlowState or Kairos row**; they appear only in the adapter docstrings and the C1 gate.

**LoRA settings shared by all models:** r = `FTConfig.lora_rank = 8` (`loop.py:59`); α = 2r = 16; dropout 0 (`methods.py:49-51`: `LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.0, target_modules=adapter.lora_targets)`). Under LoRA, only `lora_` params train (`methods.py:54-55`). Under head-only, only params whose name starts with `head_prefixes` train (`methods.py:38-46`).

| Model | Head (= head-only set = G_head) | LoRA targets (r = 8, α = 16) | Notes |
|---|---|---|---|
| flowstate-r1.1 | `model.decoder.` (`flowstate.py:70-72`): the functional-basis decoder `lin`, Linear 512 → 9 quantiles × 256 Legendre coefficients. **1,181,952 params, 2 tensors, 6.4%** of 18,524,928 (C1 row). | Regex `r"model\.encoder\.layers\.\d+\.(mlp\.(w1\|w2\|w3)\|ssm\.output_gate)"` (`flowstate.py:74-76`): gated MLP w1/w2/w3 and the S5 `output_gate` in every encoder layer. **24 modules, 48 tensors, 270,336 params** (C1). Not wrapped, so trained only under full FT: the raw S5 `nn.Parameter`s `B_tilde`, `C_tilde`, `Lambda`, `log_Delta`, `D` (docstring `flowstate.py:28-30`). | **Always fp32**: autocast is disabled inside the adapter because the S5 scan is complex-valued (`flowstate.py:79-82`). `structural_zero_grad` is not declared (base default `()`). C1: 0 zero-grad tensors for head, LoRA and full. No `outside_forecast_graph`. Per-dataset `set_task` gives `scale_factor`. No teacher forcing: CPM single forward. |
| kairos-23m (repo size; v5 says `kairos-{size [TBD]}`) | `output_patch_embedding.` (`kairos.py:155-157`): a ResidualBlock (hidden/output/residual Linear) giving 9 quantiles × 64 steps per decoder segment. **1,698,432 params, 6 tensors, 7.4%** of 23,000,576 (C1). | Regex `r"(encoder\|decoder)\.block\.\d+\.layer\.\d+\.((SelfAttention\|EncDecAttention)\.[qkvo]\|DenseReluDense\.w[io])"` (`kairos.py:159-164`): encoder self-attn q/k/v/o, decoder self- and cross-attn q/k/v/o, and FFN wi/wo in every block. **64 modules, 128 tensors, 589,824 params** (C1). Excluded from LoRA (docstring `kairos.py:35-36`): mixture-of-size input embedding, router, instance-wise RoPE nets, FFT norm, head. | **Structural zero grad** (`kairos.py:116`): `(r"decoder\.block\.\d+\.layer\.0\.SelfAttention\.(q\|k\|rotary_emb)\.",)`. The decoder starts from identical placeholder tokens, so its self-attention cannot change the output. **Dead under full:** 32 tensors, 1,688,576 params (pilot `dead_param_count`). **Dead under LoRA:** the q/k LoRA A/B on decoder self-attention, 16 of 128 tensors, 57,344 of 589,824 params (9.7%). Head: 0 dead. MoE router bias update is disabled (`update_bias_rate = 0`, `kairos.py:145-149`). Teacher forcing: 128-step blocks (`kairos.py:185-188`). Precision: **bf16 autocast like the other models**; v5's "try fp32 for full FT" is not implemented. diag4096 records `precision = "fp32" if model.startswith("flowstate") else "bf16"` (`diag4096.py:327`). |

Supporting evidence:
- **Gate summary** (`results/r3/gates/summary.md:30-35`): all 6 FlowState/Kairos rows PASS. It lists "kairos-23m/full … structural zero 28" and "kairos-23m/lora … structural zero 16".
- **The 28 is a truncation artifact; the true count is 32.**
  - `results/r3/gates/c1/rows/C1__kairos-23m__full.parquet` has `n_zero_grad = 32`, but `expected_zero_grad` is cut at 2000 characters by `phases.py:194` (`";".join(expected_zero)[:2000]`). Its last entry reads just `decoder.`.
  - `gate_report.py:47` counts by splitting that truncated string, so it reports 28.
  - The true structural-zero count is 32: q.weight, k.weight and 6 rotary-net tensors in each of 4 decoder blocks.
- **The C1 procedure differs from v5.** v5 §4.2 says "exactly zero gradient over 8 batches". The code (`phases.py:124-166`) does 3 fp32 eval-mode batches of 16, then 20 bf16 train steps of 32. A structural-zero claim passes at max|grad| ≤ 1e-6 × the model max (`ZERO_GRAD_REL`, `:82`). "Unexpected dead" means exactly 0 over all batches and steps.
- **Per-run dead-param log** (§4.1): `loop.py:309-312,348` takes the trainable params whose grad sum stays exactly 0 over the first `dead_param_steps = 5` steps (`loop.py:68`). It is not diffed against the declared table automatically.

---

### 7.3 Per-seed budget draws (§3.4)

**No. Budget draws do not depend on the training seed anywhere in the repo.**

- `protocol/common.py:56` has `def __init__(self, task: Task, data_seed: int = 0):`. `Data.train` calls `nested_train_windows(self.ds.series, self.spec, budget, self.data_seed, min_pool=min_pool)` (`:65-66`).
- `data/windows.py:163-165`:
  ```python
  rng = np.random.default_rng(data_seed)
  order = rng.choice(total, size=min(max_budget, total), replace=False, shuffle=True)
  flat = np.sort(order[: min(budget, total)])
  ```
  This draw matches the v5 formula, including the nesting. Ordering by (series_id, target_start) is implicit in the flat pool index.
- **Pilot** (`phases.py:418-458`): `Data(Task.from_dict(task["dataset"]))` uses data_seed = 0. `train = data.train(budget)` is built **once per cell** (`:420`) and reused for seed 0 (3 LRs) and seeds 1 and 2 (`:455-456`). The row records `"data_seed": data.data_seed` (`:436`), which is always 0.
- **diag4096** (`diag4096.py:307`): `data = Data(Task.from_dict(task["dataset"]), data_seed=v5_seed(f"{dkey}|budget|0"))`. This is the v5 key with the seed **hard-coded to 0**, and the run seed is fixed at 0 (`:314`).
- **Timing path** (`timing/realistic.py:54`): `nested_train_windows(..., data_seed=0, min_pool=0)`.
- **Data seed vs training seed.** The structures are separate: `Data.data_seed` versus `FTConfig.seed` / `DiagConfig.seed`. But no code path ties the data seed to the run seed. The training seed drives:
  - `torch.manual_seed(cfg.seed)` (`loop.py:256-257`), used for LoRA init;
  - the DataLoader shuffle generator (`loop.py:145`, `_loader(..., cfg.seed)`);
  - in diag4096, a separate sampler seed `v5_seed(f"{model}|{dkey}|{method}|{budget}|{li}|0|train")`, with seed 0 hard-coded in the key (`diag4096.py:313-314`).
- DIAG4096_REPORT.md:180 already flags this: "the pilot used data_seed 0 for all seeds, so its seed-sd underestimates v5's SE_seed."
- **Other v5 §1.2 keys are not used.** Validation and test subsamples use `seed=0` (`common.py:60-61`), not `{dataset}|valsub`. `v5_seed` exists only in `diag4096.py:47-49`.

---

### 7.4 Failure handling (§4.3)

| v5 item | Repo status | Where |
|---|---|---|
| **Divergence: non-finite loss** | Implemented. A non-finite train loss or grad norm stops the run; `opt.step()` is skipped on that step. | `loop.py:247-248` `if torch.isfinite(loss) and torch.isfinite(norm): opt.step()`; `loop.py:318-320` `diverged, reason = True, f"non-finite train loss/grad at step {step}"` |
| Non-finite val loss | Implemented. | `loop.py:331-333`; ZS non-finite at `:292-294` |
| **Divergence: val > 1.5× step 0 for 3 consecutive evals** | **Not implemented.** The repo instead flags train-loss EMA > `diverge_factor` (5.0) × its value at step 10. | `loop.py:65` `diverge_factor: float = 5.0`; `loop.py:322-325` `if not math.isnan(ema0) and ema > cfg.diverge_factor * ema0:`; same in `diag4096.py:182-185`. DECISIONS.md:179 says explicitly: "v5 §4.3's fallback and its 1.5×-val divergence rule are not implemented in this repo". |
| What happens on divergence | Loop stops; weights revert to the best post-0 snapshot, or to ZS (`loop.py:342-345`). The pilot excludes diverged LRs from selection (`phases.py:446`). | |
| **fp32 fallback** | **Not implemented.** There is no rerun at fp32 and no ZS recompute. FlowState is always fp32 (`flowstate.py:81`). diag4096 writes `"fp32_fallback": False` as a constant. | `diag4096.py:21-23` docstring; `diag4096.py:327` |
| **OOM micro-batching** | Implemented. `Chunker` halves the chunk size on OOM down to 1, then re-raises. The training retry zeroes partially accumulated grads (`on_oom=reset`). Gradient accumulation is weighted by `len(t)/len(y)`. The reduced size persists for the rest of the run and is recorded (`train_micro_batch`, `eval_micro_batch`). | `loop.py:158-180` (`self.size //= 2`, `torch.cuda.empty_cache()`); `loop.py:228-244`; recorded at `loop.py:355-356` |
| Kairos internal assert | The library's NaN assertion is converted into a NaN forecast, so the loop records divergence. | `kairos.py:175-180` |
| **Retry logic** | **None for FT runs.** A task that raises (including OOM at size 1) becomes an error row (`status = "error: ..."`) with no retry (`cli.py:146-149`). The only retry is gate C2 (overfit), which tries the grid top, then centre, then bottom (`phases.py:285-290`). | |
| Replacement seeds (≤ 2) / failed (model, method) removal | **Not implemented.** No code found. | |

---

### 7.5 What each run writes, and forecast storage

**Writers in `src/`** (a grep for `to_parquet|np.save|torch.save|save_pretrained|write_text|json.dump` finds only these):
1. `timing/cli.py:153`, `df.to_parquet(rows_dir / f"{task['id']}.parquet", index=False)`: one parquet per **task**. A task holds 1 run (diag4096, cadence, gates) or 5 runs (a pilot cell: 3 LRs + 2 seeds).
2. `protocol/diag4096.py:354`, `np.save(sdir / f"{task['id']}.npy", stream.astype(np.uint16 if len(train) < 65536 else np.int32))`: the sampler index stream, shape [steps, 32], written to `cfg["stream_dir"]` (e.g. `results/diag4096/armA/streams`).
3. `<out>/claims/<task_id>`: a lock file holding the SLURM_JOB_ID string (`cli.py:136-140`).
4. Slurm stdout: `logs/%x-%A_%a.out`, one per array worker, not per run (`timing.sbatch:13`, `diag4096.sbatch:15`).
5. `data/custom.py:82-83` writes dataset npz/json (data build only).

**Not written at all:** forecasts, checkpoints (deployed or ft_effect), ΔW, LoRA/head adapters. diag4096 cap snapshots live only in CPU RAM (`diag4096.py:158-160`). The §5.5 storage items are therefore all unimplemented.

**Measured sizes (apparent bytes, `du -sb`)**

| Output | Location | Count | Bytes |
|---|---|---|---|
| Pilot row parquet (84 cols, 5 runs/file) | `results/pilot/rows/` | 440 files / 2,200 runs | 23.25 MB total; **≈ 52.8 KB/file ≈ 10.5 KB/run** |
| diag4096 row parquet (137 cols; long `val_history` strings, evals every 25 steps up to 10000) | `results/diag4096/armA/rows/` | 432 runs | 37.5 MB; **≈ 86.6 KB/run** (armB/C ≈ 88 KB) |
| Cadence row parquet (78 cols) | `results/r3/cadence/rows/` | 96 runs | 4.47 MB; ≈ 46.4 KB/run |
| C1 gate rows | `results/r3/gates/c1/rows/` | 55 | 1.26 MB; ≈ 22.9 KB |
| Index stream `.npy` (uint16, 64 B/step) | `results/diag4096/armA/streams/` | 432 | 32.6 MB; min 4.1 KB, **median 44.9 KB**, max 414.5 KB (6,475 steps); 10,000 steps would be 640 KB |
| Claims | `*/claims/` | 1 per task | ~5 B content (4 KB block each); e.g. `results/pilot/claims` 39 KB for 440 |
| Logs | `logs/` | 149 files | 1.30 MB total; diag4096 workers 0.4–15 KB each |
| Directory totals | `results/diag4096` 91M, `results/pilot` 43M, `results/r3` 26M, `results/timing` 47M | | |

So a run today costs **about 10–90 KB of metadata plus ≤ 640 KB of index stream**.

**Output levels per adapter (`quantile_levels`)**
- 9 levels (0.1…0.9): chronos2, chronos3, toto2, moirai2, flowstate, kairos, tirex2, timesfm25/3, nbeats.
  - Chronos-2/3 natively predict more levels, but the adapter keeps only the 9 deciles (`chronos.py:35,44,99-101`).
- **21 levels**: timestral (0.01, 0.05…0.95, 0.99; `timestral.py:37`).

**Formula (float32 quantile forecasts):**
`bytes = n_test_windows × H × n_levels × 4`, with `n_test_windows = n_series × W_test` (GIFT: W = min(max(1, ceil(0.1·min_len/H)), 20), m4 = 1; `gift.py:99-105`).
- Add `n_test_windows × H × 4` if targets are stored too.
- Note that **the current code caps test windows at 1000** (`Task.max_test_windows = 1000`, `common.py:40`; subsample at `common.py:61`). With the cap, one forecast set is at most 1000 × H × 36 B (H = 48: 1.73 MB at 9 levels, 4.0 MB at 21). "Every test entity" requires lifting this cap.

**Concrete numbers (all test windows, no cap; series counts from `/srv/disk00/ctadler/uni2ts/datasets/giftevaltest` and `/scratch/ctadler/tsfm-adapt-data/pilot`):**

| Dataset / term | series | H | W | windows | 9 levels | 21 levels (timestral) |
|---|---|---|---|---|---|---|
| electricity/H short (typical) | 370 | 48 | 20 | 7,400 | **12.8 MB** | 29.8 MB |
| ecg (custom) short | 288 | 60 | 20 | 5,760 | 12.4 MB | 29.0 MB |
| nar_pos / dysts short | 64 / 100 | 48 | 9 / 7 | 576 / 700 | 1.0 / 1.2 MB | 2.3 / 2.8 MB |
| m4_monthly short | 48,000 | 18 | 1 | 48,000 | 31.1 MB | 72.6 MB |
| bitbrains_fast_storage/5T short | 2,500 | 48 | 18 | 45,000 | 77.8 MB | 181 MB |
| temperature_rain_with_missing short (largest short) | 32,072 | 30 | 3 | 96,216 | **103.9 MB** | 242 MB |
| electricity/15T long (largest long checked) | 370 | 720 | 20 | 7,400 | **191.8 MB** | 447.6 MB |
| LOOP_SEATTLE/5T long | 323 | 720 | 15 | 4,845 | 125.6 MB | 293 MB |

Per v5 §5.5 (3 selected-LR runs + 1 ZS per (model, dataset, precision)), one cell is about 4 × these numbers: e.g. electricity/H about 51 MB, temperature_rain about 416 MB at 9 levels. Scratch-pad counts: `/tmp/claude-33683/s/394306443700/scratchpad/agent7/counts.json`.

---

### 7.6 Lock-file queue (`src/tsfm_adapt/timing/cli.py`)

- **Task list:** `expand(cfg)` gives a deterministic ordered list of dicts with unique `id`s (`cli.py:116-117`). It can be filtered with `--only <substring>` (`:110,117`) and printed with `--list` (`:112,118-120`).
- **Claiming** is atomic create with `O_EXCL`, not rename:
  ```python
  136  fd = os.open(claims / task["id"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
  137  except FileExistsError: continue
  139  os.write(fd, env["slurm_job_id"].encode())
  ```
  Every worker walks the full list in order and takes the first unclaimed task that has no row.
- **DONE detection:** the row file exists, i.e. `if (rows_dir / f"{task['id']}.parquet").exists(): continue` (`:133-134`). There is no separate DONE marker.
- **Row file:** a parquet with one row per run returned by `execute`. Columns are `task_id`, the env snapshot (`host`, `slurm_job_id`, `slurm_array_task_id`, `gpu_index`, `gpu_uuid`, `gpu_name`, `driver`, `cuda`, `torch`, `python`, `num_workers`, `cpu_threads`; `env.py:55-71`), all run fields, and `status` (`cli.py:144-153`).
- **Stale reclaim:**
  - `--reclaim` (`cli.py:124-127`) deletes **every** claim without a row, whoever holds it. It has no job-ID check, timestamp or heartbeat, so it is only safe when no other worker is alive.
  - `diag4096.sbatch:23-30` is the preemption-safe variant: on (re)start it deletes only the claims whose content equals its own `$SLURM_JOB_ID` and that have no row. This works because a requeued array element keeps its job ID.
  - `timing.sbatch` has no such block.
- **Caveats for reuse:**
  - An exception becomes a row with `status="error: …"` (`cli.py:146-149`), and that **counts as DONE**: a rerun skips it unless the row is deleted. Current data has 0 non-ok rows in pilot, diag4096 armA and C1.
  - The write is not atomic: `to_parquet` goes directly to the final name (`:153`). A kill during the write could leave a partial file that counts as DONE. No temp file or rename.
  - Granularity is per task. A pilot cell (5 runs, with seeds 1–2 depending on seed-0 selection) is one row file, so a preempted cell reruns all 5 runs.
  - The stream `.npy` is written inside `execute` before the row (`diag4096.py:354`), so it can exist without a row.
  - The device is always `cuda` (default device, `cli.py:129`); GPU choice is left to Slurm's `CUDA_VISIBLE_DEVICES`.
- **Reusable for "fixed run list per array task; skip runs that already have DONE":**
  - Reusable as is: deterministic `expand()` ordering; task-id naming; the row-exists skip check; error capture into rows; the env snapshot.
  - Missing:
    - a partition of tasks by `SLURM_ARRAY_TASK_ID`/count (e.g. `tasks[i::n]`), which would make the claims unnecessary;
    - an atomic write (tmp + `os.replace`) or a separate DONE marker written after the outputs;
    - treating `status != ok` as not-done (or a retry list);
    - per-run (not per-cell) task granularity if seeds become independent runs.

---

### 7.7 Hard-coded paths and markov-2 assumptions

These literals come from a grep over `src/`, `scripts/`, `configs/`, `tests/` and `pyproject.toml` (plus the README). **`tests/` has no hits.**

**src/**

| File:line | Literal |
|---|---|
| `src/tsfm_adapt/data/gift.py:24` | `"/srv/disk00/ctadler/uni2ts/datasets/giftevaltest"` (default of `$GIFT_EVAL`) |
| `src/tsfm_adapt/data/gift.py:28` | `DATASET_PROPERTIES = Path("/srv/disk00/ctadler/gift-eval/notebooks/dataset_properties.json")`. No env override. If the file is missing, `domain` silently becomes `None` (`:92`), which changes FlowState's scale factor. |
| `src/tsfm_adapt/data/custom.py:9,27` | `"/scratch/ctadler/tsfm-adapt-data/pilot"` (default of `$TSFM_DATA`) |
| `src/tsfm_adapt/protocol/diag4096.py:242` | `Path("/scratch/ctadler/tsfm-adapt-data/pilot")`, hard-coded and **ignoring `$TSFM_DATA`** |
| `src/tsfm_adapt/protocol/diag4096.py:261,290` | `pd.read_csv("results/pilot/summary/cells.csv")` (relative to the working directory) |
| `src/tsfm_adapt/protocol/common.py:30` | `os.environ.get("TSFM_LR_GRID", "configs/lr_grid.yaml")` (relative to the working directory) |
| `src/tsfm_adapt/timing/smoke.py:25` | `GIFT_RESULTS = Path("/srv/disk00/ctadler/gift-eval/results")` |
| `src/tsfm_adapt/models/kairos.py:53` | `HF_HOME = os.environ.get("HF_HOME", "/scratch/ctadler/.cache")`, plus the docstring paths `/scratch/ctadler/src_ext/kairos` (`:5`) and `/scratch/ctadler/venvs/kairos-ref` (`:12`). The Kairos code is importable only through a `.pth` pointing at the src_ext clone. |
| `src/tsfm_adapt/models/moirai.py:1` | docstring `/srv/disk00/ctadler/uni2ts` (uni2ts is imported through a `.pth` to that checkout; README:33) |
| `src/tsfm_adapt/models/moirai.py:189-190` | `hf_id = "/srv/disk00/ctadler/uni2ts/outputs/pretrain/moiraix/gift_eval_pretrain_weighted/" "moiraix_dec_cpm_0/HF_checkpoints/last"` |
| `src/tsfm_adapt/timing/env.py:59` | `socket.gethostname()` (recorded only; no logic depends on it) |

**scripts/**

| File:line | Literal |
|---|---|
| `scripts/timing.sbatch:7-8` | `#SBATCH --partition=datalab.p`, `#SBATCH --nodelist=markov-2` |
| `scripts/timing.sbatch:16,17,19,23` | `REPO=/srv/disk00/ctadler/tsfm-adapt`; `HF_HOME=/scratch/ctadler/.cache`; `PYINC=/scratch/ctadler/.cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/include/python3.12`; `/scratch/ctadler/venvs/tsfm-adapt/bin/python` |
| `scripts/timing.sbatch:5` | comment: `datalab.p preempts (requeues) low.p jobs` |
| `scripts/diag4096.sbatch:8-9` | `--partition=datalab.p`, `--nodelist=markov-2` (`:5-6` comments mention `low.p`) |
| `scripts/diag4096.sbatch:18,19,20,32` | the same REPO / HF_HOME / PYINC / venv python literals |
| `scripts/arima.sbatch:5-6,13,15` | `datalab.p`, `markov-2`, `cd /srv/disk00/ctadler/tsfm-adapt`, `/scratch/ctadler/venvs/tsfm-adapt/bin/python` |
| `scripts/packing.sbatch:4-5,12,13,15,17` | `datalab.p`, `markov-2`, `HF_HOME=/scratch/ctadler/.cache`, PYINC, `cd /srv/disk00/ctadler/tsfm-adapt`, venv python |
| `scripts/packing_bench.py:56` | `os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]` |
| `scripts/packing_bench.py:140` | `Path(f"/tmp/mps_{os.getpid()}")` |
| `scripts/packing_summary.py:45` | text `"... 32 of markov-2's 64 cores ..."` |
| `scripts/time_storage_io.py:15` | `{"scratch_local": Path("/scratch/ctadler/io_test"), "nas_datalab": Path("/extra/datalab_scratch0/ctadler/io_test")}` |
| `scripts/pilot_report.py:31` | `DATA_ROOT = Path("/scratch/ctadler/tsfm-adapt-data/pilot")` |
| `scripts/make_pilot_data.py:1,8` | docstring `/scratch/ctadler/tsfm-adapt-data/pilot`, `CUDA_VISIBLE_DEVICES=""` |
| `scripts/make_pilot_data.py:101` | `ECG_RAW = Path("/scratch/ctadler/tsfm-adapt-data/raw/mitdb")` |
| `scripts/check_zs_parity.py:37-38` | usage string: `HF_HOME=/scratch/ctadler/.cache ... CUDA_VISIBLE_DEVICES="" ... /scratch/ctadler/venvs/tsfm-adapt/bin/python` |
| `scripts/diag4096_report.py:516-519`, `scripts/diag4096_cost.py:136` | scenario keys `"split_markov2"` (labels, not paths) |
| Relative, working-directory-dependent | `scripts/pilot_report.py:28,29,185,246`; `diag4096_report.py:26,63,258`; `diag4096_cost.py:45-47,159-160`; `gate_report.py:26`; `cadence_summary.py:12,49`; `packing_summary.py:12,52`; `make_lr_grid.py:19,37`; `estimate_grid_cost.py:174-175,195`; `summarize_timing.py:79`; `time_storage_io.py:51-52`; `packing_bench.py:119` (all `results/...` or `configs/...`) |

**configs/**: `configs/diag4096_arm{A,B,C}.yaml:15/13/13`, `stream_dir: results/diag4096/arm{A,B,C}/streams` (relative). No absolute paths or hostnames found in configs.

**pyproject.toml:10-11**: comments only, "Pinned to the versions validated on markov-2 (2026-12-12)" and "local uni2ts path hook". No paths in the build config.

**README.md** (outside the requested set, listed for completeness): `:28` "Setup (markov-2)"; `:30-33` venv path and `.pth` echo to `/srv/disk00/ctadler/uni2ts/src`; `:36` giftevaltest path and `HF_HOME`; `:51-52` `datalab.p`/`low.p`, "Jobs are pinned to `markov-2` (datalab-gpu1 has no `/srv/disk00`)".

**Not found:** `/extra` outside `time_storage_io.py`; any hostname or `CUDA_VISIBLE_DEVICES` handling inside `src/`; any path in `tests/`.

---

## 8. Git

- `git status`: branch `main`, tracking `origin/main`. No modified tracked files. **Untracked:** `results/diag4096/`, `results/pilot/{arima,claims,pctrl}/`, `results/r3/cadence/claims/`, `results/r3/cadence_div10/`, `results/r3/gates/{c1,c1_v1,c1_v2,c1_v3,c2,c3,c3_div10,c5,c6,c6_div10}/`, `results/r3/packing/tmp/` (raw rows, claims and streams; git-ignored by intent or simply never added).
- Remote: `origin git@github.com:Coaster41/tsfm-adapt.git` (fetch and push).
- `ssh -T git@github.com`: "Hi Coaster41! You've successfully authenticated, but GitHub does not provide shell access."
- `git push --dry-run origin main`: `2b19479..de4ab22  main -> main`. **A push would succeed as a fast-forward.** Nothing was pushed.
- The 16 unpushed commits (`origin/main..HEAD`, newest first):
  1. `de4ab22` diag4096 report: frozen rules evaluated (patience 6; cap 2000@4096, 5000@32768 via cost check; 3-pt grid), not applied
  2. `1a90633` diag4096 report + cost projection scripts; frozen rules wired in (ecg validation-only, hygiene asserted at load)
  3. `0c2b1b3` DECISIONS: diag4096 rule interpretations vi-vii (cost-check context, no-patience-passes fallback), before any rule input was computed
  4. `ecb7af7` DECISIONS: diag4096 decision rules frozen before results (verbatim + interpretations)
  5. `8a9d30f` diag4096 pre-freeze diagnostic: separate loop (v5 sampler, index stream, cap snapshots, no-early-stop option), Arms A/B/C configs, preemption-safe workers
  6. `1438086` Gate D: pilot report (go criterion PASS), positive-control diagnostic, handoff
  7. `1eca5ca` Pilot: breakdown tables (LR edge, step cap, references); positive-control long-run diagnostic phase
  8. `f61313c` Training pool starts at each series' first observed value (electricity/H all-NaN contexts); zero-weight unobserved contexts; rerun pilot negative control
  9. `11ebbfb` DECISIONS: normalization audit (no double RevIN)
  10. `640c14a` FT loss: per-window scale floor max(mean|ctx|, 0.1 mean|target|) (electricity/H zero-context windows); rerun pilot negative control
  11. `fc1c749` A8 round-3 grid cost (1,049 A5000 GPU-h; split scenario), Phase B r3 done
  12. `322b611` A4 packing and A5 cadence summaries; gate log
  13. `a266dd5` Round 3 gates C1-C6 summarised (C1/C5 pass, C2/C3 long-horizon caveats, C6 rerun on /100 rule); pilot launched
  14. `d12b959` Round 3: Chronos-3 deterministic training (SDPA math), LR rule centre=lr_div/100 after C6, A5 cadence config, gate/pilot report scripts
  15. `7ddf7e8` Round 3 gates A1/A2/C4-parity/B2/A6/A7: LR range test + rule, Moirai NaN fix, FlowState fp32, ARIMA caps, storage I/O, pilot data generator, protocol phases
  16. `ca96b37` Round 3: FlowState r1.1 + Kairos adapters, teacher forcing, two-checkpoint loop, nested budgets, LR range test, ZS parity gate

---

## What I could not determine, and why

1. **Protocol v6.** It is not on disk, so §7 is checked against v5. Any v6 change to §2.4, §3.4, §4.2, §4.3 or §5.5 is not reflected.
2. **NAS behaviour across hosts.** The rename and O_EXCL atomicity tests were single-host (markov-2). Multi-client behaviour from Denali, including NFS attribute caching (`actimeo` defaults) delaying the visibility of another host's DONE files, was not tested.
3. **Denali specifics:** node OS and Python, CUDA driver, apptainer availability, NAS mount options and throughput from Denali, outbound mail, and Blackwell step times. No access from here.
4. **Cold-cache numbers.** Page caches could not be dropped without root, so the NAS read and `import torch` timings after the copy are partly warm.
5. **External email delivery** from markov-2 was not tested, because I did not want to send to an outside address without asking.
6. **Push notification delivery** to your device is unknown; the tool reported "requested".
7. **Dataset details:**
   - which "Wiki" and which "US Treasury" series are meant;
   - original sources of Oil prices and Smart Manufacturing;
   - licences of EWELD, the UCI zips and the Tennessee Eastman terms;
   - sizes of the local-only giftevalpretrain additions (a `du` over them was blocked by the permission check);
   - series counts and date ranges for the missing datasets.
8. **Cost model gaps:**
   - Step counts at 64 are not measured under any rule, and 512 is measured only under the old 50/5 cadence.
   - The 32768 steps come from 7 models on one dataset (ecg).
   - Per-dataset horizons and contexts were set to H = 48 and a 512/2048 mix.
   - chronos2-synth has no measurements.
   - The meaning of "early evals at 64/512" was assumed.
9. **chronos2-synth gate status** was inferred from the absence of any adapter, config or result. There is no explicit record saying "not run".
