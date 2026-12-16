# Data report (data worktree, 2026-12-16)

Built from code `efacbe8` (clean tree; every MANIFEST carries this hash). 33 datasets (25 dev, 6 hold-out, nar_pos, dysts) → NAS `data/processed/<id>/` (4.2 GB) and `data/frozen/<id>/` (54 MB), loadable with `FrozenDataset.open(id, verify=True)`.
Repo: `data/{datasets.csv, frozen_manifest.json, unseen_split.json, c4_coverage.{csv,json}, eligibility.{csv,json}, refcorpus.csv, audit.csv, build_log/}`.
Code: `src/tsfm_adapt/data/build/` (registry, readers, `tables.py` = all frozen rules), `scripts/data/{build_datasets, build_tables, build_refcorpus, audit, seal_targets, report_table}.py`.
Tests: `tests/test_data_{tables,physio,refcorpus}.py` + `test_contracts.py` (37 pass, CPU). No GPU used. No test metric computed or read.

## Per-dataset table
w = test (= validation) windows per series; pool = stride-1 training windows; test → sample = all test windows → M3 sample. Every pool is ≥ 32,768, so b_eff = nominal everywhere, all 25 dev datasets run all four budgets and enter "4096" (hold-out: 4096 only).

| id | role | series | ent | freq | H | C | w | pool (full→after unseen) | test → sample | unseen |
|---|---|---|---|---|---|---|---|---|---|---|
| london_smart_meters | dev | 5520 | 5520 | 30T | 48 | 2048 | 20 | 155.1M→124.0M | 110400→10000 | yes (1104) |
| electricity_h | dev | 370 | 370 | H | 48 | 2048 | 20 | 9.7M→7.9M | 7400→7400 | yes (74) |
| solar_h | dev | 137 | 137 | H | 48 | 2048 | 19 | 937k→746k | 2603→2603 | yes (28) |
| pedestrian | dev | 66 | 66 | H | 48 | 2048 | 2 | 3.1M→2.5M | 132→132 | yes (14) |
| loop_seattle_h | dev | 323 | 323 | H | 48 | 2048 | 19 | 2.2M→1.8M | 6137→6137 | yes (65) |
| sg_carpark | dev | 354 | 354 | 15T | 48 | 512 | 20 | 4.4M→3.5M | 7080→7080 | yes (71) |
| wiki | dev | 9535 | 9535 | D | 30 | 512 | 4 | 5.8M→4.7M | 38140→10000 | yes (1907) |
| boom | dev | 7466 | 609 | 5T | 48 | 2048 | 20 | 98.4M→77.5M | 149320→9600 | yes (122) |
| m5 | dev | 30490 | 30490 | D | 30 | 512 | 7 | 43.7M→35.0M | 213430→9989 | yes (6098) |
| hierarchical_sales | dev | 118 | 118 | D | 30 | 512 | 7 | 159k→127k | 826→826 | yes (24) |
| freshretailnet_50k | dev | 50000 | 50000 | H | 48 | 512 | 5 | 87.7M→70.1M | 250000→10000 | yes (10000) |
| mitbih | dev | 276 | 45 | S (60 Hz) | 60 | 2048 | 20 | 4.3M→3.3M | 5520→5520 | yes (9) |
| sleep_edf | dev | 7329 | 78 | S (60 Hz) | 60 | 2048 | 20 | 113.5M→90.4M | 146580→9600 | yes (16) |
| ilinet | dev | 226 | 54 | W | 8 | 512 | 1 | 137k→109k | 222→222 | yes (11) |
| jena_h | dev | 21 | 1 | H | 48 | 2048 | 19 | 144k | 399→399 | no |
| kdd_cup_2018_h | dev | 270 | 59 | H | 48 | 2048 | 1 | 2.6M→2.2M | 270→270 | yes (12) |
| imos_coastal_ts | dev | 72 | 24 | H | 48 | 2048 | 6 | 347k | 432→432 | no (24 < 25) |
| imos_current_velocity | dev | 126 | 11 | H | 48 | 2048 | 5 | 369k | 630→630 | no |
| m4_daily | dev | 4227 | 4227 | D | 14 | 2048 | 1 | 9.8M→7.8M | 4227→4227 | yes (846) |
| m4_monthly | dev | 48000 | 48000 | M | 18 | 512 | 1 | 7.8M→6.3M | 48000→10000 | yes (9600) |
| oil_prices | dev | 12 | 12 | B | 30 | 512 | 17 | 47k | 204→204 | no |
| metropt3 | dev | 6 | 1 | 5T | 48 | 512 | 20 | 88k | 120→120 | no |
| tennessee_eastman | dev | 52000 | 1000 | 3T | 48 | 512 | 2 | 23.0M→18.5M | 104000→9880 | yes (200) |
| ett_h | dev | 14 | 2 | H | 48 | 2048 | 20 | 216k | 280→280 | no |
| smart_manufacturing | dev | 170 | 34 | H | 48 | 512 | 4 | 198k→158k | 680→680 | yes (7) |
| eweld | hold | 10 | 10 | 15T | 48 | 2048 | 20 | 185k | 200→200 | — |
| wind_farms | hold | 337 | 337 | T | 48 | 2048 | 20 | 142.1M | 6740→6740 | — |
| bitbrains | hold | 2500 | 1250 | 5T | 48 | 2048 | 1 | 20.2M | 2482→2482 | — |
| azure_vm_2019 | hold | 4677 | 1559 | 5T | 48 | 2048 | 2 | 37.3M | 9354→9354 | — |
| ppg_dalia | hold | 425 | 15 | S (60 Hz) | 60 | 2048 | 20 | 6.6M | 8500→8500 | — |
| us_treasury | hold | 40 | 1 | B | 30 | 512 | 20 | 323k | 800→800 | — |
| nar_pos | syn | 64 | 64 | H | 48 | 2048 | 9 | 195k | 576→576 | — |
| dysts | expl | 100 | 32 | H | 48 | 2048 | 7 | 223k | 700→700 | — |

Counts (frozen, G11): dev unseen-eligible 19/25; b_eff_4096 ≥ 2048: 25/25. C4 (`data/c4_coverage.json`): datasets with entity coverage ≥ 50 % in all of seeds 0–2 = 6 / 11 / 15 / 18 of 19 at 64 / 512 / 4096 / 32768 → **≥ 8 at 4096, so the 50 % filter applies.**
BOOM: most common frequency 5T (617 sub-datasets, 7,626 variables; then T 555, 10S 446, D 433, H 378, 30T 378); 157 exact-duplicate series dropped → 7,466 series, 609 entities.

## Definitions as built (beyond the 12-16 decisions)
- Entities: London household; electricity client; solar plant; pedestrian sensor; LOOP detector; carpark; Wiki page; M5 item×store; hierarchical-sales product; FreshRetail store×product (hourly `hours_sale`, 97 days); KDD station (city:station from the Monash TSF, fetched as raw item `kdd_cup_2018_monash`; all 270 series verified value-identical); IMOS T-S mooring; IMOS velocity mooring site (deployments of a site merged); M4 series; Oil one entity per price series; MetroPT-3 one compressor; ETT ett1/ett2; Smart Mfg machine; EWELD enterprise; Wind farm; Bitbrains/Azure VM; US Treasury one curve; nar_pos series; dysts system×initial condition.
- MIT-BIH: MLII by name (360→60 Hz FIR, 300 s chunks, all chunks); 102 and 104 skipped (no MLII); record 114 now uses MLII (pilot used channel 0 = V5); 201+202 one subject (`s201_202`). TEP: 500 train runs × 500 and 500 test runs × 960 samples, 3 min, 52 variables each.
- Physiological freq is written as `S` (as the pilot's ecg); H = 60, mase/model season 1. TEP season 1 (non-calendar).
- `model_season` extends §6.1 (D 7, W 52, H 24) with B 5, M 12, sub-hourly = steps per day, if the median series has ≥ 2 periods.

## Deviations from the brief (1–5 confirmed by Coen, 12-16)
1. **Wiki:** `wiki-rolling_nips` holds each of 9,535 pages 5× (rolled copies of length 792–912, verified prefixes of each other). Used as-is, test windows leak into longer copies' pools and the page entity split breaks. Built = longest copy per page (9,535 series).
2. **Exact duplicate series dropped** (non-constant, keep first by series_id): BOOM 157 (67 groups were across sub-datasets, i.e. across entities). Not dropped (identical history but different test region): 37 M4 Monthly pairs, 9 Bitbrains VMs with v00 = v01.
3. **ILINet = state level only** (bottom level; national/HHS/census aggregates removed); 49 state series all-NaN dropped → 226 series, 54 entities.
4. **Sleep-EDF sleep period = main night**: longest sleep bout, split at wake > 60 min. The literal first-to-last-sleep-epoch rule spans daytime naps in 35 of 153 records (up to 22.9 h). Changed 49 records; SC4351 (36) and SC4601 (45) have < 48 chunks; 73 kept chunks overlap 'Movement'/'?' epochs. PPG-DaLiA has 17–35 chunks per subject (cap never binds).
5. **Unseen split for development only** (hold-out is sealed anyway; C4 is dev-only). Synthetic/exploratory: none.
6. Window rules not in the spec: trailing NaN trimmed (Bitbrains 76, KDD 76, ILINet 10 series); series < 3·H dropped (none); training windows need ≥ 1 observed target point; val/test windows need ≥ 1 observed target and ≥ 1 observed context point (dropped: Bitbrains 18/18, ILINet 6/4, MetroPT-3 6/0, KDD 2/0 val/test).
7. M3 sample: groups get quota ⌊10,000 · W_group / W_total⌋, entities in seeded order until the next one would exceed it; if a group's first entity alone exceeds its quota, a seeded window subset of it is kept (did not occur).
8. Halves: within pool-length terciles, entities alternate 0/1 in the `split` order; < 2 entities → window parity (Jena, MetroPT-3, US Treasury).

## Audit (`data/audit.csv`, §14.1 + G9)
- §13.1 checks pass on all 33: prefix nesting, max train target end ≤ val_start, no unseen entity in pool/draws/validation, 5 distinct draw hashes. C and the full pool recomputed independently from `values.npy`: identical for all 33; b_eff identical.
- Zero-loss-weight windows: 0 % (pool seed-0 draw, validation, test). Leading-NaN share > 1 %: electricity 19 %, ILINet 3 %, Bitbrains 3 %. Overall NaN > 10 %: Smart Mfg 29 %, electricity 19 %, MetroPT-3 17 %, Wind Farms 17 %, KDD 15 %.
- Zero-scale MASE test windows (sampled): Wind Farms 180 / 6,740 (2.7 %), Bitbrains 22, M5 8, ILINet 6; all others 0.
- Exact test-target = pool-target duplicates (sampled test windows, non-constant targets): M5 1,316, FreshRetail 585, BOOM 198, electricity 36, M4 D/M 18/16, SG 6, ILINet 3, London 2. Sparse counts in M5/FreshRetail; BOOM = partly identical series.
- WQL amplitude concentration (top 5 % of series' Σ|y| on validation): highest Bitbrains 0.81, MetroPT-3 0.76, electricity 0.65, Jena 0.62, ILINet 0.56, TEP 0.54.
- **Offset ratio** (median over validation windows of mean|ctx| / std ctx): **flag > 10: IMOS Coastal T-S 39** (PSAL 409, PRES_REL 27, TEMP 18 per variable) and **Tennessee Eastman 75**. Below 10 but with high variables: IMOS velocity 5.5 (PRES_REL 313, TEMP 22), Jena 2.5 (pressure 140). Others ≤ 6.7.
- C = 512 despite long series for SG Carpark, Oil, MetroPT-3, US Treasury, Smart Mfg: the rule needs 2,048 *observed* points in the 2,048-context, and scattered NaN (business-day holidays, gaps) break every such span. Literal spec; say if "≥ 2,048 observed in a longer span" was meant.

## Reference corpus (`data/refcorpus.csv`, NAS `processed/refcorpus/`)
5,000 series, 84 families (79 non-empty; cmip6/era5/largest/bdg-2 one family each), equal quota per family by water-filling (~88), uniform within; key `refcorpus`. GIFT-Eval-Pretrain 4,363, chronos_datasets 637. Excluded: rmisc_*, synth_*, tsmixup, kernel-synth, gift_eval_train_split*, every study dataset and relatives (london/lcl, pedestrian, wiki, m5, ILINet/WHO-NREVSS, wind_farms, azure 2017, beijing_air_quality, chronos m4_*, electricity_15min, solar, kdd_cup_2018, hospital). Chronos folders that copy a GIFT folder (fred_md, nn5, m1, tourism, traffic, weather, cif, australian_electricity) merged into the GIFT family, copies dropped. One real overlap removed (FRED housing starts = M4 monthly 48).
Disjointness assertion vs all 33 processed datasets and 28 raw study folders: **PASS** (0 non-degenerate collisions; 3–4 near-constant 256-value windows not counted). Freq mix: sub-hourly 1,512, H 963 (+6H 88), D 1,229, W 531, M 404, Q 273. Large families (era5, cmip6, buildings_900k, borg, largest, weatherbench) are sampled by seeded scan without a full count.

## Sealing — done 12-16 (25 datasets: 19 dev unseen_dev, 6 hold-out; 8 have nothing to seal)
`processed/values.npy` already has the test region NaN for every sealed series (`test_sealed` = dev unseen entities in 19 datasets + all hold-out series); `test_unsampled` is not sealed. `scripts/data/seal_targets.py` recomputes the targets from raw in memory, checks the frozen tables match, and writes `results/sealed/{unseen_dev,holdout}/targets/<id>.npz.gpg` (+ plaintext index json) using **GPG public keys only**.
Written: `unseen_dev/targets` 17 MB, `holdout/targets` 3.9 MB; sealed-series counts equal `test_sealed` in every `series.parquet`. `scripts/data/verify_nas.py` re-hashes all 94 NAS items written by data (processed, frozen, refcorpus, 2 raw items, 25 sealed files): all OK, no temp/partial entries, no file without a manifest entry.

## Decisions (Coen, 12-16)
- Deviations 1–5 confirmed. Offset flags (IMOS Coastal T-S 39, TEP 75): left to data → **kept unchanged**; both are flagged in `audit.csv` (`flag_offset`) for a sensitivity analysis without them.
- Sealing: GPG public keys from Coen (unseen_dev `AB5C4E8A5C3B1E7D`, holdout `65A0804D72BFE425`); secret keys stay with Coen.

## Open questions
1. C rule with scattered NaN (5 datasets at 512): keep literal?
2. Oil prices: one entity per price series (12) and US Treasury one entity (40 curve points): OK?
3. Wind Farms: 2.7 % of sampled test windows have zero MASE scale (dropped and counted by §2.1): OK for a hold-out?
