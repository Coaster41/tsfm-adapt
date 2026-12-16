# Contamination table: validation (2026-12-16)
 
The contamination table for the frozen roster (19 checkpoints = 11 corpus columns) × the 31 real datasets (25 development + 6 hold-out) plus dysts and nar_pos. Every cell was re-checked against the primary source: model cards, papers and Hugging Face corpus file trees, all fetched on 2026-12-16. It starts from `dataset-candidates.md` §4. Evidence screenshots are in `shots/` (PDF pages with the relevant lines highlighted in yellow; web pages with highlighted text). Machine-readable version: `contamination_validated.csv` (long format, with the verified code and the protocol §10 recoding side by side).
 
## Table
 
| Split | Dataset | Chronos-2 (28m,120m) | Chronos-2-Synth | Chronos-3 (25m,46m,156m) | TimesFM-2.5 | TimesFM-3 | Toto-2 (4m,22m,313m) | Timestral (5–209m) | TiRex-2 | Moirai-2 | FlowState r1.1 | Kairos-23m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | London Smart Meters | **Y** | N | **Y** | **Y** | **Y** | N | ? | **Y** | **Y** | **Y** | **Y** |
| dev | Electricity (hourly) | T | N | T | N | N | N | ? | **Y*** | T | N | N |
| dev | Solar (NREL Alabama) | T | N | T | N | N | N | ? | **Y*** | T | N | N |
| dev | Pedestrian Counts | **Y** | N | **Y** | **Y** | **Y** | N | ? | **Y** | **Y** | **Y** | **Y** |
| dev | LOOP Seattle | N | N | N | N | N | N | ? | N | T | N | N |
| dev | SG Carpark | N | N | N | N | N | N | ? | N | N | N | N |
| dev | Wikipedia daily (wiki_daily_100k) | **Y** | N | **Y** | **Y** | **Y** | N | ? | **Y** | S | **Y** | **Y** |
| dev | BOOM | N | N | **Y** | N | N | N† | ? | N | N | N | N |
| dev | M5 | N | N | N | **Y** | N | N | ? | N | **Y** | **Y** | **Y** |
| dev | Hierarchical Sales | N | N | N | N | N | N | ? | N | T | N | N |
| dev | FreshRetailNet-50K | N | N | **Y** | N | N | N | ? | N | N | N | N |
| dev | MIT-BIH (ecg) | N | N | N | N | N | N | ? | N | N | N | N |
| dev | Sleep-EDF | N | N | N | N | N | N | ? | N | N | N | N |
| dev | CDC ILINet | N | N | S | **Y** | **Y** | N | ? | **Y** | **Y** | **Y** | **Y** |
| dev | Jena Weather | N | N | N | N | N | N | ? | N | T | N | N |
| dev | KDD Cup 2018 | T | N | T | N | N | N | ? | **Y*** | T | N | N |
| dev | IMOS Coastal T-S | N | N | N | N | N | N | ? | N | N | N | N |
| dev | IMOS Current Velocity | N | N | N | N | N | N | ? | N | N | N | N |
| dev | M4 Daily | T | N | T | N | N | N | ? | **Y*** | T | N | N |
| dev | M4 Monthly | T | N | T | N | N | N | ? | **Y*** | T | N | N |
| dev | Oil prices | N | N | N | N | N | N | ? | N | N | N | N |
| dev | MetroPT-3 | N | N | N | N | N | N | ? | N | N | N | N |
| dev | Tennessee Eastman | N | N | N | N | N | N | ? | N | N | N | N |
| dev | ETT (m1+m2) | N | N | N | N | N | N | ? | N | T | N | N |
| dev | Smart Manufacturing | N | N | N | N | N | N | ? | N | N | N | N |
| holdout | EWELD Load | N | N | N | N | N | N | ? | N | N | N | N |
| holdout | Wind Farms (hourly) | **Y** | N | **Y** | S | S | N | ? | **Y** | S | **Y** | **Y** |
| holdout | Bitbrains fast-storage | N | N | N | N | N | N | ? | N | T | N | N |
| holdout | Azure VM 2019 | S | N | S | S | S | N | ? | S* | S | S | S |
| holdout | PPG-DaLiA | N | N | N | N | N | N | ? | N | N | N | N |
| holdout | US Treasury term structure | N | N | N | N | N | N | ? | N | N | N | N |
| synthetic | dysts | N | N | ? | ? | ? | N | ? | **Y** | N | N | N |
| synthetic | nar_pos | N | N | N | N | N | N | N | N | N | N | N |
 
**Codes:**
- **Y**: same series in the documented corpus.
- **Y\***: in only one of TiRex-2's two documented corpora (fev vs GIFT-Eval).
- **T**: GIFT-Eval train split seen; test split documented as excluded.
- **S**: same source or provider, different extraction, period or resolution.
- **S\***: S, but only in TiRex-2's fev corpus.
- **N**: absent from a complete documented list, or explicitly decontaminated.
- **N†**: BOOM vs Toto-2 (see below).
- **?**: not verifiable from public sources.
 
**Protocol §10 recoding** (done in the CSV): Y\* → Y, S\* → S, N† → N.
 
**"?" rate per family (31 real datasets):** Timestral 31/31; every other family 0/31.
 
## Changes from `dataset-candidates.md` §4
 
| Cell | Was | Now | Why | Evidence |
|---|---|---|---|---|
| **M4 Monthly** (whole row) | not in §4 | filled | It is a development dataset but was never in the candidate matrix. Chronos-2 Table 6 lists M4 (Monthly). Chronos-3 lists the M4 competition, and GIFT-Eval has `m4_monthly` → T. TiRex-2 fev corpus only → Y\*. GIFT-Eval-Pretrain has no M4, so TimesFM / FlowState = N. Kairos Table 20 has no M4. Moirai-2 → T | `chronos2_p20`, `web_chronos3_trainingdata`, `tirex2_p33`, `corpus_gifteval_tree`, `corpus_gifteval_pretrain_tree`, `kairos_p28` |
| **Kairos-23m** (whole column) | "corpus not identified" (archive index §5) | filled, 0 "?" | Kairos App. I.1, Tables 17–20, lists PreSTS dataset by dataset. §3.5 says all GIFT-Eval and TSLib splits are excluded. The HF card for `mldi-lab/Kairos_23m` says it is trained on PreSTS | `kairos_p7`, `kairos_p26`–`p28`, `web_kairos23m_card` |
| **Chronos-2-Synth** (column) | protocol said "N" | N confirmed | The HF card says synthetic data only. dysts is also N: its generators are TSI, TCM and KernelSynth | `web_chronos2synth_card`, `chronos2_p13` |
| Chronos-3 × Azure VM 2019 | N | **S** | `TRAINING_DATA.md` lists Azure VM Traces (2017). That is the same source-level overlap that gives S in every other column. The 2019 series themselves were removed with TIME | `web_chronos3_trainingdata` |
| TimesFM-2.5 / 3 × Wiki | S | **Y (presumed)** | TimesFM's Wikimedia corpus is all Wikimedia pages, Jan 2012 – Nov 2023, minus mostly-zero series (TimesFM paper §4), so the `wiki_daily_100k` pages are presumably the same series. This can't be checked item by item; it is S at minimum. **Coen decided Y (2026-12-16)** | `timesfm1_p5`, `web_timesfm25_card`, `web_timesfm3_card` |
| TiRex-2 × Azure VM 2019 | S | S\* | `azure_vm_traces_2017` is only in the fev corpus. Same as S after recoding | `tirex2_p31` |
 
Every other cell in the 30 rows carried over from §4 matched the sources.
 
## What each column rests on
 
| Column | Corpus as documented | Screenshots |
|---|---|---|
| Chronos-2 (28m, 120m) | Table 6 (23 real datasets) plus synthetic data. Includes GIFT-Eval *train* portions, no test portions (§5). The 28m card (`autogluon/chronos-2-small`) points to the same paper and the same two corpora | `chronos2_p7`, `chronos2_p10`, `chronos2_p20`, `web_chronos2small_card`, `web_chronos2_card` |
| Chronos-2-Synth | Synthetic only | `web_chronos2synth_card`, `chronos2_p13` |
| Chronos-3 (25m, 46m, 156m) | `TRAINING_DATA.md` (one list for all 5 sizes). Every fev-bench and TIME series removed, matched by value. GIFT-Eval train portions (e.g. Solar, Electricity) kept | `web_chronos3_trainingdata`, `web_chronos3_card_sizes`, `corpus_fev_datasets_tree`, `corpus_time_tree` |
| TimesFM-2.5 | GIFT-Eval-Pretrain + Wikimedia + Google Trends + synthetic | `web_timesfm25_card`, `corpus_gifteval_pretrain_tree`, `timesfm1_p5` |
| TimesFM-3 | Same, minus GIFT-Eval-Pretrain datasets that overlap fev-bench (so M5 → N) | `web_timesfm3_card`, `corpus_fev_datasets_tree` |
| Toto-2 (4m, 22m, 313m) | Datadog internal data (42.5%) + TempoPFN synthetic data (57.5%). **The released checkpoints are the base models.** Public data enters only the fine-tuning stage, which was applied to the 2.5B model for the GIFT-Eval leaderboard. So N holds for our sizes | `toto2_p1`, `toto2_p2`, `toto2_p5`, `toto2_p6`, `toto2_p11` |
| Timestral (4 sizes) | Pretrained on synthetic data only, then post-trained on real + synthetic data; **the real part is not listed** → "?" for every real dataset | `timestral_p9` |
| TiRex-2 | App. F, Tables 12–13: one corpus per benchmark checkpoint (fev / GIFT-Eval), plus 1% dysts | `tirex2_p31`–`p33`, `web_tirex2_card_versions` |
| Moirai-2 | **The full** non-leaking GIFT-Eval-Pretrain (paper §4; the card says "subset") + GIFT-Eval train split + Chronos-Mixup over non-leaking Chronos data + KernelSynth + internal Salesforce data | `moirai2_p6`, `moirai2_p7`, `web_moirai2_card`, `corpus_gifteval_tree` |
| FlowState r1.1 | A subset of GIFT-Eval-Pretrain (Tables 4–5) + a subset of the Chronos corpus (Table 6) + CauKer. The card says none of it is in GIFT-Eval | `flowstate_p19`–`p21`, `flowstate_p23`, `web_flowstate_card` |
| Kairos-23m | PreSTS: Chronos + Moirai (LOTSA) real data, minus GIFT-Eval/TSLib, + own synthetic generator | `kairos_p7`, `kairos_p26`–`p28`, `web_kairos23m_card` |
 
**Membership checks against corpus trees** (`corpus_*_tree.png`, highlighted):
- GIFT-Eval-Pretrain **has**: `london_smart_meters_with_missing`, `lcl`, `pedestrian_counts`, `m5`, `cdc_fluview_ilinet`, `wind_farms_with_missing`, `azure_vm_traces_2017` and the Wikipedia extracts.
- GIFT-Eval-Pretrain **has no**: M4, `kdd_cup_2018`, electricity, LOOP Seattle, hierarchical_sales, ETT, Jena or Bitbrains (full listing in the screenshot).
- GIFT-Eval: the datasets coded T (Electricity, Solar, LOOP Seattle, Hierarchical Sales, Jena, KDD Cup 2018, M4 Daily/Monthly, ETT, Bitbrains) are all in it.
- fev-bench contains ETT, LOOP Seattle, Jena, M5, Hierarchical Sales, `solar` and `boomlet`. That is why Chronos-3 and TimesFM-3 are N where they are.
 
## Caveats on cells kept as is (worth a look before you freeze)
 
1. **Chronos-3 × BOOM = Y, but partial.** fev-bench has a `boomlet` subset of BOOM, and Chronos-3 removed fev-bench series by value. So the boomlet series are N and the rest of BOOM is Y.
2. **Chronos-3 × Solar = T, with a residual question.** The card names Solar as a GIFT-Eval train portion it kept. But fev-bench's `solar_1D`/`solar_1W` are the same 137 Alabama plants (2006) at daily and weekly resolution (`fev_solar_1D_viewer`). Value-matching probably didn't catch the 10-min/hourly versions, which is consistent with the card. T stands on the card's wording.
3. **Wind Farms = S for the GIFT-Eval-Pretrain family** (TimesFM, Moirai-2). Their copy is the Monash minutely version of the same 337 farms, so the measurements are the same at a different resolution. I kept §4's S; Y is also defensible.
4. **The public TiRex-2 checkpoint corpus is not stated.** The card says the decontaminated versions (-g, -f) are released "alongside" it, so it is probably not decontaminated. That supports the protocol's Y\* → Y. It also means it *might* contain LOTSA datasets that neither documented corpus has (e.g. LOOP Seattle, Hierarchical Sales). Those cells are coded N from the two documented corpora.
5. **Chronos-3 × Oil prices / US Treasury = N (S is arguable).** The TIME series were removed by value. But `TRAINING_DATA.md` lists the US EIA and the US Treasury (Bureau of the Fiscal Service) as sources. I could not confirm which provider TIME's Oil_Price comes from. The ILINet × Chronos-3 cell is S on the same grounds (US CDC is listed).
6. **TimesFM-2.5 × Electricity / Jena / M4 = N per the card.** TimesFM-1 trained on all three (`timesfm1_p5`). Whether 2.5 was warm-started from earlier weights is not documented.
7. **Toto-2 × BOOM = N†.** BOOM comes from a Datadog staging environment kept separate from the production metrics used for training (Toto-1 paper). The Toto-2 report doesn't restate this.
8. **dysts:** TiRex-2 = Y (1% of samples; its dysts eval split was held out). Chronos-3, TimesFM and Timestral = "?", because their synthetic generators aren't itemised. nar_pos is our own generated data, so N everywhere.
 
## Left as "?" for you to do by hand
- **Timestral × all 31 real datasets:** the report doesn't list the real post-training data. Only the authors can resolve this.
- **Chronos-3 / TimesFM / Timestral × dysts:** synthetic generators not itemised.
 
## Files
- `contamination_validated.csv`: 33 rows × 11 columns in long format (`code_verified`, `code_protocol`).
- `shots/`: 41 PNGs.
  - `<model>_pN.png`: PDF page N, highlighted.
  - `web_*.png`: model cards and `TRAINING_DATA.md`.
  - `corpus_*_tree.png`: full HF file trees.
  - `fev_solar_1D_viewer.png`.
- `src/`: the downloaded papers, cards and HF API listings (for re-checking).
- `scripts/`: the scripts that regenerate the screenshots and the table.
 
Sources: Chronos-2 arXiv 2510.15821; Chronos-3 HF `amazon/chronos-3` (`TRAINING_DATA.md`); TimesFM HF cards and arXiv 2310.10688; Toto-2 arXiv 2605.20119; Timestral arXiv 2610.37585; TiRex-2 arXiv 2607.01204 and HF card; Moirai-2 arXiv 2511.11698 and HF card; FlowState arXiv 2508.05287 and HF card; Kairos arXiv 2509.25826 and HF `mldi-lab/Kairos_23m`; HF trees for `Salesforce/GiftEvalPretrain`, `Salesforce/GiftEval`, `autogluon/fev_datasets`, `autogluon/chronos_datasets`, `Real-TSF/TIME`.
 