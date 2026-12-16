# Archive reference index: dangling references in the current project docs (2026-12-15)
 
The current project docs point to definitions and files that were removed from the project and archived locally in `C:\Users\Coen\Downloads\tsfm-adapt\project-archive\`. This index resolves each one, says where the definition lives in the archive (file:line), and lists the references that the archive does **not** resolve.
 
**How to use it:** look up the term or file below; the "Archive source" column is the file and line to open. Definitions are copied in short form so you usually don't need to open the archive. Nothing here changes `research-plan-v6.md` or `protocol-v6.md`.
 
---
 
## 1. Signals named in protocol-v6 §7 without a definition
 
protocol-v6 §7 lists these as exploratory ("Exploratory | D-shift, D-season, …, P4, P6, P8, shift-dial dose-response"). v5 said "definitions as in v4" (protocol-v5.md:308); v4 is archived. Where v4 and the earlier `protocol-part1.md` differ, the v4 wording is the later one.
 
| Signal | Definition | Hypothesised sign (research-plan-v2) | Archive source |
|---|---|---|---|
| **P4** | Activation OOD score: Mahalanobis distance of the **mean-pooled last-layer embeddings** of the target's validation windows from the reference-set embeddings (same reference corpus as D-atyp), per model | + (more OOD → more gain). "Must add over D-typ" (old name of D-atyp) | protocol-v4.md:160; protocol-part1.md:214; research-plan-v2.md:258 |
| **P6** | Gradient coherence at init: mean pairwise cosine similarity of gradients from **8 pool batches** at the pretrained weights | + (coherent gradients → FT helps). To be compared with the k-step probe at matched compute | protocol-v4.md:160; protocol-part1.md:215; research-plan-v2.md:259 |
| **P8** | Context sensitivity: log MASE_ZS(C/4) − log MASE_ZS(C) | Coen: + | protocol-v4.md:160; protocol-part1.md:216; research-plan-v2.md:260 |
| **D-shift** | RBF-MMD (median-heuristic bandwidth) between catch22 vectors of pool windows and validation windows (≤ 2,000 each) | — | protocol-v4.md:157; protocol-part1.md:187–188 |
| **D-season** | STL seasonal strength; v5 adds "at `model_season`" (protocol-v6 §6.1 defines `model_season`) | — | protocol-v4.md:158; protocol-v5.md:308 |
| **D-entropy** | Normalised Welch spectral entropy, and permutation entropy (order 5) | — | protocol-v4.md:158 |
| **complexity** ("statistical complexity") | Jensen–Shannon statistical complexity (Rosso 2007, order 5) | — | protocol-v4.md:158; protocol-part1.md:212 |
| **D-disagree** | Median over windows of the std across models of ŷ_median / s (**no log**, round-2 fix E17; part1 had used log) | — | protocol-v4.md:159 |
| **Shift dial** (dose-response) | TempoPFN sine at off-grid periods (outside the 24 / 168 / 7 grid) + regime-switching OU (transition matrix documented), at **5 shift levels**; the analysis is D-atyp and g along the levels | — | protocol-v4.md:161, 271; protocol-part1.md:335 |
 
**Related naming gaps:**
- **P5a** implies a **P5b**: P5b was the "layer probe gap" (best-layer vs last-layer readout), moved to Part 2 in v2 and later dropped. research-plan-v2.md:256, 282.
- There is **no P7**; P-SIW took that slot. Full v2 pair-level list: P1, P2, P3, P-SIW, P5a, P5b, P-ECE, P4, P6, P8 (research-plan-v2.md:249–260).
- **H5** is missing from the hypothesis numbering because H5 became "signal family B" (research-plan-v3.md:210; research-plan-v2.md:171).
 
## 2. Design items referenced as "v5 / unchanged / as before"
 
| Reference in current docs | Where it's referenced | What it means | Archive source |
|---|---|---|---|
| **The 25 development + 6 hold-out datasets** | protocol-v6 §1.1, §8.7 ({IMOS ×2}, {M4 ×2}); plan §2.4; every "n = 25" | See table below. Unchanged since v4 (research-plan-v5.md:106: "33 datasets … unchanged from v4"). The current docs never list them; `data/datasets.csv` (protocol-v6 §1.1) is a code-side file still to be written | research-plan-v4.md:127–139 |
| **Matched tier (7)** | plan §4.2 | chronos2-28m, chronos3-25m, toto2-22m, timestral-28m, flowstate-r1.1, moirai2-11m, kairos(-23m). = the Part 2 models minus the Timestral ladder (5m, 123m, 209m) | protocol-part2.md:41; research-plan-v4.md:85–98 |
| **"The deterministic search of v5 §12.1"** (Shapley subset) | protocol-v6 §12.1 | 10 datasets. (1) candidates = eligible development datasets; (2) quadrants = median split of D-noise and D-atyp (ties to lower half); (3) similar pair = catch22 distance in the bottom quartile of candidate pairs; (4) enumerate all 10-subsets; feasible if ≥ 2 per quadrant, ≥ 3 same-domain pairs that are not similar, ≥ 3 similar cross-domain pairs; (5) objective: maximise the minimum pairwise distance in the z-scored (D-noise, D-atyp) plane; ties → larger total pool → lexicographic IDs; (6) relaxation: quadrant min 2 → 1; similar cross-domain 3 → 2; same-domain 3 → 2; log the level | protocol-v5.md:475–481 |
| **"Clipping as in v5"** (Shapley) | protocol-v6 §12.8 | Non-finite errors map to the clip; primary cells: no coalition below v(∅) − 1; clips {0.5, 1, 5} reported. v5 also had: if L < 3, the last block is G_late (and the first G_early if L = 2), list those models; per-parameter-normalised mass in C1 | protocol-v5.md:579–591 |
| **"The v5 disattenuated estimator"** (H-conv sensitivity) | protocol-v6 §8.3; plan | v5 model: log err_FT,test ~ P1_val (within) + dataset FE + (1\|model:dataset), per method at 4096. β corrected for P1's reliability; reliability = split-half (by entity, §3.7) correlation of validation P1 across models within dataset, Spearman–Brown adjusted. (v6 adds: pooled across datasets, floored at 0.5, from R4-E5) | protocol-v5.md:352–360 |
| **Selection rules** TEMPLATE, LogME, Linear-MSE | protocol-v6 §8.7 (named without formulas) | TEMPLATE = S_dl + S_pl + λS_ta, λ = +1, on pool windows; LogME and Linear-MSE on last-layer features. S_dl / S_pl / S_ta are defined in `candidate-signals-ft-gain.md` §F | protocol-v5.md:417–419; protocol-v4.md:244–246 |
| **Pre-pilot H-method prediction "head-only ≥ 80%"** | plan §6.2; advisor review | Coen's prediction in the v5 predictions table; Claude's was "constrained small, FFT large" | research-plan-v5.md:182 |
| **Reference corpus** | protocol-v6 §7.0 | Already restored in v6.1 (G2); v4 wording at protocol-v4.md:153 | — |
 
**The 33 datasets (research-plan-v4.md:129–139):**
 
| Domain | Development (25) | Hold-out (6) |
|---|---|---|
| Energy | London Smart Meters, Electricity, Solar | EWELD, Wind Farms |
| Transport | Pedestrian, LOOP Seattle, SG Carpark | — |
| Web / cloud | Wiki, BOOM | Bitbrains, Azure VM 2019 |
| Retail | M5, Hierarchical Sales, FreshRetailNet-50K | — |
| Health | MIT-BIH, Sleep-EDF, ILINet | PPG-DaLiA |
| Nature | Jena, KDD Cup 2018, IMOS Coastal T-S, IMOS Current Velocity | — |
| Finance / econ | M4 Daily, M4 Monthly, Oil prices | US Treasury |
| Industrial | MetroPT-3, Tennessee Eastman, ETT, Smart Manufacturing | — |
| Synthetic (2) | nar_pos; shift dial (v4). dysts was dropped in v4 and re-added as exploratory in v6 | — |
 
Pilot names: `ecg` = MIT-BIH, `electricity/H` = `electricity_h` = Electricity (hourly). These differ from `dataset-candidates.md` §7's suggested 25 (e.g. ETT and M4 Monthly are in; PTB-XL, PPG-DaLiA-as-dev and FRED-MD are not).
 
## 3. Decision and finding IDs from earlier rounds
 
| ID | Where referenced | Meaning | Archive source |
|---|---|---|---|
| **D1–D15** (round 3) | decisions-since-v5 §A; plan v6 header; synthesis R4 ("you declined D9") | D1 specificity ladder; D2 recalibration baseline / H-cal; D3 triangulate C7; D4 C5/C7 on all ~21 eligible datasets; D5 promote the convergence slope (H-conv); D6 cross-model per-series bridge; D7 C1/C2 exploratory; **D8 gain-cell gate (not adopted)**; **D9 venue-switch rule (declined)**; D10 dataset contamination covariate; D11 LR range test per (model, method); D12 Family B reporting and Holm split; D13 Time-PEFT complexity signal (rejected); D14 store adapters/checkpoints; D15 H = 720 note | review-round3-synthesis.md:29–46 |
| **R3-E3** | review-round4/implementation-review R4-E3 ("the job R3-E3 gave it") | Linear contrasts had dropped the "own gain > 0" filter, so harm cells pushed C4/C7 toward support; fix: restrict Part 2 contrasts to gain cells (> 2·SE, select on seeds 1–2) | review-round3-synthesis.md:61 |
| **R3-E1…E46** generally | v5 tags carried into reviews | Round-3 implementation findings | review-round3/implementation-review.md; review-round3-synthesis.md:55–90 |
| **"G1–G6" in the round-4 reviews** | implementation review R4-E27 | v4/v5 used G1–G6 for **pilot gates** (protocol-v4.md:18). Not the Gemini findings. See §5 naming note | protocol-v4.md:18; protocol-v5.md:14 |
| **I3, I-SIW, M-rank, M-arch, M4/M5 (signals)** | not in current docs; only in archived plans | Dropped exploratory items (R3-E34 flagged them as undefined) | research-plan-v2.md:240–269; review-round3/implementation-review.md:300 |
 
**Section numbers in the round-4 reviews** (advisor, implementation, conference: "plan §3.2", "spec §12.10", "plan §2.6 item 16", "spec §12.6 control 1", etc.) refer to **v5**, which those reviewers read. Open `research-plan-v5.md` / `protocol-v5.md` in the archive to follow them. The Gemini review read v6 (pre-v6.1).
 
## 4. Files and papers referenced by name
 
| Referenced as | Where | Resolves to |
|---|---|---|
| `research-plan-v5.md`, `protocol-v5.md` | plan/protocol v6 headers; handoff; round-4 reviews | Archive (same names) |
| `review-round3-synthesis.md`, `review-round3/` | handoff | Archive (same names) |
| `review-round2-synthesis.md`, v2–v4 plans/specs | handoff | Archive: `review-round2-synthesis.md`, `research-plan-v2/v3/v4.md`, `protocol-v4.md`. The v2/v3-era spec was split as `protocol-part1.md` + `protocol-part2.md`; `project-plan.md` is the original plan that v2 replaced |
| `TSFM_finetuning_prelim_review.md` | candidate-signals header ("Companion to …") | Archive: **`prelim-review-zero-shot-vs-finetuned.md`** (renamed) |
| Cross-domain / transferability-estimation review (Ding et al. survey, Tong et al., Okanovic et al., Linear MSE) | candidate-signals §B, §E, §F | Archive: **`cross-domain-review.md`** (§2.6–2.7, lines 79–136) |
| `research-plan-v6.md` | — | The archive also holds a copy of v6 (with v6.1); the project copy is the live one |
 
**Short paper names used in `candidate-signals-ft-gain.md`** (all from the prelim review; IDs from its Sources list, lines 450–471, and OpenReview table, lines 418–436):
 
| Short name | Paper | ID |
|---|---|---|
| Break-even | When Do Foundation Models Pay Off? A Break-Even Analysis… (Tan Jerome & Simon) | arXiv 2607.04919; repo nicolaisi/fm_breakeven |
| Laglil | Foundation Models and Fine-Tuning: Toward a New Generation… (Laglil et al.) | arXiv 2607.23146 |
| TimeTic | Estimating TSFM Transferability via In-Context Learning (ICLR'26 reject) | arXiv 2509.23695; OpenReview P6HdPrHiQI |
| TEMPLATE | Unified Transferability Metrics for TSFMs (NeurIPS 2025) | neurips.cc/virtual/2025/poster/117228 |
| CWRE | Cross-Window Relations for Transferability Estimation (ICLR'27 sub.) | OpenReview mqftaOFSQ1 |
| Time-PEFT | Temporal and Multichannel Complexity-Based FT (ICML 2026) | PMLR v306 (na26b) |
| SFF | Lost in the Non-convex Loss Landscape (ICLR 2026) | arXiv 2606.08578 |
| MSFT | Multi-Scale Finetuning for Encoder-based TSFMs | arXiv 2506.14087 |
| TimesFM-ICF | In-Context Fine-Tuning for TSFMs (ICML 2025) | arXiv 2410.24087 |
| TSFM-Bench | (KDD 2025) | arXiv 2410.11802 |
| TSAD | Adaptation Strategies for TSFMs in Anomaly Detection | arXiv 2601.00446 |
| Catastrophic-forgetting paper | Foundation vs. Specialized Models: Catastrophic Forgetting… | arXiv 2510.00809 |
| \*Drift ≠ Damage (low-trust) | Counterfactual Test of Encoder Adaptation (FMTS'26 workshop) | OpenReview vCMsYPCHL0 |
| \*Representation Change Misleads (low-trust) | ICLR'27 submission | OpenReview 49iaAECsEy |
| Augmentation workshop | What Does Augmentation Actually Add… (FMTS'26) | OpenReview qMttHt9btE |
| TSFMAudit | ICLR'27 submission | OpenReview XXW67VWVM2 |
| EMG-FoundBench | ICLR'27 submission | OpenReview gyvTwLPqXm |
| SSL-transfer | ICLR'27 submission | OpenReview XSjPe6NrqH |
| Frequency Matters | When TSFMs Fail Under Spectral Shift (BERT2S'25) | OpenReview frTj7IiRSi |
| Feofanov et al. | Bridging the Fine-Tuning Gap in TS Classification (TSALM'26) | prelim review line 331 |
| Tune-as-Inference | Amortized Configuration Learning for TSFMs (TSALM'26) | prelim review line 336 |
| Ding et al. survey | Which Model to Transfer? A Survey on Transferability Estimation | arXiv 2402.15231 (cross-domain-review.md:79) |
| Model Selector (Okanovic et al.) | All models are wrong, some are useful (AISTATS 2025) | arXiv 2410.13609 (cross-domain-review.md:136) |
| "My reanalysis (17 tables)" | Claude's re-tabulation in the prelim review §4 | prelim review lines 56–66, 381–416; data/scripts were in a local `data/`, `scripts/` folder, not in the archive |
 
## 5. Not resolvable from the archive
 
These are referenced but are neither in the project nor in the archive.
 
| Reference | Where | Likely location / note |
|---|---|---|
| **`pilot-addendum.md`** (§A H-method pilot numbers, §B compression slopes, §C early-eval / best-step evidence at 512) | gemini-review (G1, G5, G7); assessment | Not archived. Probably the pilot coding session's output in the `tsfm-adapt` repo |
| **Pilot report appendices A, B, C, E** (A: method breakdown; B: crude compression slopes 0.61–0.94 ecg, 1.34–1.37 dysts; C: LR edge-selection rates; E: nine ecg examples) | round-4 reviews, synthesis, decisions §D | The project's `PILOT_REPORT.md` has only "Appendix: every cell". The reviewers' copy was a condensed version with lettered appendices. Check `docs/PILOT_REPORT.md` / `results/pilot/summary/` in the repo |
| **`context.md`** (round 3 and round 4, plus the Gemini context note) | all reviews | Generated locally for reviewer subagents (handoff: "copy the docs to local files plus a context.md"); never a project doc |
| **Kairos "PreSTS" corpus** | protocol-v6 §10 ("Rows to add: Kairos (PreSTS)") | The archive only says "check its PreSTS corpus" (protocol-v4.md:265). The contamination codes for Kairos are still open |
| Repo files: `DECISIONS.md`, `docs/HANDOFF.md` (gate log A1–A8, "A5" cadence, "A8" grid cost), `docs/figs/pilot/*.png`, `results/…`, `configs/…`, `data/*.csv` | PILOT_REPORT, protocol-v6 | Code repo `tsfm-adapt` on markov-2, not project docs. `data/datasets.csv`, `data/refcorpus.csv`, `data/contamination.csv` are still to be created |
| Evidence folders `screenshots/`, `sources/`, `scripts/` | dataset-candidates.md | Local outputs of the dataset research; not in the archive folder |
 
## 6. Other things found while checking
 
- **Naming collision:** "G1…G13" in protocol-v6 tags (e.g. "[v6.1, decided, G3]") are **Gemini findings**; in v4/v5, G1–G6 were **pilot gates**; in `PILOT_REPORT.md` the pilot gates are C1–C6 (now G-audit, G-overfit, G-TF, G-parity, G-determinism, G-LR per protocol-v6). Hypotheses C1–C7 are separate again.
- **Conflicting H-conv predictions:** `handoff-2026-12-14.md` item 9 records head / LoRA / full = **0.6 / 0.4 / 0.2**; `decisions-since-v5.md` §D and plan v6 §6.2 record **0.8 / 0.7 / 0.6**. The plan's predictions table is what will be preregistered, so the handoff figure looks like an earlier value. Worth confirming which one you actually stated first, since the table carries dates.
 