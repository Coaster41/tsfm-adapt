# Decision rules (frozen 2026-12-14, DECISIONS.md; interpretations i–vii)

Arms complete: {'A': True, 'B': True, 'C': True}

## Rule 1: patience (Arm C, cap 10000, LoRA + full pooled)

| patience | runs | median r (cap 10000) | p90 r | passes | LoRA median / p90 | full median / p90 |
|---|---|---|---|---|---|---|
| 6 | 14 | 0.014% | 0.945% | yes | 0.027% / 0.993% | 0.000% / 0.726% |
| 12 | 14 | 0.000% | 0.320% | yes | 0.000% / 0.442% | 0.000% / 0.134% |
| 20 | 14 | 0.000% | 0.134% | yes | 0.000% / 0.216% | 0.000% / 0.077% |

**Patience = 6** (rule 1).

## Rule 2: step cap at 4096

Budget 4096 (Arm C) (patience 6):

| cap | method | runs | cap-hit | median r | p90 r | passes | Arm A cap-hit (18 models) |
|---|---|---|---|---|---|---|---|
| 2000 | lora | 7 | 0% | 0.027% | 0.993% | yes | 0% |
| 2000 | full | 7 | 0% | 0.000% | 0.726% | yes | 0% |
| 5000 | lora | 7 | 0% | 0.027% | 0.993% | yes | 0% |
| 5000 | full | 7 | 0% | 0.000% | 0.726% | yes | 0% |
| 10000 | lora | 7 | 0% | 0.027% | 0.993% | yes | 0% |
| 10000 | full | 7 | 0% | 0.000% | 0.726% | yes | 0% |

**Cap at 4096 = 2000** (rule 2).

## Rule 2: step cap at 32768

Budget 32768 (Arm B) (patience 6):

| cap | method | runs | cap-hit | median r | p90 r | passes |
|---|---|---|---|---|---|---|
| 2000 | lora | 7 | 0% | 1.848% | 5.560% | no |
| 2000 | full | 7 | 0% | 2.093% | 5.069% | no |
| 5000 | lora | 7 | 0% | 1.848% | 5.560% | no |
| 5000 | full | 7 | 0% | 2.093% | 5.069% | no |
| 10000 | lora | 7 | 0% | 1.848% | 5.560% | no |
| 10000 | full | 7 | 0% | 2.093% | 5.069% | no |

Cost check at cap 10000 (plain days on 4 GPUs, mix of contexts): split scenario markov-2 13.5, all on A5000 20.7 (512: 10.6 / 15.5; 2048: 16.3 / 25.9).

**Cap at 32768 = 5000** (rule 2 (no cap qualifies -> 10000); cost check (> 8 days on 4 GPUs) -> 5000).

## Rule 3: LR grid at 4096 (ecg, 18 models)

ecg, cap 2000:

| method | models | argmin at ×1/16 | p90 regret, low side | low fires | argmin at ×16 | p90 regret, high side | high fires | grid |
|---|---|---|---|---|---|---|---|---|
| head | 18 | 6% (1) | 0.00% | no | 0% (0) | 0.00% | no | {×1/4, ×1, ×4} |
| lora | 18 | 0% (0) | 0.00% | no | 6% (1) | 0.00% | no | {×1/4, ×1, ×4} |
| full | 18 | 6% (1) | 0.00% | no | 0% (0) | 0.00% | no | {×1/4, ×1, ×4} |

**head: {×1/4, ×1, ×4}** (rule 3).
**lora: {×1/4, ×1, ×4}** (rule 3).
**full: {×1/4, ×1, ×4}** (rule 3).
