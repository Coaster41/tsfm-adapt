# Round-3 correctness gates

- **C1**: 55/55 pass
- **C2**: 51 pass, 17 head plateau, 2 fail of 70
- **C3**: 8/12 pass
- **C5**: 55/55 pass
- **C6**: 34/55 interior or flat, 21 at the edge of the sweep; post-hoc: 3-point grid regret median 0.00%, max 0.98%, <0.5% in 54/55

## C1 gradient / parameter audit: 55/55 pass

Evidence: `results/r3/gates/c1/rows/`

| case | status | detail |
|---|---|---|
| chronos2-120m/full | PASS | trainable 119,477,664; structural zero 24; merge nan |
| chronos2-120m/head | PASS | trainable 3,653,280; structural zero 0; merge nan |
| chronos2-120m/lora | PASS | trainable 1,622,016; structural zero 0; merge 4e-07 |
| chronos2-28m/full | PASS | trainable 27,934,624; structural zero 12; merge nan |
| chronos2-28m/head | PASS | trainable 1,583,520; structural zero 0; merge nan |
| chronos2-28m/lora | PASS | trainable 540,672; structural zero 0; merge 4e-07 |
| chronos3-156m/full | PASS | trainable 127,039,232; structural zero 41; merge nan |
| chronos3-156m/head | PASS | trainable 8,693,984; structural zero 0; merge nan |
| chronos3-156m/lora | PASS | trainable 1,622,016; structural zero 0; merge 0 |
| chronos3-25m/full | PASS | trainable 16,085,920; structural zero 24; merge nan |
| chronos3-25m/head | PASS | trainable 3,758,816; structural zero 0; merge nan |
| chronos3-25m/lora | PASS | trainable 294,912; structural zero 0; merge 0 |
| chronos3-46m/full | PASS | trainable 32,730,432; structural zero 36; merge nan |
| chronos3-46m/head | PASS | trainable 5,272,800; structural zero 0; merge nan |
| chronos3-46m/lora | PASS | trainable 540,672; structural zero 0; merge 0 |
| flowstate-r1.1/full | PASS | trainable 18,524,928; structural zero 0; merge nan |
| flowstate-r1.1/head | PASS | trainable 1,181,952; structural zero 0; merge nan |
| flowstate-r1.1/lora | PASS | trainable 270,336; structural zero 0; merge 3e-07 |
| kairos-23m/full | PASS | trainable 23,000,576; structural zero 28; merge nan |
| kairos-23m/head | PASS | trainable 1,698,432; structural zero 0; merge nan |
| kairos-23m/lora | PASS | trainable 589,824; structural zero 16; merge 2e-07 |
| moirai2-11m/full | PASS | trainable 11,387,208; structural zero 0; merge nan |
| moirai2-11m/head | PASS | trainable 591,360; structural zero 0; merge nan |
| moirai2-11m/lora | PASS | trainable 350,208; structural zero 0; merge 3e-07 |
| nbeats/full | PASS | trainable 4,188,083; structural zero 2; merge nan |
| timesfm25-200m/full | PASS | trainable 231,289,280; structural zero 0; merge nan |
| timesfm25-200m/head | PASS | trainable 32,768,000; structural zero 0; merge nan |
| timesfm25-200m/lora | PASS | trainable 2,048,000; structural zero 0; merge 4e-07 |
| timesfm3-331m/full | PASS | trainable 330,710,976; structural zero 37; merge nan |
| timesfm3-331m/head | PASS | trainable 737,856; structural zero 0; merge nan |
| timesfm3-331m/lora | PASS | trainable 3,276,800; structural zero 0; merge 8e-07 |
| timestral-123m/full | PASS | trainable 122,606,720; structural zero 0; merge nan |
| timestral-123m/head | PASS | trainable 3,788,800; structural zero 0; merge nan |
| timestral-123m/lora | PASS | trainable 2,050,560; structural zero 0; merge 3e-06 |
| timestral-209m/full | PASS | trainable 209,312,256; structural zero 0; merge nan |
| timestral-209m/head | PASS | trainable 4,939,776; structural zero 0; merge nan |
| timestral-209m/lora | PASS | trainable 2,949,120; structural zero 0; merge 7e-07 |
| timestral-28m/full | PASS | trainable 27,821,184; structural zero 0; merge nan |
| timestral-28m/head | PASS | trainable 1,880,064; structural zero 0; merge nan |
| timestral-28m/lora | PASS | trainable 737,280; structural zero 0; merge 1e-06 |
| timestral-5m/full | PASS | trainable 5,208,960; structural zero 0; merge nan |
| timestral-5m/head | PASS | trainable 792,576; structural zero 0; merge nan |
| timestral-5m/lora | PASS | trainable 245,760; structural zero 0; merge 8e-07 |
| tirex2-83m/full | PASS | trainable 82,510,960; structural zero 54; merge nan |
| tirex2-83m/head | PASS | trainable 1,788,480; structural zero 0; merge nan |
| tirex2-83m/lora | PASS | trainable 700,800; structural zero 0; merge 0.0003 |
| toto2-22m/full | PASS | trainable 21,915,584; structural zero 0; merge nan |
| toto2-22m/head | PASS | trainable 1,788,480; structural zero 0; merge nan |
| toto2-22m/lora | PASS | trainable 393,600; structural zero 0; merge 2e-06 |
| toto2-313m/full | PASS | trainable 312,684,608; structural zero 0; merge nan |
| toto2-313m/head | PASS | trainable 5,673,536; structural zero 0; merge nan |
| toto2-313m/lora | PASS | trainable 3,148,800; structural zero 0; merge 9e-07 |
| toto2-4m/full | PASS | trainable 4,144,448; structural zero 0; merge nan |
| toto2-4m/head | PASS | trainable 632,384; structural zero 0; merge nan |
| toto2-4m/lora | PASS | trainable 131,584; structural zero 0; merge 3e-06 |

## C2 overfit 32 windows: 51 pass, 17 head plateau, 2 fail of 70

Evidence: `results/r3/gates/c2/rows/`

| case | status | detail |
|---|---|---|
| long: kairos-23m/full | PASS | H 720 TF; lr 0.00068; steps 2000; TF loss 0.0751→0.0038 (−95%); inference 0.1330→0.0056 (−96%); transfer 1.01 |
| long: kairos-23m/head | plateau (head) | H 720 TF; lr 0.098; steps 2000; TF loss 0.0751→0.0268 (−64%); inference 0.1330→0.0766 (−42%); transfer 0.66 |
| long: kairos-23m/lora | FAIL | H 720 TF; lr 9.6e-05; steps 2000; TF loss 0.0751→0.0211 (−72%); inference 0.1330→0.0399 (−70%); transfer 0.97 |
| long: moirai2-11m/full | FAIL | H 720 TF; lr 0.0027; steps 2000; TF loss 0.0623→0.0014 (−98%); inference 0.1408→0.0406 (−71%); transfer 0.73 |
| long: moirai2-11m/head | plateau (head) | H 720 TF; lr 0.012; steps 2000; TF loss 0.0623→0.0045 (−93%); inference 0.1408→0.0375 (−73%); transfer 0.79 |
| long: moirai2-11m/lora | PASS | H 720 TF; lr 0.00086; steps 2000; TF loss 0.0623→0.0016 (−97%); inference 0.1408→0.0122 (−91%); transfer 0.94 |
| long: timesfm25-200m/full | PASS | H 720 TF; lr 0.0013; steps 2000; TF loss 0.0747→0.0019 (−97%); inference 0.1205→0.0217 (−82%); transfer 0.84 |
| long: timesfm25-200m/head | plateau (head) | H 720 TF; lr 0.0027; steps 2000; TF loss 0.0747→0.0024 (−97%); inference 0.1205→0.0558 (−54%); transfer 0.55 |
| long: timesfm25-200m/lora | PASS | H 720 TF; lr 0.0068; steps 200; TF loss 0.0747→0.0015 (−98%); inference 0.1205→0.0114 (−91%); transfer 0.92 |
| long: tirex2-83m/full | PASS | H 720 TF; lr 0.0054; steps 2000; TF loss 0.0819→0.0031 (−96%); inference 0.1230→0.0034 (−97%); transfer 1.01 |
| long: tirex2-83m/head | plateau (head) | H 720 TF; lr 0.012; steps 2000; TF loss 0.0819→0.0356 (−56%); inference 0.1230→0.0610 (−50%); transfer 0.89 |
| long: tirex2-83m/lora | PASS | H 720 TF; lr 0.0014; steps 2000; TF loss 0.0819→0.0028 (−97%); inference 0.1230→0.0033 (−97%); transfer 1.01 |
| long: toto2-22m/full | PASS | H 720; lr 0.039; steps 1300; TF loss 0.1110→0.0020 (−98%); inference 0.1110→0.0020 (−98%); transfer 1.00 |
| long: toto2-22m/head | plateau (head) | H 720; lr 0.35; steps 2000; TF loss 0.1110→0.0580 (−48%); inference 0.1110→0.0580 (−48%); transfer 1.00 |
| long: toto2-22m/lora | PASS | H 720; lr 0.019; steps 2000; TF loss 0.1110→0.0043 (−96%); inference 0.1110→0.0043 (−96%); transfer 1.00 |
| short: chronos2-120m/full | PASS | H 48; lr 0.0003; steps 2000; TF loss 0.0295→0.0015 (−95%); inference 0.0295→0.0015 (−95%); transfer 1.00 |
| short: chronos2-120m/head | plateau (head) | H 48; lr 0.0054; steps 2000; TF loss 0.0295→0.0099 (−66%); inference 0.0295→0.0099 (−66%); transfer 1.00 |
| short: chronos2-120m/lora | PASS | H 48; lr 0.0003; steps 2000; TF loss 0.0295→0.0021 (−93%); inference 0.0295→0.0021 (−93%); transfer 1.00 |
| short: chronos2-28m/full | PASS | H 48; lr 0.00023; steps 2000; TF loss 0.0312→0.0017 (−94%); inference 0.0312→0.0017 (−94%); transfer 1.00 |
| short: chronos2-28m/head | plateau (head) | H 48; lr 0.0034; steps 2000; TF loss 0.0312→0.0099 (−68%); inference 0.0312→0.0099 (−68%); transfer 1.00 |
| short: chronos2-28m/lora | PASS | H 48; lr 0.0003; steps 2000; TF loss 0.0312→0.0031 (−90%); inference 0.0312→0.0031 (−90%); transfer 1.00 |
| short: chronos3-156m/full | PASS | H 48; lr 4.6e-05; steps 2000; TF loss 0.0285→0.0012 (−96%); inference 0.0285→0.0012 (−96%); transfer 1.00 |
| short: chronos3-156m/head | PASS | H 48; lr 0.00053; steps 2000; TF loss 0.0285→0.0009 (−97%); inference 0.0285→0.0009 (−97%); transfer 1.00 |
| short: chronos3-156m/lora | PASS | H 48; lr 0.00095; steps 400; TF loss 0.0285→0.0005 (−98%); inference 0.0285→0.0005 (−98%); transfer 1.00 |
| short: chronos3-25m/full | PASS | H 48; lr 0.00013; steps 1900; TF loss 0.0301→0.0005 (−98%); inference 0.0301→0.0005 (−98%); transfer 1.00 |
| short: chronos3-25m/head | PASS | H 48; lr 0.0013; steps 2000; TF loss 0.0301→0.0011 (−96%); inference 0.0301→0.0011 (−96%); transfer 1.00 |
| short: chronos3-25m/lora | PASS | H 48; lr 0.0017; steps 500; TF loss 0.0301→0.0005 (−98%); inference 0.0301→0.0005 (−98%); transfer 1.00 |
| short: chronos3-46m/full | PASS | H 48; lr 8.3e-05; steps 1800; TF loss 0.0294→0.0006 (−98%); inference 0.0294→0.0006 (−98%); transfer 1.00 |
| short: chronos3-46m/head | PASS | H 48; lr 0.00075; steps 2000; TF loss 0.0294→0.0010 (−97%); inference 0.0294→0.0010 (−97%); transfer 1.00 |
| short: chronos3-46m/lora | PASS | H 48; lr 0.0017; steps 500; TF loss 0.0294→0.0005 (−98%); inference 0.0294→0.0005 (−98%); transfer 1.00 |
| short: flowstate-r1.1/full | PASS | H 48; lr 0.00075; steps 1000; TF loss 0.0322→0.0006 (−98%); inference 0.0322→0.0006 (−98%); transfer 1.00 |
| short: flowstate-r1.1/head | plateau (head) | H 48; lr 0.019; steps 2000; TF loss 0.0322→0.0069 (−79%); inference 0.0322→0.0069 (−79%); transfer 1.00 |
| short: flowstate-r1.1/lora | PASS | H 48; lr 0.0054; steps 200; TF loss 0.0322→0.0006 (−98%); inference 0.0322→0.0006 (−98%); transfer 1.00 |
| short: kairos-23m/full | PASS | H 48; lr 0.00068; steps 2000; TF loss 0.0331→0.0019 (−94%); inference 0.0331→0.0019 (−94%); transfer 1.00 |
| short: kairos-23m/head | plateau (head) | H 48; lr 0.098; steps 2000; TF loss 0.0331→0.0134 (−59%); inference 0.0331→0.0134 (−59%); transfer 1.00 |
| short: kairos-23m/lora | PASS | H 48; lr 0.0015; steps 2000; TF loss 0.0331→0.0029 (−91%); inference 0.0331→0.0029 (−91%); transfer 1.00 |
| short: moirai2-11m/full | PASS | H 48; lr 0.0027; steps 2000; TF loss 0.0304→0.0011 (−97%); inference 0.0304→0.0011 (−97%); transfer 1.00 |
| short: moirai2-11m/head | plateau (head) | H 48; lr 0.012; steps 2000; TF loss 0.0304→0.0053 (−83%); inference 0.0304→0.0053 (−83%); transfer 1.00 |
| short: moirai2-11m/lora | PASS | H 48; lr 0.00086; steps 500; TF loss 0.0304→0.0006 (−98%); inference 0.0304→0.0006 (−98%); transfer 1.00 |
| short: nbeats/full | PASS | H 48; lr 0.0048; steps 700; TF loss 0.1284→0.0022 (−98%); inference 0.1284→0.0022 (−98%); transfer 1.00 |
| short: timesfm25-200m/full | PASS | H 48; lr 0.0013; steps 2000; TF loss 0.0327→0.0011 (−96%); inference 0.0327→0.0011 (−96%); transfer 1.00 |
| short: timesfm25-200m/head | plateau (head) | H 48; lr 0.0027; steps 2000; TF loss 0.0327→0.0033 (−90%); inference 0.0327→0.0033 (−90%); transfer 1.00 |
| short: timesfm25-200m/lora | PASS | H 48; lr 0.0068; steps 400; TF loss 0.0327→0.0006 (−98%); inference 0.0327→0.0006 (−98%); transfer 1.00 |
| short: timesfm3-331m/full | PASS | H 48; lr 0.0024; steps 2000; TF loss 0.0298→0.0009 (−97%); inference 0.0298→0.0009 (−97%); transfer 1.00 |
| short: timesfm3-331m/head | plateau (head) | H 48; lr 0.019; steps 2000; TF loss 0.0298→0.0089 (−70%); inference 0.0298→0.0089 (−70%); transfer 1.00 |
| short: timesfm3-331m/lora | PASS | H 48; lr 0.0096; steps 500; TF loss 0.0298→0.0005 (−98%); inference 0.0298→0.0005 (−98%); transfer 1.00 |
| short: timestral-123m/full | PASS | H 48; lr 0.0027; steps 1300; TF loss 0.0264→0.0005 (−98%); inference 0.0264→0.0005 (−98%); transfer 1.00 |
| short: timestral-123m/head | PASS | H 48; lr 0.0006; steps 2000; TF loss 0.0264→0.0006 (−98%); inference 0.0264→0.0006 (−98%); transfer 1.00 |
| short: timestral-123m/lora | PASS | H 48; lr 0.00086; steps 200; TF loss 0.0264→0.0005 (−98%); inference 0.0264→0.0005 (−98%); transfer 1.00 |
| short: timestral-209m/full | PASS | H 48; lr 0.0027; steps 2000; TF loss 0.0260→0.0009 (−97%); inference 0.0260→0.0009 (−97%); transfer 1.00 |
| short: timestral-209m/head | PASS | H 48; lr 0.00054; steps 2000; TF loss 0.0260→0.0009 (−97%); inference 0.0260→0.0009 (−97%); transfer 1.00 |
| short: timestral-209m/lora | PASS | H 48; lr 0.00086; steps 200; TF loss 0.0260→0.0004 (−98%); inference 0.0260→0.0004 (−98%); transfer 1.00 |
| short: timestral-28m/full | PASS | H 48; lr 0.0038; steps 2000; TF loss 0.0273→0.0006 (−98%); inference 0.0273→0.0006 (−98%); transfer 1.00 |
| short: timestral-28m/head | plateau (head) | H 48; lr 0.0096; steps 2000; TF loss 0.0273→0.0029 (−89%); inference 0.0273→0.0029 (−89%); transfer 1.00 |
| short: timestral-28m/lora | PASS | H 48; lr 0.011; steps 600; TF loss 0.0273→0.0005 (−98%); inference 0.0273→0.0005 (−98%); transfer 1.00 |
| short: timestral-5m/full | PASS | H 48; lr 0.0086; steps 2000; TF loss 0.0269→0.0009 (−97%); inference 0.0269→0.0009 (−97%); transfer 1.00 |
| short: timestral-5m/head | PASS | H 48; lr 0.015; steps 2000; TF loss 0.0269→0.0020 (−93%); inference 0.0269→0.0020 (−93%); transfer 1.00 |
| short: timestral-5m/lora | PASS | H 48; lr 0.011; steps 1200; TF loss 0.0269→0.0005 (−98%); inference 0.0269→0.0005 (−98%); transfer 1.00 |
| short: tirex2-83m/full | PASS | H 48; lr 0.0054; steps 2000; TF loss 0.0309→0.0026 (−92%); inference 0.0309→0.0026 (−92%); transfer 1.00 |
| short: tirex2-83m/head | plateau (head) | H 48; lr 0.012; steps 2000; TF loss 0.0309→0.0091 (−71%); inference 0.0309→0.0091 (−71%); transfer 1.00 |
| short: tirex2-83m/lora | PASS | H 48; lr 0.0014; steps 2000; TF loss 0.0309→0.0027 (−91%); inference 0.0309→0.0027 (−91%); transfer 1.00 |
| short: toto2-22m/full | PASS | H 48; lr 0.039; steps 2000; TF loss 0.0316→0.0012 (−96%); inference 0.0316→0.0012 (−96%); transfer 1.00 |
| short: toto2-22m/head | plateau (head) | H 48; lr 0.35; steps 2000; TF loss 0.0316→0.0061 (−81%); inference 0.0316→0.0061 (−81%); transfer 1.00 |
| short: toto2-22m/lora | PASS | H 48; lr 0.019; steps 2000; TF loss 0.0316→0.0019 (−94%); inference 0.0316→0.0019 (−94%); transfer 1.00 |
| short: toto2-313m/full | PASS | H 48; lr 0.043; steps 2000; TF loss 0.0295→0.0017 (−94%); inference 0.0295→0.0017 (−94%); transfer 1.00 |
| short: toto2-313m/head | plateau (head) | H 48; lr 0.31; steps 2000; TF loss 0.0295→0.0208 (−30%); inference 0.0295→0.0208 (−30%); transfer 1.00 |
| short: toto2-313m/lora | PASS | H 48; lr 0.0012; steps 2000; TF loss 0.0295→0.0006 (−98%); inference 0.0295→0.0006 (−98%); transfer 1.00 |
| short: toto2-4m/full | PASS | H 48; lr 0.087; steps 2000; TF loss 0.0335→0.0019 (−94%); inference 0.0335→0.0019 (−94%); transfer 1.00 |
| short: toto2-4m/head | plateau (head) | H 48; lr 0.56; steps 2000; TF loss 0.0335→0.0123 (−63%); inference 0.0335→0.0123 (−63%); transfer 1.00 |
| short: toto2-4m/lora | PASS | H 48; lr 0.031; steps 2000; TF loss 0.0335→0.0024 (−93%); inference 0.0335→0.0024 (−93%); transfer 1.00 |

## C3 TF vs inference objective: 8/12 pass

Evidence: `results/r3/gates/c3/rows/`

| case | status | detail |
|---|---|---|
| kairos-23m/full | FAIL | H 720 (single pass 128); 21 checkpoints; Spearman 0.43, Pearson 0.80; lr 0.00017 |
| kairos-23m/head | PASS | H 720 (single pass 128); 21 checkpoints; Spearman 0.81, Pearson 0.94; lr 0.0024 |
| kairos-23m/lora | FAIL | H 720 (single pass 128); 21 checkpoints; Spearman 0.68, Pearson 0.92; lr 0.00038 |
| moirai2-11m/full | PASS | H 720 (single pass 64); 21 checkpoints; Spearman 0.90, Pearson 0.94; lr 6.7e-05 |
| moirai2-11m/head | PASS | H 720 (single pass 64); 21 checkpoints; Spearman 0.80, Pearson 0.88; lr 0.0003 |
| moirai2-11m/lora | PASS | H 720 (single pass 64); 21 checkpoints; Spearman 0.90, Pearson 0.85; lr 0.00021 |
| timesfm25-200m/full | PASS | H 720 (single pass 128); 21 checkpoints; Spearman 0.95, Pearson 0.91; lr 3.4e-05 |
| timesfm25-200m/head | FAIL | H 720 (single pass 128); 21 checkpoints; Spearman -0.77, Pearson -0.72; lr 6.7e-05 |
| timesfm25-200m/lora | PASS | H 720 (single pass 128); 21 checkpoints; Spearman 0.94, Pearson 0.92; lr 0.00017 |
| tirex2-83m/full | PASS | H 720 (single pass 320); 21 checkpoints; Spearman 0.90, Pearson 0.91; lr 0.00014 |
| tirex2-83m/head | PASS | H 720 (single pass 320); 21 checkpoints; Spearman 0.94, Pearson 0.97; lr 0.0003 |
| tirex2-83m/lora | FAIL | H 720 (single pass 320); 21 checkpoints; Spearman 0.25, Pearson 0.45; lr 0.00034 |

## C5 determinism: 55/55 pass

Evidence: `results/r3/gates/c5/rows/`

| case | status | detail |
|---|---|---|
| chronos2-120m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 4.9e-03 |
| chronos2-120m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 8.3e-02 |
| chronos2-120m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.6e-02 |
| chronos2-28m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 6.4e-02 |
| chronos2-28m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 8.1e-02 |
| chronos2-28m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.3e-01 |
| chronos3-156m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 8.8e-03 |
| chronos3-156m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 3.1e-02 |
| chronos3-156m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 7.4e-03 |
| chronos3-25m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 5.2e-02 |
| chronos3-25m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 5.8e-02 |
| chronos3-25m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 6.1e-02 |
| chronos3-46m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 3.3e-02 |
| chronos3-46m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 3.4e-02 |
| chronos3-46m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 8.5e-03 |
| flowstate-r1.1/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.2e-01 |
| flowstate-r1.1/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 6.7e-02 |
| flowstate-r1.1/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.6e-02 |
| kairos-23m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.3e-01 |
| kairos-23m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 3.6e-03 |
| kairos-23m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 6.5e-02 |
| moirai2-11m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 8.0e-02 |
| moirai2-11m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.0e-03 |
| moirai2-11m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.8e-02 |
| nbeats/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.1e-01 |
| timesfm25-200m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 4.6e-03 |
| timesfm25-200m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.1e-02 |
| timesfm25-200m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 4.5e-02 |
| timesfm3-331m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.8e-01 |
| timesfm3-331m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 9.9e-02 |
| timesfm3-331m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.8e-02 |
| timestral-123m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.4e-02 |
| timestral-123m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.0e-02 |
| timestral-123m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.1e-02 |
| timestral-209m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 5.1e-03 |
| timestral-209m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 4.8e-03 |
| timestral-209m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.1e-03 |
| timestral-28m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.6e-02 |
| timestral-28m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.6e-02 |
| timestral-28m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 5.7e-02 |
| timestral-5m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.3e-03 |
| timestral-5m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.1e-03 |
| timestral-5m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.0e-01 |
| tirex2-83m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.0e-01 |
| tirex2-83m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 4.4e-02 |
| tirex2-83m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 6.1e-03 |
| toto2-22m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 1.4e-01 |
| toto2-22m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 4.1e-03 |
| toto2-22m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.5e-01 |
| toto2-313m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 4.2e-02 |
| toto2-313m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 4.9e-03 |
| toto2-313m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 2.7e-02 |
| toto2-4m/full | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 6.7e-02 |
| toto2-4m/head | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 7.4e-03 |
| toto2-4m/lora | PASS | seed0 vs seed0 Δ MASE 0.0e+00 (val history identical); seed0 vs seed1 Δ MASE 6.1e-02 |

## C6 LR sanity (val loss vs LR): 34/55 interior or flat, 21 at the edge of the sweep; post-hoc: 3-point grid regret median 0.00%, max 0.98%, <0.5% in 54/55

Evidence: `results/r3/gates/c6/rows/`

| case | status | detail |
|---|---|---|
| chronos2-120m/full | EDGE | best ×0.0625; grid regret 0.11% (best gain over ZS 1.44%); ZS val 0.0340; ×0.0625: 0.0335; ×0.25: 0.0336; ×1: 0.0336; ×4: 0.0349; ×16: 0.0386 |
| chronos2-120m/head | EDGE | best ×0.0625; grid regret 0.15% (best gain over ZS 0.97%); ZS val 0.0340; ×0.0625: 0.0337; ×0.25: 0.0337; ×1: 0.0343; ×4: 0.0350; ×16: 0.0381 |
| chronos2-120m/lora | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS 1.69%); ZS val 0.0340; ×0.0625: 0.0336; ×0.25: 0.0335; ×1: 0.0334; ×4: 0.0335; ×16: 0.0345 |
| chronos2-28m/full | EDGE | best ×0.0625; grid regret 0.15% (best gain over ZS 0.82%); ZS val 0.0353; ×0.0625: 0.0351; ×0.25: 0.0351; ×1: 0.0351; ×4: 0.0361; ×16: 0.0391 |
| chronos2-28m/head | EDGE | best ×0.0625; grid regret 0.40% (best gain over ZS 0.82%); ZS val 0.0353; ×0.0625: 0.0351; ×0.25: 0.0352; ×1: 0.0356; ×4: 0.0370; ×16: 0.0393 |
| chronos2-28m/lora | EDGE | best ×0.0625; grid regret 0.19% (best gain over ZS 0.85%); ZS val 0.0353; ×0.0625: 0.0350; ×0.25: 0.0351; ×1: 0.0351; ×4: 0.0351; ×16: 0.0361 |
| chronos3-156m/full | EDGE | best ×0.0625; grid regret 0.36% (best gain over ZS 1.80%); ZS val 0.0326; ×0.0625: 0.0320; ×0.25: 0.0321; ×1: 0.0323; ×4: 0.0332; ×16: 0.0342 |
| chronos3-156m/head | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 0.19%); ZS val 0.0326; ×0.0625: 0.0326; ×0.25: 0.0325; ×1: 0.0326; ×4: 0.0327; ×16: 0.0332 |
| chronos3-156m/lora | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 1.89%); ZS val 0.0326; ×0.0625: 0.0323; ×0.25: 0.0320; ×1: 0.0321; ×4: 0.0321; ×16: 0.0329 |
| chronos3-25m/full | EDGE | best ×0.0625; grid regret 0.07% (best gain over ZS 2.05%); ZS val 0.0348; ×0.0625: 0.0340; ×0.25: 0.0341; ×1: 0.0343; ×4: 0.0347; ×16: 0.0355 |
| chronos3-25m/head | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 0.45%); ZS val 0.0348; ×0.0625: 0.0347; ×0.25: 0.0346; ×1: 0.0347; ×4: 0.0352; ×16: 0.0364 |
| chronos3-25m/lora | EDGE | best ×16; grid regret 0.09% (best gain over ZS 2.27%); ZS val 0.0348; ×0.0625: 0.0343; ×0.25: 0.0340; ×1: 0.0341; ×4: 0.0342; ×16: 0.0340 |
| chronos3-46m/full | EDGE | best ×0.0625; grid regret 0.25% (best gain over ZS 1.03%); ZS val 0.0336; ×0.0625: 0.0333; ×0.25: 0.0333; ×1: 0.0335; ×4: 0.0340; ×16: 0.0351 |
| chronos3-46m/head | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 0.86%); ZS val 0.0336; ×0.0625: 0.0336; ×0.25: 0.0333; ×1: 0.0334; ×4: 0.0336; ×16: 0.0340 |
| chronos3-46m/lora | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 1.31%); ZS val 0.0336; ×0.0625: 0.0335; ×0.25: 0.0332; ×1: 0.0333; ×4: 0.0333; ×16: 0.0336 |
| flowstate-r1.1/full | EDGE | best ×0.0625; grid regret 0.98% (best gain over ZS -0.03%); ZS val 0.0326; ×0.0625: 0.0326; ×0.25: 0.0330; ×1: 0.0335; ×4: 0.0340; ×16: 0.0366 |
| flowstate-r1.1/head | EDGE | best ×0.0625; grid regret 0.30% (best gain over ZS 0.12%); ZS val 0.0326; ×0.0625: 0.0326; ×0.25: 0.0327; ×1: 0.0330; ×4: 0.0343; ×16: 0.0385 |
| flowstate-r1.1/lora | EDGE | best ×0.0625; grid regret 0.02% (best gain over ZS 0.10%); ZS val 0.0326; ×0.0625: 0.0326; ×0.25: 0.0326; ×1: 0.0327; ×4: 0.0333; ×16: 0.0339 |
| kairos-23m/full | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS 5.77%); ZS val 0.0394; ×0.0625: 0.0375; ×0.25: 0.0374; ×1: 0.0371; ×4: 0.0380; ×16: 0.0465 DIV |
| kairos-23m/head | EDGE | best ×0.0625; grid regret 0.03% (best gain over ZS 2.17%); ZS val 0.0394; ×0.0625: 0.0385; ×0.25: 0.0386; ×1: 0.0397; ×4: 0.0411; ×16: 0.0455 |
| kairos-23m/lora | PASS (U) | best ×4; grid regret 0.00% (best gain over ZS 5.46%); ZS val 0.0394; ×0.0625: 0.0382; ×0.25: 0.0375; ×1: 0.0373; ×4: 0.0372; ×16: 0.0382 |
| moirai2-11m/full | EDGE | best ×0.0625; grid regret 0.02% (best gain over ZS 0.57%); ZS val 0.0345; ×0.0625: 0.0343; ×0.25: 0.0343; ×1: 0.0348; ×4: 0.0368; ×16: 0.0427 |
| moirai2-11m/head | EDGE | best ×0.0625; grid regret 0.12% (best gain over ZS 0.43%); ZS val 0.0345; ×0.0625: 0.0343; ×0.25: 0.0344; ×1: 0.0349; ×4: 0.0373; ×16: 0.0442 |
| moirai2-11m/lora | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS 0.70%); ZS val 0.0345; ×0.0625: 0.0342; ×0.25: 0.0343; ×1: 0.0342; ×4: 0.0343; ×16: 0.0357 |
| nbeats/full | PASS (U) | best ×4; grid regret 0.00% (best gain over ZS 72.75%); ZS val 0.1854; ×0.0625: 0.0649; ×0.25: 0.0555; ×1: 0.0538; ×4: 0.0505; ×16: 0.0561 |
| timesfm25-200m/full | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 1.44%); ZS val 0.0343; ×0.0625: 0.0339; ×0.25: 0.0338; ×1: 0.0348; ×4: 0.0382; ×16: 0.0432 |
| timesfm25-200m/head | EDGE | best ×0.0625; grid regret 0.23% (best gain over ZS 0.42%); ZS val 0.0343; ×0.0625: 0.0342; ×0.25: 0.0343; ×1: 0.0349; ×4: 0.0373; ×16: 0.0468 |
| timesfm25-200m/lora | PASS (U) | best ×4; grid regret 0.00% (best gain over ZS 1.91%); ZS val 0.0343; ×0.0625: 0.0338; ×0.25: 0.0337; ×1: 0.0337; ×4: 0.0337; ×16: 0.0346 |
| timesfm3-331m/full | EDGE | best ×0.0625; grid regret 0.16% (best gain over ZS 0.35%); ZS val 0.0334; ×0.0625: 0.0332; ×0.25: 0.0333; ×1: 0.0336; ×4: 0.0346; ×16: 0.0403 |
| timesfm3-331m/head | EDGE | best ×0.0625; grid regret 0.26% (best gain over ZS 0.01%); ZS val 0.0334; ×0.0625: 0.0334; ×0.25: 0.0334; ×1: 0.0338; ×4: 0.0355; ×16: 0.0423 |
| timesfm3-331m/lora | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS 0.65%); ZS val 0.0334; ×0.0625: 0.0332; ×0.25: 0.0331; ×1: 0.0331; ×4: 0.0332; ×16: 0.0337 |
| timestral-123m/full | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS 2.01%); ZS val 0.0297; ×0.0625: 0.0294; ×0.25: 0.0293; ×1: 0.0291; ×4: 0.0304; ×16: 0.0330 |
| timestral-123m/head | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 0.06%); ZS val 0.0297; ×0.0625: 0.0297; ×0.25: 0.0297; ×1: 0.0297; ×4: 0.0298; ×16: 0.0313 |
| timestral-123m/lora | PASS (U) | best ×4; grid regret 0.00% (best gain over ZS 2.85%); ZS val 0.0297; ×0.0625: 0.0293; ×0.25: 0.0292; ×1: 0.0293; ×4: 0.0288; ×16: 0.0297 |
| timestral-209m/full | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS 1.22%); ZS val 0.0294; ×0.0625: 0.0293; ×0.25: 0.0292; ×1: 0.0290; ×4: 0.0303; ×16: 0.0331 |
| timestral-209m/head | EDGE | best ×0.0625; grid regret 0.18% (best gain over ZS -0.14%); ZS val 0.0294; ×0.0625: 0.0294; ×0.25: 0.0295; ×1: 0.0295; ×4: 0.0297; ×16: 0.0311 |
| timestral-209m/lora | PASS (U) | best ×4; grid regret 0.00% (best gain over ZS 2.17%); ZS val 0.0294; ×0.0625: 0.0292; ×0.25: 0.0292; ×1: 0.0292; ×4: 0.0288; ×16: 0.0297 |
| timestral-28m/full | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS 1.50%); ZS val 0.0301; ×0.0625: 0.0298; ×0.25: 0.0297; ×1: 0.0297; ×4: 0.0309; ×16: 0.0340 |
| timestral-28m/head | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS -0.02%); ZS val 0.0301; ×0.0625: 0.0301; ×0.25: 0.0301; ×1: 0.0301; ×4: 0.0306; ×16: 0.0328 |
| timestral-28m/lora | PASS (U) | best ×4; grid regret 0.00% (best gain over ZS 2.02%); ZS val 0.0301; ×0.0625: 0.0299; ×0.25: 0.0295; ×1: 0.0297; ×4: 0.0295; ×16: 0.0305 |
| timestral-5m/full | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS 2.78%); ZS val 0.0326; ×0.0625: 0.0317; ×0.25: 0.0318; ×1: 0.0317; ×4: 0.0327; ×16: 0.0358 |
| timestral-5m/head | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 0.36%); ZS val 0.0326; ×0.0625: 0.0325; ×0.25: 0.0325; ×1: 0.0325; ×4: 0.0329; ×16: 0.0345 |
| timestral-5m/lora | PASS (U) | best ×4; grid regret 0.00% (best gain over ZS 3.56%); ZS val 0.0326; ×0.0625: 0.0322; ×0.25: 0.0316; ×1: 0.0317; ×4: 0.0314; ×16: 0.0317 |
| tirex2-83m/full | EDGE | best ×0.0625; grid regret 0.31% (best gain over ZS 0.74%); ZS val 0.0341; ×0.0625: 0.0338; ×0.25: 0.0339; ×1: 0.0344; ×4: 0.0372; ×16: 0.0424 |
| tirex2-83m/head | EDGE | best ×0.0625; grid regret 0.06% (best gain over ZS 0.83%); ZS val 0.0341; ×0.0625: 0.0338; ×0.25: 0.0338; ×1: 0.0338; ×4: 0.0341; ×16: 0.0360 |
| tirex2-83m/lora | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 0.50%); ZS val 0.0341; ×0.0625: 0.0339; ×0.25: 0.0339; ×1: 0.0339; ×4: 0.0339; ×16: 0.0347 |
| toto2-22m/full | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 1.46%); ZS val 0.0362; ×0.0625: 0.0358; ×0.25: 0.0357; ×1: 0.0357; ×4: 0.0357; ×16: 0.0375 |
| toto2-22m/head | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 0.95%); ZS val 0.0362; ×0.0625: 0.0359; ×0.25: 0.0359; ×1: 0.0360; ×4: 0.0371; ×16: 0.0396 |
| toto2-22m/lora | PASS (U) | best ×4; grid regret 0.00% (best gain over ZS 2.45%); ZS val 0.0362; ×0.0625: 0.0358; ×0.25: 0.0355; ×1: 0.0357; ×4: 0.0353; ×16: 0.0365 |
| toto2-313m/full | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 1.57%); ZS val 0.0343; ×0.0625: 0.0339; ×0.25: 0.0337; ×1: 0.0339; ×4: 0.0346; ×16: 0.0370 |
| toto2-313m/head | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 0.93%); ZS val 0.0343; ×0.0625: 0.0340; ×0.25: 0.0340; ×1: 0.0340; ×4: 0.0347; ×16: 0.0372 |
| toto2-313m/lora | PASS (U) | best ×4; grid regret 0.00% (best gain over ZS 2.08%); ZS val 0.0343; ×0.0625: 0.0338; ×0.25: 0.0336; ×1: 0.0337; ×4: 0.0336; ×16: 0.0353 |
| toto2-4m/full | PASS (U) | best ×1; grid regret 0.00% (best gain over ZS 4.71%); ZS val 0.0388; ×0.0625: 0.0376; ×0.25: 0.0371; ×1: 0.0370; ×4: 0.0377; ×16: 0.0397 |
| toto2-4m/head | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 1.89%); ZS val 0.0388; ×0.0625: 0.0382; ×0.25: 0.0381; ×1: 0.0385; ×4: 0.0405; ×16: 0.0431 |
| toto2-4m/lora | PASS (U) | best ×0.25; grid regret 0.00% (best gain over ZS 4.84%); ZS val 0.0388; ×0.0625: 0.0376; ×0.25: 0.0369; ×1: 0.0370; ×4: 0.0369; ×16: 0.0382 |
