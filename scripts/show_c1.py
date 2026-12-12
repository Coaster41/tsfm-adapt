import glob, sys
import pandas as pd
df = pd.concat([pd.read_parquet(f) for f in glob.glob(sys.argv[1] + "/rows/*.parquet")]).sort_values("task_id")
for _, r in df.iterrows():
    if r.get("status") != "ok":
        print(r.task_id, r.status[:200]); continue
    print(f"{r.task_id:32s} pass={r['pass']} tensors={r.n_trainable_tensors} zero={r.n_zero_grad} merge={r.lora_merge_rel_diff:.2g} k={r.lora_base_forward_scales}")
    for c in ["expected_zero_grad", "unexpected_zero_grad", "structural_but_nonzero", "nonfinite_grad", "frozen_changed",
              "buffers_changed", "trainable_not_moved", "head_violation"]:
        v = r.get(c)
        if isinstance(v, str) and v:
            print(f"    {c}: {v[:250]}")
