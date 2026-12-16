"""A6: time writing a bf16 full-FT weight delta of the largest model (timesfm3-331m) to
local /scratch and to the datalab NAS (NFS). Each write = torch.save + fsync; 3 repeats;
files deleted afterwards. CPU only. Output: results/r3/storage_io.json."""

import json
import os
import statistics
import time
from pathlib import Path

import torch

from tsfm_adapt.models import load_adapter
from tsfm_adapt.settings import get_settings

TARGETS = {"scratch_local": get_settings().local_scratch / "io_test", "nas_datalab": get_settings().nas.root / "io_test"}
REPEATS = 3


def main():
    a = load_adapter("timesfm3-331m", torch.device("cpu"))
    torch.manual_seed(0)
    # a realistic delta: same shapes, bf16, small random values (incompressible like real deltas)
    delta = {n: (torch.randn_like(p, dtype=torch.float32) * 1e-4).to(torch.bfloat16)
             for n, p in a.module.named_parameters()}
    nbytes = sum(t.numel() * t.element_size() for t in delta.values())
    out = {"model": "timesfm3-331m", "n_params": sum(t.numel() for t in delta.values()), "bytes": nbytes, "targets": {}}
    for name, d in TARGETS.items():
        d.mkdir(parents=True, exist_ok=True)  # exist_ok: a prior aborted run may leave it
        times, read_times = [], []
        for r in range(REPEATS):
            f = d / f"delta_{r}.pt"
            t0 = time.perf_counter()
            with open(f, "wb") as fh:
                torch.save(delta, fh)
                fh.flush()
                os.fsync(fh.fileno())
            times.append(time.perf_counter() - t0)
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # drop page cache before the read
            os.close(fd)
            t0 = time.perf_counter()
            torch.load(f)
            read_times.append(time.perf_counter() - t0)
        for r in range(REPEATS):
            (d / f"delta_{r}.pt").unlink()
        d.rmdir()
        out["targets"][name] = {"path": str(d), "write_s": times, "write_s_median": statistics.median(times),
                                "write_MBps_median": nbytes / 1e6 / statistics.median(times),
                                "read_s": read_times, "read_s_median": statistics.median(read_times)}
        print(name, out["targets"][name], flush=True)
    Path("results/r3").mkdir(parents=True, exist_ok=True)
    Path("results/r3/storage_io.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
