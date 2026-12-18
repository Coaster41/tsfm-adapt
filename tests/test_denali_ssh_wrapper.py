"""The forced command behind the monitor's denali-submit SSH key: Coen's one-line commands pass, nothing else."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "denali" / "ssh_forced_command.sh"
J = "/extra/datalab_scratch0/ctadler/tsfm-adapt/jobs"
SBATCH = ("TSFM_CLUSTER=denali TSFM_SUBMISSION=dn-gates-x TSFM_RELEASE=abc TSFM_PACK=1 CUBLAS_WORKSPACE_CONFIG=:32768:2 "
          "sbatch --parsable --job-name=tsfm-dn-gates-x --partition=spot.p --qos=normal --account=denali_datalab.a "
          "'--exclude=denali-[11-16]' --gres=gpu:1 --cpus-per-task=16 --mem=150G --requeue --chdir=/tmp "
          f"--time=02:00:00 --array=1-2%2 --output={J}/dn-gates-x/logs/%A_%a.out --open-mode=append "
          f"/extra/datalab_scratch0/ctadler/tsfm-adapt/releases/{'a1' * 20}/scripts/slurm/denali_gates.sbatch "
          f"| tee -a {J}/dn-gates-x/jobids.txt")


def _run(cmd: str, tmp_path) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "SSH_ORIGINAL_COMMAND": cmd, "TSFM_SSH_DRY_RUN": "1",
           "TSFM_SSH_LOG": str(tmp_path / "log")}
    return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)


@pytest.mark.parametrize("cmd", [
    SBATCH,
    "squeue --me -o '%i %T %M %R'",
    "sacct -j 214366,214360_1 -o JobID,State,ExitCode,MaxRSS,NodeList,Elapsed",
    "sacct -X -S now-1hour -o JobID,JobName%30,State,ExitCode,NodeList",
    "scancel 214401",
    "squeue",
])
def test_allowed(cmd, tmp_path):
    r = _run(cmd, tmp_path)
    assert r.returncode == 0 and r.stdout.strip() == f"ALLOW {cmd}"
    assert "ALLOW" in (tmp_path / "log").read_text()


@pytest.mark.parametrize("cmd", [
    "", "bash", "python -c 1", "ls ~", "cat ~/.ssh/authorized_keys",
    "squeue; rm -rf ~", "squeue && id", "squeue | sh", "squeue > /tmp/x", "squeue $(id)", "squeue `id`",
    "squeue\nid", "scancel *", "scancel 1 & id", r"squeue \; id",
    SBATCH + "; id", SBATCH.replace(f"{J}/dn-gates-x/jobids.txt", "/tmp/jobids.txt"),
    SBATCH.replace("| tee -a", "| sh -c"), SBATCH.split(" | ")[0], "X=$(id) " + SBATCH,
    SBATCH.replace("dn-gates-x/jobids.txt", "../../x/jobids.txt"),
    "srun --pty bash", "sbatch --wrap=id | tee -a " + J + "/x/jobids.txt; id",
    SBATCH.replace("sbatch --parsable", "sbatch --wrap=id --parsable"),
    SBATCH.replace("a1" * 20, "a1" * 19), SBATCH.replace("/extra/datalab_scratch0/ctadler/tsfm-adapt/releases", "/tmp/releases"),
    SBATCH.replace("denali_gates.sbatch", "x.sh"),
])
def test_refused(cmd, tmp_path):
    r = _run(cmd, tmp_path)
    assert r.returncode == 1 and "refused" in r.stderr and "ALLOW" not in r.stdout
    assert "DENY" in (tmp_path / "log").read_text()


def test_runs_with_system_profile_not_user_rc(tmp_path):
    """12-18: the forced command's shell had no Slurm on PATH. It now loads /etc/profile (never ~/.bashrc)."""
    src = SCRIPT.read_text()
    assert ". /etc/profile" in src and "module load slurm" in src and "/pkg/slurm/" in src
    code = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
    assert not any(".bashrc" in ln or ".bash_profile" in ln or "conda" in ln for ln in code)
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "squeue").write_text("#!/bin/bash\necho \"stub squeue $*\"\n")
    (stub / "squeue").chmod(0o755)
    env = {"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(tmp_path), "SSH_ORIGINAL_COMMAND": "squeue --me",
           "TSFM_SSH_LOG": str(tmp_path / "log")}
    r = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "stub squeue --me" in r.stdout


@pytest.mark.parametrize("cmd,current,allowed", [
    ("scontrol update JobId=214873 ArrayTaskThrottle=8", 16, True),     # lower: allowed (Coen 12-18)
    ("scontrol update JobId=214873 ArrayTaskThrottle=16", 16, False),   # same: not a lowering
    ("scontrol update JobId=214873 ArrayTaskThrottle=32", 16, False),   # raise: needs Coen's manual OK
    ("scontrol update JobId=214873 ArrayTaskThrottle=0", 16, False),    # 0 = unlimited in Slurm
    ("scontrol update JobId=214873 ArrayTaskThrottle=08", 16, True),    # leading zero is decimal 8, not octal
    ("scontrol update JobId=214873 ArrayTaskThrottle=8", None, False),  # current unknown: refuse
    ("scontrol update JobId=214873 TimeLimit=99:00:00", 16, False),     # any other scontrol: refused
    ("scontrol update JobId=214873 ArrayTaskThrottle=8; scancel 1", 16, False),
])
def test_throttle_lower_only(cmd, current, allowed, tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    out = f"JobId=214873 ArrayJobId=214873 ArrayTaskThrottle={current} JobName=x" if current is not None else ""
    (fake / "scontrol").write_text(f"#!/bin/bash\necho '{out}'\n")
    (fake / "scontrol").chmod(0o755)
    env = {"PATH": f"{fake}:{os.environ['PATH']}", "HOME": str(tmp_path), "SSH_ORIGINAL_COMMAND": cmd,
           "TSFM_SSH_DRY_RUN": "1", "TSFM_SSH_LOG": str(tmp_path / "log")}
    p = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    assert (p.returncode == 0 and p.stdout.startswith("ALLOW")) == allowed, (p.stdout, p.stderr)
    assert ("ALLOW" if allowed else "DENY") in (tmp_path / "log").read_text()
