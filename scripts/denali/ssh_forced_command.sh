#!/bin/bash
# Forced command for the tsfm monitor's SSH key on denali-submit (installed via authorized_keys `command=`).
# Allows exactly what Coen runs by hand there, one line at a time:
#   squeue ... | sacct ... | scancel <ids>
#   [VAR=value ...] sbatch ... $NAS_ROOT/releases/<sha>/scripts/slurm/<name>.sbatch | tee -a $NAS_ROOT/jobs/<submission>/jobids.txt
# Everything else is refused. No shell metacharacters ($ ` ; & < > ( ) newline, or | outside the tee) and no
# globbing, so a stolen key can only queue/inspect/cancel Slurm jobs. Every request is logged.
# TSFM_SSH_DRY_RUN=1 (tests): print the decision instead of running.
set -u
NAS_JOBS=/extra/datalab_scratch0/ctadler/tsfm-adapt/jobs
REL=/extra/datalab_scratch0/ctadler/tsfm-adapt/releases
LOG=${TSFM_SSH_LOG:-$HOME/.tsfm-denali-ssh.log}
cmd=${SSH_ORIGINAL_COMMAND:-}

safe="[][A-Za-z0-9_=,.%:/@'+ -]"  # ']' first and '[' inside: no backslash in the class
ok=0
if [[ $cmd =~ ^(squeue|sacct|scancel)(\ $safe*)?$ ]]; then
  ok=1
elif [[ $cmd =~ ^([A-Z_][A-Z0-9_]*=$safe*\ )*sbatch\ $safe+\ ${REL//./\\.}/[0-9a-f]{40}/scripts/slurm/[a-z0-9_]+\.sbatch\ \|\ tee\ -a\ ${NAS_JOBS//./\\.}/[A-Za-z0-9._-]+/jobids\.txt$ ]] \
     && [[ $cmd != *--wrap* ]]; then
  ok=1  # sbatch runs only a release script (immutable, published from a commit), never --wrap
fi
printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$([[ $ok == 1 ]] && echo ALLOW || echo DENY)" "$cmd" >> "$LOG" 2>/dev/null || true
if [[ $ok != 1 ]]; then
  echo "refused: only squeue/sacct/scancel and 'VAR=... sbatch ... | tee -a $NAS_JOBS/<sub>/jobids.txt' are allowed" >&2
  exit 1
fi
if [[ ${TSFM_SSH_DRY_RUN:-0} == 1 ]]; then
  echo "ALLOW $cmd"
  exit 0
fi
# Non-login shell: no Slurm on PATH (12-18 test: "squeue: command not found"). Load the system profile only,
# not ~/.bash_profile / ~/.bashrc (conda init would start Python on the login node), plus common Slurm paths.
# On denali-submit Slurm comes from environment modules (~/.bashrc: `module load slurm` -> /pkg/slurm/<ver>/bin,
# 26.05.1 on 12-18). Do just that: no ~/.bashrc (conda would start Python on the login node).
p0=$PATH
set +u  # /etc/profile and the modules init read unset variables
. /etc/profile >/dev/null 2>&1 || true
if [[ -f /opt/Modules/init/bash ]]; then
  . /opt/Modules/init/bash >/dev/null 2>&1 && module load slurm >/dev/null 2>&1 || true
fi
newest=$(ls -d /pkg/slurm/*/bin 2>/dev/null | sort -V | tail -1)  # fallback if the module is missing
export PATH="$p0:$PATH${newest:+:$newest}:/usr/local/bin"
exec bash -o noglob -c "$cmd"
