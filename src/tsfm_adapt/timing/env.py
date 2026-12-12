"""Environment snapshot attached to every timing row, and shared-GPU detection."""

from __future__ import annotations

import os
import platform
import socket
import subprocess

import torch


def _smi(*args: str) -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", *args], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gpu_uuid(device: torch.device) -> str:
    if device.type != "cuda":
        return ""
    u = str(torch.cuda.get_device_properties(device).uuid)
    return u if u.startswith("GPU-") else f"GPU-{u}"


def other_processes(device: torch.device) -> list[str]:
    """Compute processes on our GPU that are not this process (pid:MiB)."""
    if device.type != "cuda":
        return []
    uuid, me = gpu_uuid(device), os.getpid()
    out = []
    for line in _smi("--query-compute-apps=gpu_uuid,pid,used_memory",
                     "--format=csv,noheader,nounits").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[0] == uuid and int(parts[1]) != me:
            out.append(f"{parts[1]}:{parts[2]}")
    return out


def gpu_index(device: torch.device) -> str:
    """Physical index of our GPU as nvidia-smi numbers it."""
    if device.type != "cuda":
        return "cpu"
    uuid = gpu_uuid(device)
    for line in _smi("--query-gpu=index,uuid", "--format=csv,noheader").splitlines():
        idx, u = [p.strip() for p in line.split(",")]
        if u == uuid:
            return idx
    return "?"


def snapshot(device: torch.device, num_workers: int) -> dict:
    """Static environment fields for a timing row."""
    driver = _smi("--query-gpu=driver_version", "--format=csv,noheader").splitlines()
    return {
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "gpu_index": gpu_index(device),
        "gpu_uuid": gpu_uuid(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "driver": driver[0] if driver else "",
        "cuda": torch.version.cuda or "",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "num_workers": num_workers,
        "cpu_threads": torch.get_num_threads(),
    }


class SharingMonitor:
    """Records other processes on the GPU at the start and end of a measurement."""

    def __init__(self, device: torch.device):
        self.device = device
        self.before: list[str] = []

    def __enter__(self) -> "SharingMonitor":
        self.before = other_processes(self.device)
        return self

    def __exit__(self, *exc) -> None:
        self.after = other_processes(self.device)

    def fields(self) -> dict:
        procs = sorted(set(self.before) | set(self.after))
        return {"gpu_shared": bool(procs), "gpu_other_procs": ";".join(procs)}
