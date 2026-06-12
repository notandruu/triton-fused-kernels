from __future__ import annotations

import shutil
import subprocess
import sys


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=False, text=True, capture_output=True)


def main() -> None:
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("nvidia-smi is required on the profiling host")
    if shutil.which("ncu") is None:
        raise RuntimeError("ncu is required on the profiling host")

    smi = run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    if smi.returncode != 0:
        raise RuntimeError(smi.stderr.strip())
    print(smi.stdout.strip())

    command = [
        "ncu",
        "--target-processes",
        "all",
        "--section",
        "SpeedOfLight",
        "--section",
        "Occupancy",
        sys.executable,
        "scripts/ncu_smoke.py",
    ]
    result = run(command)
    combined = result.stdout + result.stderr
    if "ERR_NVGPUCTRPERM" in combined:
        raise RuntimeError(
            "Nsight Compute cannot read GPU performance counters. Enable profiling "
            "permissions with NVreg_RestrictProfilingToAdminUsers=0 or use an instance "
            "provider that grants hardware counter access."
        )
    if result.returncode != 0:
        raise RuntimeError(combined.strip())
    print(combined)


if __name__ == "__main__":
    main()
