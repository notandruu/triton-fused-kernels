from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


SECTIONS = [
    "SpeedOfLight",
    "Occupancy",
    "MemoryWorkloadAnalysis",
    "SchedulerStats",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile one fused-kernel target with Nsight Compute.")
    parser.add_argument("--op", choices=["rmsnorm", "softmax"], required=True)
    parser.add_argument("--backend", choices=["triton", "inductor", "cuda_cpp"], required=True)
    parser.add_argument("--shape", required=True)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=Path("profiles/results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.op}_{args.backend}_{args.dtype}_{args.shape.replace('x', '_')}"
    export_path = args.output_dir / stem

    command = [
        "ncu",
        "--target-processes",
        "all",
        "--force-overwrite",
        "--export",
        str(export_path),
    ]
    for section in SECTIONS:
        command.extend(["--section", section])
    command.extend(
        [
            sys.executable,
            "-m",
            "profiles.profile_target",
            "--op",
            args.op,
            "--backend",
            args.backend,
            "--shape",
            args.shape,
            "--dtype",
            args.dtype,
            "--iters",
            str(args.iters),
        ]
    )

    print(" ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
