from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric(frame: pd.DataFrame, metric: str, ylabel: str, output_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for (op, dtype), group in frame.groupby(["op", "dtype"], sort=True):
        pivot = group.pivot_table(index="shape", columns="backend", values=metric, aggfunc="median")
        pivot = pivot.reindex(sorted(pivot.index, key=lambda value: tuple(int(x) for x in value.split("x"))))
        ax = pivot.plot(marker="o", figsize=(9, 5))
        ax.set_title(f"{op} {dtype} {ylabel}")
        ax.set_xlabel("shape")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.figure.autofmt_xdate(rotation=30, ha="right")
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{op}_{dtype}_{metric}.png"
        ax.figure.tight_layout()
        ax.figure.savefig(path, dpi=160)
        plt.close(ax.figure)
        paths.append(path)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot benchmark CSV output.")
    parser.add_argument("--input", type=Path, default=Path("bench/results/bench.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("bench/results/plots"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input)
    paths = []
    paths.extend(plot_metric(frame, "dram_peak_pct", "DRAM peak percent", args.output_dir))
    paths.extend(plot_metric(frame, "speedup_vs_eager", "speedup vs eager", args.output_dir))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
