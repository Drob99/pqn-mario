"""Plot the post hoc staged lambda schedule against fixed lambda during training.

Run: python scripts/plot_staged_lambda_vs_fixed.py
The report's Figure 3a plots final S against fixed lambda values; this separate
exploratory figure shows the actual lambda trajectory and training curves.
"""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/exploratory/staged-lambda-vs-fixed-training"
TOTAL = 5_000_000
WINDOW = 100_000
SEEDS = (0, 1, 2)
SERIES = {
    "Staged λ": ROOT / "results/data/lambda_decay/57140615/staged",
    "Fixed λ = 0.65": ROOT / "results/data/cand5m_pqn/ln_on",
}


def window_scores(folder: Path) -> np.ndarray:
    curves = []
    for seed in SEEDS:
        buckets = [[] for _ in range(TOTAL // WINDOW)]
        with gzip.open(folder / str(seed) / "episodes.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                bucket = min(int(row["env_steps"]) // WINDOW, len(buckets) - 1)
                buckets[bucket].append(float(row["stages_cleared"]))
        if any(not bucket for bucket in buckets):
            raise ValueError(f"Missing training episodes in a window: {folder}/{seed}")
        curves.append([np.mean(bucket) for bucket in buckets])
    return np.asarray(curves)


def schedule() -> tuple[np.ndarray, np.ndarray, float]:
    staged = json.loads((ROOT / "runs/lambda_decay/57140615/staged/0/summary.json").read_text())
    fixed = json.loads((ROOT / "runs/cand5m_pqn/ln_on/0/summary.json").read_text())
    config = staged["config"]
    if config["lam_interpolation"] != "linear":
        raise ValueError("This plot expects the staged schedule's linear interpolation")
    knots = [(0, float(config["lam"]))] + [(int(step), float(lam)) for step, lam in config["lam_schedule"]]
    knots.append((TOTAL, knots[-1][1]))
    steps = np.linspace(0, TOTAL, 1001)
    values = np.interp(steps, [step for step, _ in knots], [lam for _, lam in knots])
    return steps / 1e6, values, float(fixed["config"]["lam"])


def main() -> None:
    x, lam, fixed_lam = schedule()
    windows = (np.arange(TOTAL // WINDOW) + 0.5) * WINDOW / 1e6
    colors = {"Staged λ": "#a65b38", "Fixed λ = 0.65": "#245d7a"}
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.2, 5.7), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1.5]}, constrained_layout=True)
    top.plot(x, lam, color=colors["Staged λ"], linewidth=2.3, label="Staged λ")
    top.axhline(fixed_lam, color=colors["Fixed λ = 0.65"], linestyle="--", linewidth=2,
                label="Fixed λ = 0.65")
    top.set(ylabel="λ used in training", ylim=(-0.05, 1.08))
    top.legend(loc="lower left", frameon=False, ncol=2)
    top.grid(axis="y", alpha=0.18)

    for label, folder in SERIES.items():
        curves = window_scores(folder)
        mean = curves.mean(axis=0)
        bottom.plot(windows, mean, color=colors[label], linewidth=2, label=label)
        bottom.fill_between(windows, curves.min(axis=0), curves.max(axis=0),
                            color=colors[label], alpha=0.13, linewidth=0)
    bottom.set(xlabel="Environment steps (millions)", ylabel="Stages cleared per training episode",
               xlim=(0, 5), ylim=(0, None))
    bottom.set_title("Training episodes · mean of 3 seeds, min–max shading · 100k-step windows",
                     fontsize=9, loc="left")
    bottom.grid(axis="y", alpha=0.18)
    bottom.legend(loc="upper left", frameon=False, ncol=2)
    fig.suptitle("Staged λ versus fixed λ = 0.65", fontsize=14, fontweight="bold")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(OUT.with_suffix(".png"), dpi=180)
    plt.close(fig)
    print(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
