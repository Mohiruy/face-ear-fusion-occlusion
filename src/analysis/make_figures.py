"""
Figures 1-3 of the paper, drawn from results/per_probe_pct_75_anonymised.csv
and results/stats_pct_75.json (run stats_from_per_probe.py first).

Usage:
    python src/analysis/make_figures.py --csv results/per_probe_pct_75_anonymised.csv \
        --stats results/stats_pct_75.json --out-dir results/figures
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {"face": "Face only", "ear": "Ear only", "cascade": "Face-first cascade", "fusion": "Fusion with fallback"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    st = json.load(open(args.stats))
    n, n_und = st["n"], st["undetected"]

    # Fig. 1: correct counts by policy and detection status
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    pol = list(LABELS)
    det = [st["rates"][p]["detected"] for p in pol]
    und = [st["rates"][p]["undetected"] for p in pol]
    x = np.arange(len(pol))
    ax.bar(x, det, label=f"Face detected ({st['detected']} probes)", color="#4C72B0")
    ax.bar(x, und, bottom=det, label=f"No face detected ({n_und} probes)", color="#DD8452")
    for i, (a, b) in enumerate(zip(det, und)):
        ax.text(i, a + b + 1, str(a + b), ha="center")
    ax.set_xticks(x, [LABELS[p] for p in pol], rotation=15)
    ax.set_ylim(0, 85); ax.set_ylabel("Correct rank-1 decisions"); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "fig1_correct_counts.png"), dpi=300); plt.close(fig)

    # Fig. 2: paired differences with bootstrap intervals
    names = {"fusion_vs_cascade": "Fusion vs cascade", "cascade_vs_face": "Cascade vs face",
             "fusion_vs_ear": "Fusion vs ear", "cascade_vs_ear": "Cascade vs ear"}
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i, (k, lab) in enumerate(names.items()):
        r = st["paired"][k]
        ax.errorbar(r["diff_pp"], i, xerr=[[r["diff_pp"] - r["ci_pp"][0]], [r["ci_pp"][1] - r["diff_pp"]]],
                    fmt="o", color="black", capsize=3)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(names)), list(names.values())); ax.invert_yaxis()
    ax.set_xlabel("Rank-1 difference (percentage points), 95% bootstrap interval")
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "fig2_paired_differences.png"), dpi=300); plt.close(fig)

    # Fig. 3: expected accuracy under uniform loss of ear input (+ min/max band)
    face_det = st["rates"]["face"]["detected"]; ear_und = st["rates"]["ear"]["undetected"]
    m = np.arange(0, n_und + 1)
    exp = (face_det + ear_und * m / n_und) / n * 100
    lo = (face_det + np.maximum(0, m - (n_und - ear_und))) / n * 100
    hi = (face_det + np.minimum(m, ear_und)) / n * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.fill_between(m, lo, hi, color="#C44E52", alpha=0.2, label="Feasible range")
    ax.plot(m, exp, color="#C44E52", label="Expected (uniform retention)")
    ax.set_xlabel(f"Ear inputs available among the {n_und} failed detections"); ax.set_ylabel("Cascade rank-1 (%)")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig3_ear_availability.png"), dpi=300); plt.close(fig)
    print("figures saved to", args.out_dir)


if __name__ == "__main__":
    main()
