"""
Statistics for the paired face/ear/cascade/fusion comparison at one occlusion level.

Input : per-probe CSV with columns
        probe, detected, correct_face, correct_ear, correct_cascade, correct_fusion
        (see results/per_probe_pct_75_anonymised.csv; no identities or labels).
Output: printed tables + results/stats_pct_75.json

Methods (as in the paper):
  - Wilson 95% intervals for single rates
  - two-sided exact McNemar test (exact binomial on discordant pairs)
  - paired percentile bootstrap, 100,000 resamples of the 106 paired outcomes,
    NumPy seed 20261207
  - leave-one-probe-out sensitivity of fusion minus cascade
  - ground-truth "ceilings" and ear-availability sensitivity (Eq. 6)

Usage:
    python src/analysis/stats_from_per_probe.py \
        --csv results/per_probe_pct_75_anonymised.csv --out results/stats_pct_75.json
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import binomtest

SEED = 20261207
N_BOOT = 100_000
POLICIES = ["face", "ear", "cascade", "fusion"]


def wilson(k: int, n: int, z: float = 1.959964):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


def mcnemar_exact(first_only: int, second_only: int) -> float:
    n = first_only + second_only
    if n == 0:
        return 1.0
    return float(binomtest(min(first_only, second_only), n, 0.5, alternative="two-sided").pvalue)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    diff = (a - b).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1) * 100
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    n = len(df)
    det = df["detected"].astype(int).values
    c = {p: df[f"correct_{p}"].astype(int).values for p in POLICIES}
    n_det, n_und = int(det.sum()), int(n - det.sum())
    res = {"n": n, "detected": n_det, "undetected": n_und}

    print(f"n={n}  detected={n_det}  undetected={n_und}\n")
    print("Policy      Detected  Undetected  Overall  Rank-1 %   95% Wilson CI")
    res["rates"] = {}
    for p in POLICIES:
        kd = int(c[p][det == 1].sum()); ku = int(c[p][det == 0].sum()); k = kd + ku
        lo, hi = wilson(k, n)
        res["rates"][p] = {"detected": kd, "undetected": ku, "overall": k, "pct": round(100 * k / n, 2),
                           "wilson": [round(lo, 2), round(hi, 2)]}
        print(f"{p:<10}  {kd:>8}  {ku:>10}  {k:>7}  {100*k/n:>7.2f}   {lo:.2f}-{hi:.2f}")

    print("\nPaired comparisons (first vs second)")
    res["paired"] = {}
    for a, b in [("fusion", "cascade"), ("cascade", "face"), ("fusion", "ear"), ("cascade", "ear")]:
        fo = int(((c[a] == 1) & (c[b] == 0)).sum()); so = int(((c[a] == 0) & (c[b] == 1)).sum())
        diff = 100 * (c[a].sum() - c[b].sum()) / n
        lo, hi = paired_bootstrap(c[a], c[b])
        pv = mcnemar_exact(fo, so)
        res["paired"][f"{a}_vs_{b}"] = {"first_only": fo, "second_only": so, "diff_pp": round(diff, 2),
                                        "ci_pp": [round(lo, 2), round(hi, 2)], "p_exact": pv}
        print(f"{a:>8} vs {b:<8} first_only={fo:>2} second_only={so:>2} diff={diff:6.2f} pp  CI {lo:6.2f} to {hi:6.2f}  p={pv:.3g}")

    # leave-one-probe-out for fusion - cascade
    d = c["fusion"] - c["cascade"]
    loo = sorted({float(round(100 * (d.sum() - d[i]) / (n - 1), 2)) for i in range(n)})
    res["leave_one_out_fusion_minus_cascade_pp"] = loo
    print("\nLeave-one-out fusion-minus-cascade (pp):", loo)

    # ceilings
    det_ceiling = int(((c["face"] == 1) | (c["ear"] == 1))[det == 1].sum())
    ceil_all = det_ceiling + int(c["ear"][det == 0].sum())
    ceil_casc = int(((c["cascade"] == 1) | (c["fusion"] == 1)).sum())
    res["ceilings"] = {"face_or_ear_on_detected": f"{det_ceiling}/{n_det}", "face_or_ear_overall": f"{ceil_all}/{n}",
                       "cascade_or_fusion_overall": f"{ceil_casc}/{n}"}
    print("Ceilings:", res["ceilings"])

    # ear-availability sensitivity among undetected probes (Eq. 6)
    face_correct_det = int(c["face"][det == 1].sum())
    ear_correct_und = int(c["ear"][det == 0].sum())
    print("\nEar available m | min | max | expected cascade rank-1 %")
    res["ear_availability"] = []
    for m in [0, 19, 37, 56, 74]:
        lo_r = max(0, m - (n_und - ear_correct_und)); hi_r = min(m, ear_correct_und)
        exp = (face_correct_det + ear_correct_und * m / n_und) / n * 100
        res["ear_availability"].append({"m": m, "min": lo_r, "max": hi_r, "expected_pct": round(exp, 2)})
        print(f"{m:>15} | {lo_r:>3} | {hi_r:>3} | {exp:.2f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print("\nSaved", args.out)


if __name__ == "__main__":
    main()
