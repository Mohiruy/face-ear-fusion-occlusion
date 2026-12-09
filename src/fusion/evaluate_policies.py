"""
Four identification policies on the paired face+ear set, with per-probe export.

Policies (closed-set rank-1, same 106 probes for all):
  face     : face score only; if the detector returns no face the probe is an ERROR
  ear      : ear score only
  cascade  : face score when a face is detected, otherwise ear score
  fusion   : 0.5*s_face + 0.5*s_ear when a face is detected, otherwise ear score
             (equal-weight fusion with ear fallback)

Gallery = clean face (pct_0) + left ear; probe = occluded face (pct_N) + right ear.
Inputs are the CSVs written by extract_baza_real_embeddings.py:
    baza_real_ear_embeddings.csv                (person_id, left_e*, right_e*)
    baza_real_face_embeddings_pct_<N>.csv       (person_id, e0..e511; missing row = no face detected)

Per-probe output (--export) has one row per probe:
    probe, detected, correct_face, correct_ear, correct_cascade, correct_fusion
With --anonymise the rows are shuffled and `probe` is a running index, so the file
contains no identities and no labels and can be published.

Usage:
    python src/fusion/evaluate_policies.py --embeddings-dir results/baza_real --pct 75 \
        --export results/per_probe_pct_75_anonymised.csv --anonymise
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


def l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1e-8
    return x / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", required=True)
    ap.add_argument("--pct", type=int, default=75, help="occlusion level of the probe faces")
    ap.add_argument("--export", default=None, help="per-probe CSV to write")
    ap.add_argument("--anonymise", action="store_true", help="shuffle probes and drop identities in the export")
    ap.add_argument("--seed", type=int, default=0, help="seed for the anonymising shuffle")
    args = ap.parse_args()

    ear = pd.read_csv(os.path.join(args.embeddings_dir, "baza_real_ear_embeddings.csv"))
    ids = ear["person_id"].astype(str).tolist()
    gal_ear = l2(ear[[c for c in ear.columns if c.startswith("left_e")]].values.astype(np.float32))
    prb_ear = l2(ear[[c for c in ear.columns if c.startswith("right_e")]].values.astype(np.float32))

    def load_face(p):
        df = pd.read_csv(os.path.join(args.embeddings_dir, f"baza_real_face_embeddings_pct_{p}.csv"))
        cols = [c for c in df.columns if c.startswith("e")]
        return {str(i): v for i, v in zip(df["person_id"], l2(df[cols].values.astype(np.float32)))}

    gal_face_d = load_face(0)
    prb_face_d = load_face(args.pct)
    face_dim = len(next(iter(gal_face_d.values())))
    # a gallery identity without a detected clean face cannot be enrolled for face matching
    gal_face = np.stack([gal_face_d.get(i, np.zeros(face_dim, np.float32)) for i in ids])

    rows = []
    for k, pid in enumerate(ids):
        detected = pid in prb_face_d
        s_ear = gal_ear @ prb_ear[k]
        if detected:
            s_face = gal_face @ prb_face_d[pid]
            pred_face = ids[int(s_face.argmax())]
            pred_cascade = pred_face
            pred_fusion = ids[int((0.5 * s_face + 0.5 * s_ear).argmax())]
        else:
            pred_face = None  # no output -> counted as an error
            pred_cascade = pred_fusion = ids[int(s_ear.argmax())]
        pred_ear = ids[int(s_ear.argmax())]
        rows.append({
            "probe": pid, "detected": int(detected),
            "correct_face": int(pred_face == pid), "correct_ear": int(pred_ear == pid),
            "correct_cascade": int(pred_cascade == pid), "correct_fusion": int(pred_fusion == pid),
        })

    df = pd.DataFrame(rows)
    n = len(df)
    print(f"occlusion {args.pct}%  n={n}  faces detected={int(df.detected.sum())}")
    for p in ["face", "ear", "cascade", "fusion"]:
        k = int(df[f"correct_{p}"].sum())
        print(f"  {p:<8} {k}/{n} = {100*k/n:.2f}%")

    if args.export:
        out = df.copy()
        if args.anonymise:
            out = out.sample(frac=1, random_state=args.seed).reset_index(drop=True)
            out["probe"] = np.arange(1, len(out) + 1)
        os.makedirs(os.path.dirname(args.export) or ".", exist_ok=True)
        out.to_csv(args.export, index=False)
        print("saved", args.export)


if __name__ == "__main__":
    main()
