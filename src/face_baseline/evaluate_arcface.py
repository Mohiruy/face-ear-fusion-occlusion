"""
Bosqich A: Face-only baseline (ArcFace) — okklyuziya darajasiga qarab
tanib olish aniqligining pasayishini o'lchash.

Harshitha & Bharathi (2025) maqolasidagi Table 2'ga o'xshash jadval
chiqaradi: har bir okklyuziya turi uchun Recognition Accuracy va
False Rejection Rate (FRR), LFW'ning standart 10-fold verifikatsiya
protokoli (pairs.txt, 6000 juftlik) asosida.

Ishlatilishi:
    python evaluate_arcface.py \
        --lfw-root data/lfw/lfw-deepfunneled \
        --pairs data/lfw/pairs.txt \
        --out results/face_only_occlusion.csv \
        [--max-pairs 600]   # tezkor sinov uchun, ixtiyoriy

Eslatma: birinchi ishga tushirishda insightface `buffalo_l` modelini
(~300MB) internetdan avtomatik yuklab oladi.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from apply_occlusion import OCCLUSION_MODES, PERCENT_OCCLUSION_MODES, apply_occlusion  # noqa: E402


@dataclass
class Pair:
    path1: str
    path2: str
    label: int  # 1 = bir xil shaxs, 0 = boshqa shaxs
    fold: int


def _img_path(lfw_root: str, name: str, num: str) -> str:
    fname = f"{name}_{int(num):04d}.jpg"
    return os.path.join(lfw_root, name, fname)


def parse_pairs(pairs_file: str, lfw_root: str) -> list[Pair]:
    """Standart LFW `pairs.txt` formatini o'qiydi (10 fold x 300 match + 300 mismatch)."""
    with open(pairs_file, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    header = lines[0].split()
    n_folds, n_per_fold = int(header[0]), int(header[1])
    pairs: list[Pair] = []
    idx = 1
    for fold in range(n_folds):
        for _ in range(n_per_fold):  # matched
            name, a, b = lines[idx].split()
            pairs.append(Pair(_img_path(lfw_root, name, a), _img_path(lfw_root, name, b), 1, fold))
            idx += 1
        for _ in range(n_per_fold):  # mismatched
            parts = lines[idx].split()
            name1, a, name2, b = parts
            pairs.append(Pair(_img_path(lfw_root, name1, a), _img_path(lfw_root, name2, b), 0, fold))
            idx += 1
    return pairs


class FaceEmbedder:
    def __init__(self):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(name="buffalo_l")
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        self._clean_cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._emb_cache: dict[tuple[str, str], np.ndarray | None] = {}

    def _detect_largest(self, img: np.ndarray):
        faces = self.app.get(img)
        if not faces:
            return None
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    def embed(self, path: str, mode: str) -> np.ndarray | None:
        key = (path, mode)
        if key in self._emb_cache:
            return self._emb_cache[key]

        if path not in self._clean_cache:
            # Unicode-xavfsiz o'qish (masalan, kirill Windows foydalanuvchi
            # nomi bo'lgan yo'llarda cv2.imread() jimgina None qaytaradi).
            try:
                img_bytes = np.fromfile(path, dtype=np.uint8)
                img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
            except Exception:
                img = None
            if img is None:
                self._clean_cache[path] = None
            else:
                face = self._detect_largest(img)
                self._clean_cache[path] = (img, face.bbox, face.kps) if face is not None else (img, None, None)  # type: ignore

        cached = self._clean_cache[path]
        if cached is None:
            self._emb_cache[key] = None
            return None
        img, bbox, kps = cached
        if bbox is None:
            self._emb_cache[key] = None
            return None

        if mode == "none":
            face = self._detect_largest(img)
        else:
            occluded = apply_occlusion(img, bbox, kps, mode)
            face = self._detect_largest(occluded)

        emb = face.normed_embedding if face is not None else None
        self._emb_cache[key] = emb
        return emb


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def eval_mode(embedder: FaceEmbedder, pairs: list[Pair], mode: str) -> pd.DataFrame:
    sims, labels, folds = [], [], []
    for p in tqdm(pairs, desc=f"[{mode}] embedding+similarity"):
        e1 = embedder.embed(p.path1, mode)
        e2 = embedder.embed(p.path2, mode)
        sim = cosine(e1, e2) if (e1 is not None and e2 is not None) else -1.0  # aniqlanmasa = mos kelmadi
        sims.append(sim)
        labels.append(p.label)
        folds.append(p.fold)
    return pd.DataFrame({"sim": sims, "label": labels, "fold": folds})


def best_threshold(sims: np.ndarray, labels: np.ndarray) -> float:
    thresholds = np.linspace(-1.0, 1.0, 401)
    best_acc, best_t = -1.0, 0.0
    for t in thresholds:
        preds = (sims >= t).astype(int)
        acc = (preds == labels).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t


def cross_val_accuracy_frr(df: pd.DataFrame) -> tuple[float, float, float]:
    """10-fold: har fold uchun threshold boshqa foldlarda tanlanadi, shu foldda sinaladi.
    Qaytaradi: (mean_accuracy, std_accuracy, mean_FRR)."""
    accs, frrs = [], []
    for fold in sorted(df["fold"].unique()):
        train = df[df["fold"] != fold]
        test = df[df["fold"] == fold]
        t = best_threshold(train["sim"].values, train["label"].values)
        preds = (test["sim"].values >= t).astype(int)
        acc = (preds == test["label"].values).mean()
        pos = test[test["label"] == 1]
        frr = (pos["sim"].values < t).mean() if len(pos) else 0.0
        accs.append(acc)
        frrs.append(frr)
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(frrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw-root", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pairs", type=int, default=None, help="Tezkor sinov uchun juftliklar sonini cheklash")
    ap.add_argument(
        "--occlusion-modes",
        default=None,
        help=(
            "Vergul bilan ajratilgan rejimlar ro'yxati. Standart: "
            f"{','.join(OCCLUSION_MODES)}. Maqolaning Table 5'idagi aniq foiz "
            f"darajalarini sinash uchun: {','.join(PERCENT_OCCLUSION_MODES)}"
        ),
    )
    args = ap.parse_args()

    modes = args.occlusion_modes.split(",") if args.occlusion_modes else OCCLUSION_MODES

    pairs = parse_pairs(args.pairs, args.lfw_root)
    if args.max_pairs:
        # Har fold'dan PROPORSIONAL qism olamiz (oddiy "birinchi N ta" emas) --
        # aks holda faqat 1-fold qoladi va 10-fold cross-validation buziladi
        # (train bo'sh qoladi). Har foldda ham matched, ham mismatched
        # juftliklar saqlanishi uchun label bo'yicha ham proporsional bo'lamiz.
        n_folds = len(set(p.fold for p in pairs))
        per_fold = max(2, args.max_pairs // n_folds)
        subset = []
        for fold in sorted(set(p.fold for p in pairs)):
            fold_pairs = [p for p in pairs if p.fold == fold]
            matched = [p for p in fold_pairs if p.label == 1]
            mismatched = [p for p in fold_pairs if p.label == 0]
            half = per_fold // 2
            subset.extend(matched[:half])
            subset.extend(mismatched[:half])
        pairs = subset
    print(f"Jami juftlik: {len(pairs)}")

    embedder = FaceEmbedder()
    rows = []
    for mode in modes:
        df = eval_mode(embedder, pairs, mode)
        acc_mean, acc_std, frr_mean = cross_val_accuracy_frr(df)
        n_missing = int((df["sim"] == -1.0).sum())
        rows.append(
            {
                "occlusion_mode": mode,
                "recognition_accuracy_pct": round(acc_mean * 100, 2),
                "accuracy_std_pct": round(acc_std * 100, 2),
                "false_rejection_rate_pct": round(frr_mean * 100, 2),
                "undetected_pairs": n_missing,
                "total_pairs": len(df),
            }
        )
        print(rows[-1])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Natija saqlandi: {args.out}")


if __name__ == "__main__":
    main()
