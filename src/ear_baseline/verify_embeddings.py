"""
Tekshiruv (sanity-check): `extract_ear_embedding.py` chiqargan embeddinglar
chindan ham shaxsni ajrata oladimi?

Train to'plamidan "galereya" (gallery) embeddinglari chiqariladi, test
to'plamidan esa "so'rov" (probe) embeddinglari (allaqachon CSV'da bor).
Har bir probe uchun eng yaqin (cosine similarity) galereya vektori
topiladi va uning subyekti probe'ning haqiqiy subyekti bilan
solishtiriladi -> Rank-1 identifikatsiya aniqligi.

Bu raqam avvalgi klassifikator natijasiga (EarVN1.0 uchun ~15.85% test
aniqligi) YAQIN chiqishi kutiladi -- agar shunday bo'lsa, embeddinglar
to'g'ri va fuzionda ishlatishga tayyor.

Ishlatilishi:
    python verify_embeddings.py ^
      --checkpoint "path/to/mobilenetv3_earvn_best.pt" ^
      --train-root "../../EarVN1.0 dataset/Ear_Identification_NN/dataset/train" ^
      --test-embeddings ../../results/ear_embeddings_earvn_test.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch

from extract_ear_embedding import embed_folder, load_embedder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--train-root", required=True, help="Galereya uchun train papkasi")
    ap.add_argument("--test-embeddings", required=True, help="extract_ear_embedding.py chiqargan CSV")
    ap.add_argument("--gallery-out", default=None, help="Galereya embeddinglarini ham CSV'ga saqlash (ixtiyoriy)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_embedder(args.checkpoint, device)
    print(f"Checkpoint yuklandi: {len(classes)} klass, qurilma={device}")

    print("Galereya (train) embeddinglari chiqarilmoqda...")
    gallery = embed_folder(model, device, args.train_root)
    if args.gallery_out:
        os.makedirs(os.path.dirname(args.gallery_out) or ".", exist_ok=True)
        gallery.to_csv(args.gallery_out, index=False)
        print(f"Galereya saqlandi: {args.gallery_out} ({len(gallery)} ta)")

    probe = pd.read_csv(args.test_embeddings)
    emb_cols = [c for c in gallery.columns if c.startswith("e")]

    gal_vecs = gallery[emb_cols].values.astype(np.float32)
    gal_vecs /= (np.linalg.norm(gal_vecs, axis=1, keepdims=True) + 1e-8)
    gal_labels = gallery["subject"].values

    probe_vecs = probe[emb_cols].values.astype(np.float32)
    probe_vecs /= (np.linalg.norm(probe_vecs, axis=1, keepdims=True) + 1e-8)
    probe_labels = probe["subject"].values

    sims = probe_vecs @ gal_vecs.T  # (n_probe, n_gallery)
    nn_idx = sims.argmax(axis=1)
    preds = gal_labels[nn_idx]

    correct = (preds == probe_labels).sum()
    total = len(probe_labels)
    acc = correct / total

    print(f"\nGalereya (train) hajmi: {len(gal_labels)}")
    print(f"So'rov (test) hajmi: {total}")
    print(f"Rank-1 identifikatsiya aniqligi (embedding, 1-NN cosine): {acc*100:.2f}% ({correct}/{total})")
    print("\n(Bu raqam avvalgi softmax-klassifikator natijasiga -- EarVN1.0 uchun ~15.85% -- yaqin bo'lishi kutiladi.")
    print("Farq katta bo'lsa (masalan 2 baravardan ko'p), embeddinglar bilan biror narsa noto'g'ri bo'lishi mumkin.)")


if __name__ == "__main__":
    main()
