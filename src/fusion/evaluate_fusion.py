"""
Bosqich D/E: `baza_real/nomlangan`da Face-only, Ear-only, Early Fusion,
Late Fusion, Mixed Fusion natijalarini hisoblash -- maqoladagi Table 5'ga
bevosita solishtiriladigan formatda.

MUHIM -- "ADOLATLI" PROTOKOL (bu versiyada tuzatilgan):
  Barcha usullar BIR XIL to'liq populyatsiya (barcha topilgan shaxslar,
  odatda 106 ta) ustida, bir xil maxraj (denominator) bilan hisoblanadi --
  yuz aniqlanmagan (face detection muvaffaqiyatsiz) probelar avvalgi
  versiyadagidek hisobdan CHIQARIB TASHLANMAYDI:
    - FAQAT YUZ: agar yuz aniqlanmasa -- avtomatik XATO hisoblanadi (chunki
      haqiqiy faqat-yuz tizimi bunday holatda shaxsni umuman aniqlay olmaydi,
      demak bu haqiqiy tizim xatosi, "hisobdan chiqarib tashlash" emas).
    - FUZION (Early/Late/Mixed): agar yuz aniqlanmasa -- fuzion avtomatik
      quloqqa "tayanadi" (fallback) -- xuddi real gibrid tizim qanday
      ishlashi kerak bo'lsa shunday (bitta modallik ishlamasa, boshqasiga
      o'tish). Bu -- fuzionning haqiqiy afzalligini (bitta modallik butunlay
      ishlamay qolganda ham tizim ishlab turishi) to'g'ri aks ettiradi.
  Natijada barcha qatorlarda n_shaxs bir xil (to'liq populyatsiya), va
  qo'shimcha n_aniqlangan ustuni yuzni necha shaxsda aniqlab bo'lganini
  ko'rsatadi (shaffoflik uchun -- avvalgi versiyada bu son jadvaldagi n_shaxs
  o'rnida yashirin edi, bu esa fuzionning haqiqiy foydasini noto'g'ri
  pasaytirib ko'rsatardi).

Protokol (o'zgarmagan qism):
  - QUOLOQ: chap quloq = galereya, o'ng quloq = so'rov (probe). Bu bosqich
    okklyuziya darajasidan mustaqil (quloq har doim "ochiq").
  - YUZ: toza (pct_0) full_face embeddingi = galereya, har bir okklyuziya
    darajasi uchun o'sha rasmning okklyuziyalangan versiyasi = so'rov.
  - EARLY FUSION: yuz + quloq embeddinglari (ikkalasi ham L2-normallashtirilgan)
    concat qilinadi, natijaviy vektor L2-normallashtiriladi va cosine bilan
    solishtiriladi. Yuz aniqlanmasa, yuz qismi NOL VEKTOR bilan to'ldiriladi
    -- bu amalda avtomatik ravishda faqat quloqqa tayanishga teng.
  - LATE FUSION: yuz-cosine va quloq-cosine skorlari og'irlikli yig'indi
    (--face-weight) bilan birlashtiriladi. Yuz aniqlanmasa, yuz skori 0 deb
    olinadi (== faqat quloq skoriga tayaniladi).
  - MIXED FUSION: Early va Late fusion natijalarining oddiy o'rtachasi.

Ishlatilishi:
    python evaluate_fusion.py --embeddings-dir results/baza_real \
        --out results/baza_real_fusion_results.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1e-8
    return x / n


def _l2norm_vec(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x)
    return x / n if n > 1e-8 else x


def _rank1(probe_vecs: np.ndarray, probe_ids: list, gallery_vecs: np.ndarray, gallery_ids: list) -> tuple[float, np.ndarray]:
    sims = probe_vecs @ gallery_vecs.T
    nn_idx = sims.argmax(axis=1)
    preds = [gallery_ids[i] for i in nn_idx]
    correct = np.array([p == t for p, t in zip(preds, probe_ids)])
    return float(correct.mean()), sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", required=True, help="extract_baza_real_embeddings.py chiqargan papka")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--occlusion-pcts", default="0,25,50,75", help="Sinaladigan yuz okklyuziya foizlari (vergul bilan)"
    )
    ap.add_argument("--face-weight", type=float, default=0.5, help="Late fusion'da yuz skoriga beriladigan og'irlik (0-1)")
    args = ap.parse_args()

    pcts = [int(p) for p in args.occlusion_pcts.split(",")]

    ear_df = pd.read_csv(os.path.join(args.embeddings_dir, "baza_real_ear_embeddings.csv"))
    left_cols = [c for c in ear_df.columns if c.startswith("left_e")]
    right_cols = [c for c in ear_df.columns if c.startswith("right_e")]

    gallery_ear = _l2norm(ear_df[left_cols].values.astype(np.float32))
    probe_ear = _l2norm(ear_df[right_cols].values.astype(np.float32))
    ear_ids = ear_df["person_id"].astype(str).tolist()
    ear_idx = {pid: i for i, pid in enumerate(ear_ids)}

    ear_acc, _ = _rank1(probe_ear, ear_ids, gallery_ear, ear_ids)
    n_total = len(ear_ids)
    print(f"[Ear-only] Rank-1 aniqlik: {ear_acc*100:.2f}% ({n_total} shaxs)")

    rows = [
        {
            "usul": "Faqat quloq",
            "okklyuziya_pct": "-",
            "rank1_accuracy_pct": round(ear_acc * 100, 2),
            "n_shaxs": n_total,
            "n_aniqlangan": n_total,
        }
    ]

    gallery_face_clean = None  # (vecs, ids, idx) -- pct_0'dan olingan, barcha keyingi pct'lar uchun galereya

    for pct in pcts:
        face_path = os.path.join(args.embeddings_dir, f"baza_real_face_embeddings_pct_{pct}.csv")
        if not os.path.exists(face_path):
            print(f"[ogohlantirish] {face_path} topilmadi, o'tkazib yuborildi")
            continue
        face_df = pd.read_csv(face_path)
        emb_cols = [c for c in face_df.columns if c.startswith("e")]
        face_ids = face_df["person_id"].astype(str).tolist()
        face_vecs = _l2norm(face_df[emb_cols].values.astype(np.float32))
        face_idx = {pid: i for i, pid in enumerate(face_ids)}
        face_dim = face_vecs.shape[1]

        if pct == 0:
            gallery_face_clean = (face_vecs, face_ids, face_idx)
        if gallery_face_clean is None:
            print("[ogohlantirish] pct_0 (toza galereya) topilmadi -- galereya sifatida shu darajaning o'zi ishlatiladi")
            gal_vecs, gal_ids, gal_idx = face_vecs, face_ids, face_idx
        else:
            gal_vecs, gal_ids, gal_idx = gallery_face_clean

        # Galereyadagi har bir shaxs uchun mos quloq-galereya vektorini tekislab
        # olamiz (early/late fusion galereyasi uchun, bir marta -- tsikldan tashqarida).
        gal_ear_aligned = gallery_ear[[ear_idx[g] for g in gal_ids if g in ear_idx]]
        gal_ids_with_ear = [g for g in gal_ids if g in ear_idx]
        gal_vecs_with_ear = gal_vecs[[gal_idx[g] for g in gal_ids_with_ear]]
        early_gallery = _l2norm(np.concatenate([gal_vecs_with_ear, gal_ear_aligned], axis=1))

        n_detected = 0
        n_face_correct = 0
        n_early_correct = 0
        n_late_correct = 0
        n_pop = 0

        for pid in ear_ids:  # TO'LIQ populyatsiya bo'yicha -- hech kim tashlab yuborilmaydi
            if pid not in gal_idx:
                # bu juda kam holat: shaxs galereyada (pct_0'da) ham aniqlanmagan --
                # yuz-asosli hech qanday usulda solishtirib bo'lmaydi
                continue
            n_pop += 1
            has_face = pid in face_idx
            e_probe = probe_ear[ear_idx[pid]]

            if has_face:
                n_detected += 1
                f_probe = face_vecs[face_idx[pid]]
            else:
                f_probe = np.zeros(face_dim, dtype=np.float32)

            # ---- Faqat yuz ----
            if has_face:
                sims_face_row = gal_vecs @ f_probe
                pred_face = gal_ids[int(np.argmax(sims_face_row))]
                if pred_face == pid:
                    n_face_correct += 1
            # aks holda -- avtomatik XATO (yuz aniqlanmadi = faqat-yuz tizimi
            # bu shaxsni umuman aniqlay olmadi)

            # ---- Early fusion (yuz yo'q bo'lsa nol-vektor -> amalda quloqqa tayanadi) ----
            early_probe = _l2norm_vec(np.concatenate([f_probe, e_probe]))
            sims_early_row = early_gallery @ early_probe
            pred_early = gal_ids_with_ear[int(np.argmax(sims_early_row))]
            if pred_early == pid:
                n_early_correct += 1

            # ---- Late fusion (yuz yo'q bo'lsa yuz skori 0 -> amalda quloqqa tayanadi) ----
            if has_face:
                sims_face_row_g = gal_vecs_with_ear @ f_probe
            else:
                sims_face_row_g = np.zeros(len(gal_ids_with_ear), dtype=np.float32)
            sims_ear_row_g = gal_ear_aligned @ e_probe
            late_sims_row = args.face_weight * sims_face_row_g + (1 - args.face_weight) * sims_ear_row_g
            pred_late = gal_ids_with_ear[int(np.argmax(late_sims_row))]
            if pred_late == pid:
                n_late_correct += 1

        face_acc = n_face_correct / n_pop
        early_acc = n_early_correct / n_pop
        late_acc = n_late_correct / n_pop
        mixed_acc = (early_acc + late_acc) / 2

        print(
            f"[pct_{pct}] Face-only: {face_acc*100:.2f}%  Early Fusion: {early_acc*100:.2f}%  "
            f"Late Fusion: {late_acc*100:.2f}%  Mixed Fusion: {mixed_acc*100:.2f}%  "
            f"(n_shaxs={n_pop}, n_aniqlangan={n_detected})"
        )

        rows.append({"usul": "Faqat yuz", "okklyuziya_pct": pct, "rank1_accuracy_pct": round(face_acc * 100, 2), "n_shaxs": n_pop, "n_aniqlangan": n_detected})
        rows.append({"usul": "Early Fusion", "okklyuziya_pct": pct, "rank1_accuracy_pct": round(early_acc * 100, 2), "n_shaxs": n_pop, "n_aniqlangan": n_detected})
        rows.append({"usul": "Late Fusion", "okklyuziya_pct": pct, "rank1_accuracy_pct": round(late_acc * 100, 2), "n_shaxs": n_pop, "n_aniqlangan": n_detected})
        rows.append({"usul": "Mixed Fusion", "okklyuziya_pct": pct, "rank1_accuracy_pct": round(mixed_acc * 100, 2), "n_shaxs": n_pop, "n_aniqlangan": n_detected})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nNatija saqlandi: {args.out}")


if __name__ == "__main__":
    main()
