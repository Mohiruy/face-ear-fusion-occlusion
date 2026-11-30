"""
`baza_real/nomlangan` datasetidan (har bir shaxs uchun full_face + left_ear +
right_ear) fuzion uchun kerakli embeddinglarni chiqarish.

Tuzilma (kutilgan): <root>/person_id_<N>_full_face.jpg
                     <root>/person_id_<N>_left_ear.jpg
                     <root>/person_id_<N>_right_ear.jpg
(ba'zi fayllarda kichik yozuv xatolari bor -- "left.jpg", "rightt_ear.jpg"
va h.k. -- shuning uchun moslashuvchan glob naqsh ishlatiladi.)

Protokol (Bosqich E, maqola Table 5'ga mos):
  - QUOLOQ: chap quloq = GALEREYA, o'ng quloq = SO'ROV (probe). Bu --
    tabiiy chap/o'ng assimetriyaga asoslangan identifikatsiya testi --
    okklyuziyaga bog'liq emas (quloq har doim "ochiq" -- maqoladagi
    stsenariyga mos, faqat yuz yopiladi).
  - YUZ: toza (occlusion="none") full_face embeddingi = GALEREYA;
    har bir okklyuziya darajasi (0/25/50/75%) uchun HAM SHU rasmning
    okklyuziyalangan versiyasi = SO'ROV. pct_0 uchun probe==gallery
    (trivial tekshiruv, natija 100% bo'lishi kerak -- sanity check).

Ishlatilishi:
    python extract_baza_real_embeddings.py \
        --baza-real-root "path/to/baza_real/nomlangan" \
        --ear-checkpoint "path/to/mobilenetv3_earvn_best.pt" \
        --out-dir results/baza_real
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "face_baseline"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ear_baseline"))
from apply_occlusion import OCCLUSION_PERCENTAGES, apply_occlusion  # noqa: E402
from extract_ear_embedding import embed_image, load_embedder  # noqa: E402


def _find_person_ids(root: str) -> list[str]:
    """Papkadagi barcha 'person_id_<N>_full_face.*' fayllaridan N larni topadi."""
    ids = set()
    for p in glob.glob(os.path.join(root, "person_id_*_full_face.*")):
        m = re.search(r"person_id_(\w+)_full_face", os.path.basename(p), re.IGNORECASE)
        if m:
            ids.add(m.group(1))
    return sorted(ids, key=lambda x: (len(x), x))


def _find_one(root: str, person_id: str, kind: str) -> str | None:
    """`kind` -- "full_face", "left_ear", "right_ear". Yozuv xatolariga chidamli:
    "left_ear" o'rniga "left", "right_ear" o'rniga "rightt_ear" kabi variantlarni
    ham tekshiradi."""
    base_variants = {
        "full_face": ["full_face"],
        "left_ear": ["left_ear", "left"],
        "right_ear": ["right_ear", "rightt_ear", "right"],
    }[kind]
    for variant in base_variants:
        matches = glob.glob(os.path.join(root, f"person_id_{person_id}_{variant}.*"))
        # aniq mos kelmagan, lekin "variant" bilan boshlanadigan fayllarni ham tekshirish
        if not matches:
            matches = [
                p
                for p in glob.glob(os.path.join(root, f"person_id_{person_id}_*"))
                if variant in os.path.basename(p).lower()
            ]
        if matches:
            return matches[0]
    return None


class FaceEmbedderSimple:
    """face_baseline/evaluate_arcface.py'dagi FaceEmbedder'ga o'xshash, lekin
    faqat bitta rasmni turli occlusion darajalarida embedding qilish uchun
    soddalashtirilgan versiya (LFW pairs emas, bitta rasm kifoya)."""

    def __init__(self):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(name="buffalo_l")
        self.app.prepare(ctx_id=0, det_size=(640, 640))

    def _detect_largest(self, img):
        faces = self.app.get(img)
        if not faces:
            return None
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    def embed_with_occlusion(self, image_path: str, pct: float) -> np.ndarray | None:
        import cv2

        # cv2.imread() muvaffaqiyatsiz bo'ladi (jimgina None qaytaradi) agar
        # yo'lda ASCII bo'lmagan belgilar bo'lsa (masalan, Windows
        # foydalanuvchi nomi kirill alifbosida bo'lsa -- "Администратор").
        # Shuning uchun faylni avval baytlar sifatida o'qib, keyin
        # cv2.imdecode bilan dekodlaymiz (Unicode-xavfsiz usul).
        try:
            img_bytes = np.fromfile(image_path, dtype=np.uint8)
            img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is None:
            return None
        clean_face = self._detect_largest(img)
        if clean_face is None:
            return None
        if pct <= 0:
            face = clean_face
        else:
            occluded = apply_occlusion(img, clean_face.bbox, clean_face.kps, f"pct_{int(pct)}")
            face = self._detect_largest(occluded)
        return face.normed_embedding if face is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baza-real-root", required=True, help="baza_real/nomlangan papkasi")
    ap.add_argument("--ear-checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--occlusion-pcts",
        default=",".join(str(p) for p in OCCLUSION_PERCENTAGES),
        help="Yuz uchun sinaladigan okklyuziya foizlari (vergul bilan ajratilgan)",
    )
    args = ap.parse_args()

    pcts = [float(p) for p in args.occlusion_pcts.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)

    person_ids = _find_person_ids(args.baza_real_root)
    print(f"Topilgan shaxslar soni: {len(person_ids)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ear_model, ear_classes = load_embedder(args.ear_checkpoint, device)
    print(f"Quloq modeli yuklandi ({len(ear_classes)} klass bilan o'qitilgan, faqat embedding uchun ishlatiladi)")

    face_embedder = FaceEmbedderSimple()

    ear_rows = []
    face_rows = {pct: [] for pct in pcts}
    skipped = []

    for pid in person_ids:
        full_face = _find_one(args.baza_real_root, pid, "full_face")
        left_ear = _find_one(args.baza_real_root, pid, "left_ear")
        right_ear = _find_one(args.baza_real_root, pid, "right_ear")

        if not (full_face and left_ear and right_ear):
            skipped.append({"person_id": pid, "full_face": bool(full_face), "left_ear": bool(left_ear), "right_ear": bool(right_ear)})
            continue

        try:
            left_emb = embed_image(ear_model, device, left_ear)
            right_emb = embed_image(ear_model, device, right_ear)
        except Exception as e:  # noqa: BLE001
            print(f"[ogohlantirish] {pid} quloq: {e}")
            skipped.append({"person_id": pid, "full_face": True, "left_ear": False, "right_ear": False})
            continue
        ear_rows.append(
            {
                "person_id": pid,
                **{f"left_e{i}": v for i, v in enumerate(left_emb)},
                **{f"right_e{i}": v for i, v in enumerate(right_emb)},
            }
        )

        for pct in pcts:
            emb = face_embedder.embed_with_occlusion(full_face, pct)
            if emb is None:
                continue
            face_rows[pct].append({"person_id": pid, **{f"e{i}": v for i, v in enumerate(emb)}})

        print(f"  {pid}: OK")

    pd.DataFrame(ear_rows).to_csv(os.path.join(args.out_dir, "baza_real_ear_embeddings.csv"), index=False)
    for pct in pcts:
        pd.DataFrame(face_rows[pct]).to_csv(
            os.path.join(args.out_dir, f"baza_real_face_embeddings_pct_{int(pct)}.csv"), index=False
        )
    pd.DataFrame(skipped).to_csv(os.path.join(args.out_dir, "baza_real_skipped.csv"), index=False)

    print(f"\nTayyor: {len(ear_rows)} shaxs uchun quloq embeddingi, {len(skipped)} shaxs o'tkazib yuborildi.")
    print(f"Natijalar: {args.out_dir}")


if __name__ == "__main__":
    main()
