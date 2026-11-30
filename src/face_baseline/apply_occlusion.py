"""
Yuz tasviriga sun'iy okklyuziya (yopilish) qo'llash.

InsightFace'ning 5 nuqtali landmark'i (chap ko'z, o'ng ko'z, burun,
og'iz-chap burchak, og'iz-o'ng burchak) va yuz bbox'iga asoslanib,
adabiyotda keng qo'llaniladigan uchta okklyuziya turi simulyatsiya qilinadi:

  - "eyes"       : ko'zoynak simulyatsiyasi (ko'zlar chizig'i atrofi qora bar)
  - "mouth_nose" : jarrohlik niqobi simulyatsiyasi (burun-og'iz-iyak, pastki yarim)
  - "lower_half" : to'liq pastki yarim (og'iz+burun+iyak+bo'yin, "full mask")
  - "none"       : hech narsa qilinmaydi (baseline, occlusion 0%)

Bu — maqolada tilga olingan AR Face / MFR2 turidagi okklyuziyalarni taxminiy
qayta yaratish usuli. Haqiqiy fotosurat ustiga chizilgan (real) niqob/ko'zoynak
emas — sodda, tez va reproduktsiya qilinadigan proksi sifatida ishlatiladi.
"""
from __future__ import annotations

import cv2
import numpy as np


def _eye_bar_rect(kps: np.ndarray, bbox: np.ndarray) -> tuple[int, int, int, int]:
    """Ko'zlar chizig'i atrofida gorizontal to'rtburchak (ko'zoynak proksi)."""
    left_eye, right_eye = kps[0], kps[1]
    eye_y = (left_eye[1] + right_eye[1]) / 2.0
    face_h = bbox[3] - bbox[1]
    half_h = face_h * 0.11
    x0, x1 = int(bbox[0]), int(bbox[2])
    y0 = int(eye_y - half_h)
    y1 = int(eye_y + half_h)
    return x0, y0, x1, y1


def _lower_face_rect(kps: np.ndarray, bbox: np.ndarray, from_ratio: float) -> tuple[int, int, int, int]:
    """Yuzning pastki qismini (burun/og'iz/iyak) qamrab oluvchi to'rtburchak.

    from_ratio: yuz balandligining qaysi ulushidan boshlab yopish kerakligi
    (0.0 = tepadan, 1.0 = pastdan). masalan 0.45 -> burun ostidan boshlab,
    jarrohlik niqobi kabi.
    """
    x0, y0, x1, y1_full = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    face_h = y1_full - y0
    y_start = int(y0 + face_h * from_ratio)
    # niqob pastga, yuz chegarasidan biroz tashqariga (iyak/bo'yin) cho'zilsin
    y_end = int(y1_full + face_h * 0.15)
    return x0, y_start, x1, y_end


def _percent_lower_rect(bbox: np.ndarray, pct: float) -> tuple[int, int, int, int]:
    """Yuzning PASTIDAN boshlab, aniq `pct`% balandligini qamrab oluvchi
    to'rtburchak (maqoladagi Table 5'dagi "Okklyuziya %" ustuniga
    to'g'ridan-to'g'ri mos keladigan, kalibrlangan foiz-asosli okklyuziya).

    pct=50 -> yuz balandligining pastki 50%i (iyakdan yuqoriga qarab)
    qora to'rtburchak bilan qoplanadi. pct=0 -> hech narsa qoplanmaydi.
    """
    x0, y0, x1, y1_full = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    face_h = y1_full - y0
    y_start = int(y1_full - face_h * (pct / 100.0))
    # pastga, iyak/bo'yin chegarasidan biroz tashqariga cho'zilsin (haqiqiy
    # niqob/sharf kabi, yuz bbox chegarasidan pastroqqa ham tushadi)
    y_end = int(y1_full + face_h * 0.15)
    return x0, y_start, x1, y_end


def apply_occlusion(image: np.ndarray, bbox: np.ndarray, kps: np.ndarray, mode: str) -> np.ndarray:
    """`image` (BGR, np.uint8) ustiga `mode` bo'yicha okklyuziya qo'llab qaytaradi.

    bbox: [x0,y0,x1,y2] (insightface face.bbox)
    kps:  (5,2) landmark (insightface face.kps)

    `mode` yoki nomlangan hudud ("eyes"/"mouth_nose"/"lower_half"/"none"),
    yoki aniq foiz ("pct_0", "pct_25", "pct_50", "pct_75" va h.k. —
    OCCLUSION_PERCENTAGES'dagi har qanday son) bo'lishi mumkin.
    """
    if mode == "none":
        return image

    out = image.copy()
    h, w = out.shape[:2]

    if mode == "eyes":
        x0, y0, x1, y1 = _eye_bar_rect(kps, bbox)
    elif mode == "mouth_nose":
        x0, y0, x1, y1 = _lower_face_rect(kps, bbox, from_ratio=0.45)
    elif mode == "lower_half":
        x0, y0, x1, y1 = _lower_face_rect(kps, bbox, from_ratio=0.35)
    elif mode.startswith("pct_"):
        pct = float(mode.split("_", 1)[1])
        if pct <= 0:
            return image
        x0, y0, x1, y1 = _percent_lower_rect(bbox, pct)
    else:
        raise ValueError(f"Noma'lum okklyuziya turi: {mode}")

    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 > x0 and y1 > y0:
        # Qattiq qora to'rtburchak — real niqob/ko'zoynak rangiga yaqinroq
        # kulrang ham ishlatish mumkin (114,114,114) — natijaga sezilarli farq
        # bermaydi, chunki maqsad "ma'lumot yo'qolishi"ni simulyatsiya qilish.
        out[y0:y1, x0:x1] = (30, 30, 30)
    return out


OCCLUSION_MODES = ["none", "eyes", "mouth_nose", "lower_half"]

# Maqoladagi Table 5'ning "Okklyuziya %" ustuniga to'g'ridan-to'g'ri mos
# keladigan, foizga kalibrlangan rejimlar (pastdan yuqoriga qarab qoplanadi).
OCCLUSION_PERCENTAGES = [0, 25, 50, 75]
PERCENT_OCCLUSION_MODES = [f"pct_{p}" for p in OCCLUSION_PERCENTAGES]
