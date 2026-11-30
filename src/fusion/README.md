# Fuzion (Face + Ear) — `baza_real/nomlangan` datasetida

Bu bosqich — maqolaning **original hissasi** (Bosqich D/E): yuz va quloq
embeddinglarini birlashtirib, okklyuziya sharoitida solishtirish.

## Dataset

`path/to/baza_real/nomlangan` — ~106 shaxs, har birida:
- `person_id_N_full_face.jpg`
- `person_id_N_left_ear.jpg`
- `person_id_N_right_ear.jpg`

## Protokol

- **Quloq:** chap quloq = galereya, o'ng quloq = so'rov (tabiiy chap/o'ng
  assimetriya testi, okklyuziyadan mustaqil).
- **Yuz:** toza rasm = galereya, sun'iy okklyuziya qo'llangan versiya
  (0/25/50/75%) = so'rov.
- **Fuzion:** Early (embedding concat), Late (skor og'irlikli yig'indi),
  Mixed (early+late kombinatsiyasi).

Bu — maqolaning Table 5'iga bevosita mos format (Usul | Okklyuziya % |
Rank-1 aniqlik).

## Ishlatilishi (2 qadam)

### 1. Embeddinglarni chiqarish

```
cd src/fusion
python extract_baza_real_embeddings.py ^
  --baza-real-root "path/to/baza_real/nomlangan" ^
  --ear-checkpoint "path/to/mobilenetv3_earvn_best.pt" ^
  --out-dir results/baza_real
```

Bu ~106 shaxs uchun (har biri: 1 yuz + 2 quloq rasm = 3 ta InsightFace/
MobileNetV3 chaqiruvi, + har bir yuz uchun 4 ta okklyuziya darajasi = yana
4 ta chaqiruv) — jami ~106 × 7 ≈ 740 marta model ishga tushadi. LFW
tajribasidagi tezlikka asoslanib, taxminan **30-60 daqiqa** (CPU'da)
davom etishi kutiladi.

### 2. Fuzion natijalarini hisoblash (tez, GPU/CPU shart emas)

```
python evaluate_fusion.py --embeddings-dir results/baza_real --out results/baza_real_fusion_results.csv
```

Bu faqat saqlangan CSV'lardan cosine hisoblaydi — bir necha soniyada
tugaydi.

## Kutilgan chiqish

`baza_real_fusion_results.csv` — quyidagi ustunlar bilan:
`usul, okklyuziya_pct, rank1_accuracy_pct, n_shaxs`

Qatorlar: Faqat quloq (1 ta, okklyuziyadan mustaqil), Faqat yuz / Early
Fusion / Late Fusion / Mixed Fusion (har biri 4 ta — har okklyuziya
darajasi uchun bittadan) — jami 17 qator, maqoladagi Table 5 formatiga
mos.

## Eslatma

`pct_0` qatorida "Faqat yuz" aniqligi ~100% chiqishi kutiladi — chunki bu
holatda so'rov va galereya rasm bir xil (sanity-check). Agar 100%dan
past chiqsa, yuz aniqlash (face detection) bosqichida muammo bor
degani.
