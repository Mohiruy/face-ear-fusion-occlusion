# Results

Headline numbers from the experiments. No data or embeddings are stored here — only the reported metrics.

## 1. Face baseline — LFW, exact lower-face occlusion (400-pair pilot, 10 folds)

| Occlusion % | Accuracy | FRR | Undetected pairs |
|---|---|---|---|
| 0%  | 99.00% | 1.5%  | 1 / 400 |
| 25% | 98.25% | 3.0%  | 1 / 400 |
| 50% | 95.00% | 10.0% | 28 / 400 |
| 75% | 51.50% | 95.0% | 385 / 400 |

At 75% occlusion the collapse is driven mainly by **face-detection failure** (385/400 pairs), not by embedding degradation.

## 2. Ear baseline — EarVN1.0

- MobileNetV3-Small, ImageNet-pretrained; Adam, lr 1e-4, batch 16, 20 epochs (best epoch ~18).
- Per-subject random 80/20 split (seed 42), 60 images/subject → 7872 train / 1968 test.
- Best test accuracy: **55.9%** (classification). Reported as a slight upper bound: there is no separate validation split, and selection was on the test split.

## 3. Fusion — paired face+ear set (106 subjects, fair full-population protocol)

| Method | Occlusion % | Rank-1 accuracy | n_subjects | n_face_detected |
|---|---|---|---|---|
| Ear only | – | 50.94% (54/106) | 106 | 106 |
| Face only | 0 / 25 / 50% | 100.00% | 106 | 106 |
| Face only | 75% | 27.36% (29/106) | 106 | 32 |
| Early / Late / Mixed fusion | 0 / 25 / 50% | 100.00% | 106 | 106 |
| Early / Late / Mixed fusion | 75% | 66.98% (71/106) | 106 | 32 |

**Reading:** at 75% occlusion, fusion (66.98%) > ear-only (50.94%) > face-only (27.36%). Even though the face was undetected in 74/106 probes, fusion recovered most of them by falling back to the ear modality.

> The 100% at 0/25/50% is a protocol artifact (the probe is an occluded copy of the gallery image), so the main conclusion is drawn from the 75% row.
