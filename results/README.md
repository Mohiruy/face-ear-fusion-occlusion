# Results

Aggregate numbers only. No images, embeddings or identities are stored here.

## 1. Paired face+ear set (106 identities), closed-set Rank-1

| Occlusion (%) | Faces detected | Face only | Ear only | Face-first cascade | Fusion with fallback |
|---|---|---|---|---|---|
| 0 | 106/106 | 106/106 | 54/106 | 106/106 | 106/106 |
| 25 | 106/106 | 106/106 | 54/106 | 106/106 | 106/106 |
| 50 | 106/106 | 106/106 | 54/106 | 106/106 | 106/106 |
| 75 | 32/106 | 29/106 | 54/106 | 70/106 | 71/106 |

The 100 % rates at 0–50 % are a protocol artefact: the probe face is an occluded copy of the gallery photograph. The 75 % row is the only one with detection failures, so the decomposition is done there.

At 75 %: ear fallback recovers 41 of the 74 probes without a detected face (cascade versus face: +38.68 pp). Fusion versus cascade: 2 gains, 1 loss, +0.94 pp, 95 % bootstrap interval −1.89 to 4.72, exact McNemar p = 1.00, so no additional fusion benefit is established. Of 35 residual fusion errors, 33 occur without a face detection.

Per-probe correctness flags (shuffled, anonymous): `per_probe_pct_75_anonymised.csv`. Statistics: `stats_pct_75.json`. Figures: `figures/`.

## 2. Ear model (EarVN1.0)

MobileNetV3-Small, ImageNet-initialised; Adam, lr 1e-4, batch 16, 20 epochs, cosine decay; 60 images per identity, 164 identities, 7,872 train / 1,968 held-out (seed 42). Epoch 18 was selected on the same held-out split on which the 55.95 % classification accuracy was measured, so that figure is a model-selection result, not an independent test.

## 3. LFW verification pilot (400 pairs, 10 folds)

| Occlusion (%) | Accuracy (%) | False rejection (%) | Pairs with detection failure |
|---|---|---|---|
| 0 | 99.00 | 1.5 | 1/400 |
| 25 | 98.25 | 3.0 | 1/400 |
| 50 | 95.00 | 10.0 | 28/400 |
| 75 | 51.50 | 95.0 | 385/400 |

Detection failures are treated as non-matches, so the 75 % accuracy of 51.50 % comes mostly from impostor pairs counted as correct rejections. Read it together with the detection-failure and false-rejection columns.
