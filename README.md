[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24713084.svg)](https://doi.org/10.5281/zenodo.24713084)

# Ear fallback and score fusion under synthetic lower-face occlusion

Code for the paper *Ear fallback and score fusion under synthetic lower-face occlusion*. It compares four closed-set identification policies on the same 106 paired probes: face only, ear only, a face-first cascade, and equal-weight fusion with ear fallback.

> **Note on data.** No photographs, embeddings or personal data are included. The 106 volunteers' face and ear photographs were used only to compute the reported results and are not published. The repository contains only code, aggregate tables and an anonymised per-probe correctness file.

## Method summary

- **Face:** InsightFace `buffalo_l` (SCRFD detector, 640 × 640 input; ArcFace, 512-d embedding).
- **Ear:** MobileNetV3-Small trained on an EarVN1.0 subset (164 identities, 60 images per identity, 7,872 train / 1,968 held-out, seed 42; Adam, lr 1e-4, batch 16, 20 epochs, cosine decay, epoch 18 selected). The 1,024-d vector before the classifier is the ear embedding.
- **Occlusion:** a (30, 30, 30) rectangle covers the lower 25 / 50 / 75 % of the face bounding box (full width) and extends 15 % of the box height below it; the detector is then run again.
- **Protocol:** gallery = clean face + left ear; probe = occluded copy of the same face photograph + right ear; 106 identities; closed-set Rank-1.
- **Policies:** *face* (a missed detection counts as an error), *ear*, *cascade* (face score if a face is detected, otherwise ear), *fusion* (0.5·s_face + 0.5·s_ear if a face is detected, otherwise ear).
- **Statistics:** Wilson 95 % intervals, exact McNemar test, paired percentile bootstrap (100,000 resamples, NumPy seed 20261207), leave-one-out sensitivity, ceilings, ear-availability sensitivity.

## Repository layout

```
src/
  face_baseline/    apply_occlusion.py, evaluate_arcface.py (LFW pilot)
  ear_baseline/     extract_ear_embedding.py, verify_embeddings.py
  ear_training/     01_prepare_dataset_earvn.py, 02_train_mobilenetv3_earvn.py, 03_train_resnet50_earvn.py
  fusion/           extract_baza_real_embeddings.py
                    evaluate_fusion.py        # early / late / mixed fusion (exploratory)
                    evaluate_policies.py      # the four policies of the paper + per-probe export
  analysis/         stats_from_per_probe.py   # Tables 2-7 statistics from the per-probe file
                    make_figures.py           # Figures 1-3
results/
  per_probe_pct_75_anonymised.csv   # shuffled, no identities or labels
  stats_pct_75.json                 # output of stats_from_per_probe.py
  figures/                          # fig1-fig3
  README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The InsightFace `buffalo_l` models download automatically on first run to `~/.insightface/models/`.

## Reproduce

Reproducing the statistics, tables and figures needs only the anonymised file in this repository:

```bash
python src/analysis/stats_from_per_probe.py --csv results/per_probe_pct_75_anonymised.csv --out results/stats_pct_75.json
python src/analysis/make_figures.py --csv results/per_probe_pct_75_anonymised.csv --stats results/stats_pct_75.json --out-dir results/figures
```

Re-running the whole pipeline requires your own paired face+ear photographs:

```bash
# 1) Ear model on EarVN1.0
python src/ear_training/01_prepare_dataset_earvn.py --images-dir path/to/EarVN1.0/Images --max-per-class 60
python src/ear_training/02_train_mobilenetv3_earvn.py --epochs 20 --batch-size 16 --lr 1e-4

# 2) Face baseline on LFW (pilot)
python src/face_baseline/evaluate_arcface.py   # see script for --lfw-dir / --pairs

# 3) Embeddings and the four policies on the paired set
python src/fusion/extract_baza_real_embeddings.py --baza-real-root path/to/paired_dataset \
    --ear-checkpoint path/to/mobilenetv3_earvn_best.pt --out-dir results/baza_real
python src/fusion/evaluate_policies.py --embeddings-dir results/baza_real --pct 75 \
    --export results/per_probe_pct_75_anonymised.csv --anonymise
```

The trained ear checkpoint (`mobilenetv3_earvn_best.pt`) is attached to the GitHub release of this repository.

## Headline result (75 % lower-face occlusion, 106 probes)

| Policy | Correct | Rank-1 |
|---|---|---|
| Face only | 29 | 27.36 % |
| Ear only | 54 | 50.94 % |
| Face-first cascade | 70 | 66.04 % |
| Fusion with fallback | 71 | 66.98 % |

Faces were detected in 32 of 106 probes. Ear fallback recovered 41 of the 74 probes without a detected face. Fusion versus cascade differs on three probes (2 gains, 1 loss; exact McNemar p = 1.00), so an additional benefit of score fusion is not established. See `results/README.md`.

## Windows note

On Windows paths with non-ASCII characters, `cv2.imread`/`imwrite` can silently fail; the scripts use `np.fromfile` + `cv2.imdecode` / `tofile` to avoid this.

## License and citation

MIT (see `LICENSE`). If you use this code, please cite the paper and the Zenodo archive of the release you used.
