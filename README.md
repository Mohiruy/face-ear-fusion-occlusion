[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24713084.svg)](https://doi.org/10.5281/zenodo.24713084)

# Person Identification under Lower-Face Occlusion via Face–Ear Fusion

Reproduction and extension study of person identification under occlusion using **face** and **ear** modalities. The pipeline builds a face baseline (ArcFace), an ear baseline (MobileNetV3-Small trained on EarVN1.0), and combines them with **early / late / mixed fusion**, evaluated as lower-face occlusion increases.

> **Note on data.** No images, embeddings, or personal/biometric data are included in this repository. All subject photographs and the paired face–ear dataset are withheld for privacy reasons. The code expects you to supply your own data at the paths shown in each script's usage string.

## Method summary

- **Face:** InsightFace `buffalo_l` (SCRFD-10GF detector + ResNet-50 ArcFace), 512-d embedding.
- **Ear:** MobileNetV3-Small, trained on EarVN1.0 (164 subjects); the 1024-d output before the final linear layer is used as the embedding.
- **Occlusion:** the lower *p%* of the detected face box is covered with a (30,30,30) rectangle, then the face is re-detected.
- **Fusion:** early (concatenate L2-normalized vectors) and late (0.5·s_face + 0.5·s_ear). If the face is not detected, the system falls back to ear only.
- **Protocol:** gallery = clean face + left ear; probe = occluded face + right ear. All methods are scored over the same full population; for face-only, a missed face detection counts as an error (not dropped).

## Repository layout

```
src/
  face_baseline/
    apply_occlusion.py          # lower-face occlusion (named regions + exact pct_0/25/50/75)
    evaluate_arcface.py         # LFW face baseline (10-fold), ArcFace + occlusion
  ear_baseline/
    extract_ear_embedding.py    # ear embedding from a trained checkpoint
    verify_embeddings.py        # Rank-1 sanity check for ear embeddings
    README.md
  ear_training/
    01_prepare_dataset_earvn.py # split EarVN1.0 into train/test
    02_train_mobilenetv3_earvn.py  # primary ear model (paper)
    03_train_resnet50_earvn.py  # alternative backbone (optional)
  fusion/
    extract_baza_real_embeddings.py  # face+ear embeddings for the paired set
    evaluate_fusion.py          # face-only / ear-only / early / late / mixed fusion
    README.md
results/
  README.md                     # headline numbers (tables only, no data)
requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The InsightFace `buffalo_l` models download automatically on first run to `~/.insightface/models/`.

## Reproduce

```bash
# 1) Train the ear model on EarVN1.0
python src/ear_training/01_prepare_dataset_earvn.py --images-dir path/to/EarVN1.0/Images
python src/ear_training/02_train_mobilenetv3_earvn.py --epochs 20 --batch-size 16 --lr 1e-4

# 2) Face baseline on LFW with increasing occlusion
python src/face_baseline/evaluate_arcface.py   # see script for --lfw-dir / --pairs

# 3) Fusion on the paired face+ear set
python src/fusion/extract_baza_real_embeddings.py \
    --baza-real-root path/to/paired_dataset \
    --ear-checkpoint path/to/mobilenetv3_earvn_best.pt \
    --out-dir results/baza_real
python src/fusion/evaluate_fusion.py \
    --embeddings-dir results/baza_real \
    --out results/baza_real_fusion_results.csv
```

## Headline result (75% lower-face occlusion)

Fusion (66.98%) > Ear-only (50.94%) > Face-only (27.36%) — see `results/README.md`.

## Windows note

On Windows paths with non-ASCII characters, `cv2.imread`/`imwrite` can silently fail; the scripts use `np.fromfile` + `cv2.imdecode` / `tofile` to avoid this.

## License / citation

Add your preferred license (e.g. MIT) and citation once the paper is published.
