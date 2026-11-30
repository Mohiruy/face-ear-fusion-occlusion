# Ear baseline

Ear-only identification used as one modality of the fusion system.

- **Model:** MobileNetV3-Small trained on EarVN1.0 (see `../ear_training/`).
- **Embedding:** the output of the layer before the final classification layer
  is used as the ear feature vector (1024-d) for fusion.

## Files

- `extract_ear_embedding.py` — load a trained checkpoint and produce an
  embedding for an ear image (used by the fusion stage).
- `verify_embeddings.py` — quick Rank-1 sanity check of the ear embeddings on
  a held-out set.

## Usage

```bash
python extract_ear_embedding.py --checkpoint path/to/mobilenetv3_earvn_best.pt --image path/to/ear.jpg
python verify_embeddings.py --checkpoint path/to/mobilenetv3_earvn_best.pt --data-dir path/to/ear_test
```

The checkpoint is produced by `../ear_training/02_train_mobilenetv3_earvn.py`.
AMI Ear Database can also be used as a controlled-condition ear reference.
