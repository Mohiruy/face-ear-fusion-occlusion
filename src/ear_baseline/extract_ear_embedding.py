"""
Ear-only: mavjud (allaqachon o'qitilgan) MobileNetV3 checkpoint'idan
EMBEDDING (feature vector) chiqarish.

Bu — qayta o'qitish emas, balki `02_train_mobilenetv3_earvn.py` (yoki AMI
versiyasi) natijasida saqlangan `*.pt` checkpoint'ni olib, uning oxirgi
klassifikatsiya qatlamidan OLDINGI 1024-o'lchamli vektorni "quloq
embeddingi" sifatida ishlatishga imkon beradi. Aynan shu embedding
keyinchalik fuzion (early/late/mixed) uchun kerak bo'ladi — yuz
embeddingi (ArcFace, 512-o'lcham) bilan birlashtiriladi.

Ishlatilishi (bitta rasm):
    python extract_ear_embedding.py --checkpoint "path/to/mobilenetv3_earvn_best.pt" \
        --image "yoldagi_rasm.jpg"

Ishlatilishi (butun papka, ImageFolder tuzilmasi: <root>/<subyekt>/*.jpg):
    python extract_ear_embedding.py --checkpoint ".../mobilenetv3_earvn_best.pt" \
        --images-root "../../EarVN1.0 dataset/Ear_Identification_NN/dataset/test" \
        --out embeddings_earvn_test.csv
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def load_embedder(checkpoint_path: str, device: torch.device):
    """Checkpoint'ni yuklaydi va oxirgi Linear qatlamini Identity bilan
    almashtirib, embedding chiqaruvchi modelga aylantiradi."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    classes = ckpt["classes"]
    num_classes = len(classes)

    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    model.load_state_dict(ckpt["model_state"])

    # Klassifikatsiya qatlamini olib tashlab, 1024-o'lchamli embedding chiqaramiz
    model.classifier[-1] = nn.Identity()
    model.to(device)
    model.eval()
    return model, classes


@torch.no_grad()
def embed_image(model: nn.Module, device: torch.device, image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    x = TRANSFORM(img).unsqueeze(0).to(device)
    emb = model(x).squeeze(0).cpu().numpy()
    return emb


def embed_folder(model: nn.Module, device: torch.device, images_root: str) -> pd.DataFrame:
    """<images_root>/<subyekt>/*.jpg tuzilmasidagi barcha rasmlarni embedding'ga aylantiradi."""
    rows = []
    subjects = sorted(d for d in os.listdir(images_root) if os.path.isdir(os.path.join(images_root, d)))
    for subj in subjects:
        paths = sorted(glob.glob(os.path.join(images_root, subj, "*")))
        for p in paths:
            try:
                emb = embed_image(model, device, p)
            except Exception as e:  # noqa: BLE001 - buzuq faylni o'tkazib yuborish
                print(f"[ogohlantirish] {p}: {e}")
                continue
            rows.append({"path": p, "subject": subj, **{f"e{i}": v for i, v in enumerate(emb)}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", help="Bitta rasm yo'li (tezkor tekshirish uchun)")
    ap.add_argument("--images-root", help="<root>/<subyekt>/*.jpg tuzilmasidagi papka")
    ap.add_argument("--out", default="embeddings.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_embedder(args.checkpoint, device)
    print(f"Checkpoint yuklandi: {len(classes)} klass, embedding o'lchami=1024, qurilma={device}")

    if args.image:
        emb = embed_image(model, device, args.image)
        print(f"Embedding shakli: {emb.shape}")
        print(emb[:10], "...")
    elif args.images_root:
        df = embed_folder(model, device, args.images_root)
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"{len(df)} ta embedding saqlandi: {args.out}")
    else:
        print("--image yoki --images-root dan birini bering.")


if __name__ == "__main__":
    main()
