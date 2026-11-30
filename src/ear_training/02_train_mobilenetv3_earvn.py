"""
2-QADAM (EarVN1.0 versiyasi): Quloq tasviri asosida SHAXSNI
IDENTIFIKATSIYALASH — MobileNetV3-Small (transfer learning).

Bu skript AMI uchun yozilgan 02_train_mobilenetv3.py bilan BIR XIL
usulni ishlatadi, faqat: (1) standart epoch soni kamroq (10, chunki
EarVN1.0 ancha katta va CPU'da sekinroq o'qiydi), (2) chiqish fayllari
"earvn" nomi bilan saqlanadi — shunday qilib ikkala dataset natijasi
bir-birini ustidan yozib yubormaydi.

Ishlatilishi:
    python 02_train_mobilenetv3_earvn.py [--epochs 10] [--batch-size 16]
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")
OUT_DIR = os.path.join(SCRIPT_DIR, "natijalar")
MODEL_NAME = "mobilenetv3_earvn_best.pt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_loaders(batch_size):
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.3),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "train"), transform=train_tf)
    test_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "test"), transform=test_tf)
    assert train_ds.classes == test_ds.classes, "train/test klass ro'yxatlari mos kelmadi!"

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader, train_ds.classes


def build_model(num_classes):
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def evaluate(model, loader, device, criterion):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            loss_sum += loss.item() * x.size(0)
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += x.size(0)
    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    if not os.path.isdir(DATASET_DIR):
        print(f"[XATO] Dataset topilmadi: {DATASET_DIR}")
        print("Avval 01_prepare_dataset_earvn.py skriptini ishga tushiring.")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Qurilma: {device}\n")

    train_loader, test_loader, classes = get_loaders(args.batch_size)
    num_classes = len(classes)
    print(f"Klasslar (subyektlar) soni: {num_classes}")
    print(f"Train tasvirlar: {len(train_loader.dataset)} | Test tasvirlar: {len(test_loader.dataset)}\n")

    model = build_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)

        scheduler.step()
        train_loss, train_acc = loss_sum / total, correct / total
        test_loss, test_acc = evaluate(model, test_loader, device, criterion)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({"model_state": model.state_dict(), "classes": classes},
                       os.path.join(OUT_DIR, MODEL_NAME))
            marker = "  <- eng yaxshi natija, saqlandi"

        elapsed_so_far = time.time() - t0
        print(f"[{epoch:2d}/{args.epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
              f"| test_loss={test_loss:.4f} test_acc={test_acc:.3f}"
              f" | ({elapsed_so_far/60:.1f} daqiqa o'tdi){marker}")

    elapsed = time.time() - t0
    print(f"\nJami o'qitish vaqti: {elapsed/60:.1f} daqiqa")
    print(f"ENG YAXSHI TEST ANIQLIGI: {best_acc*100:.2f}%")
    print(f"Model saqlandi: {os.path.join(OUT_DIR, MODEL_NAME)}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        epochs_range = range(1, args.epochs + 1)
        axes[0].plot(epochs_range, history["train_loss"], label="train")
        axes[0].plot(epochs_range, history["test_loss"], label="test")
        axes[0].set_title("Loss (xato)")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs_range, history["train_acc"], label="train")
        axes[1].plot(epochs_range, history["test_acc"], label="test")
        axes[1].set_title("Aniqlik (accuracy)")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.suptitle(f"MobileNetV3-Small — EarVN1.0 (eng yaxshi test aniqligi: {best_acc*100:.1f}%)")
        plt.tight_layout()
        curve_path = os.path.join(OUT_DIR, "training_curve_earvn.png")
        plt.savefig(curve_path, dpi=130)
        print(f"Trening grafigi saqlandi: {curve_path}")
    except ImportError:
        print("[Ma'lumot] matplotlib topilmadi, grafik chizilmadi (bu xato emas).")


if __name__ == "__main__":
    main()
