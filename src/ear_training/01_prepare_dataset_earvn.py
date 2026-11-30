"""
1-QADAM (EarVN1.0 versiyasi): to'liq EarVN1.0 datasetini shaxsni
identifikatsiyalash uchun tayyorlash.

AMI'dan farqi: EarVN1.0'da tasvirlar allaqachon papka-papka qilib
ajratilgan (Images/<id>.<Ism>/<id> (<raqam>).jpg), lekin AMI'dagi kabi
rakurs nomlari (front/left/...) yo'q — shuning uchun bu yerda TRAIN/TEST
bo'linishi tasodifiy (random), har bir subyekt uchun alohida-alohida
(stratified) qilinadi: har bir subyektning tasvirlari 80% train / 20% test
ga bo'linadi.

Diqqat — MUHIM AMALIY QARIOR: to'liq dataset 164 subyekt / 28,412 tasvirdan
iborat. Bularning barchasida CPU'da (video karta bo'lmagan kompyuterda)
o'qitish soatlab vaqt olishi mumkin. Shuning uchun standart holatda har bir
subyektdan ENG KO'PI BILAN 30 ta tasvir olinadi (--max-per-class bilan
o'zgartirish mumkin) — bu ham vaqtni oqilona ushlab turadi, ham 164 klassli
klassifikatsiya uchun yetarli miqdordir.

Ishlatilishi:
    python 01_prepare_dataset_earvn.py [--max-per-class 30] [--test-ratio 0.2]

(EarVN1.0'ning "Images" papkasi shu skript joylashgan joydan BIR DARAJA
YUQORIDA deb taxmin qilinadi — ya'ni "EarVN1.0 dataset" papkasida. Agar
boshqa joyda bo'lsa --images-dir bilan ko'rsating.)
"""

import argparse
import os
import random
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGES_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "Images")
DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")

IMG_EXTS = (".jpg", ".jpeg", ".png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR,
                         help="EarVN1.0'ning 'Images' papkasi (ichida 001.Ism, 002.Ism, ... bo'lishi kerak)")
    parser.add_argument("--max-per-class", type=int, default=30,
                         help="Har bir subyektdan olinadigan MAKSIMAL tasvir soni (vaqtni tejash uchun)")
    parser.add_argument("--test-ratio", type=float, default=0.2,
                         help="Har bir subyektning qancha qismi TEST uchun ajratilsin (standart: 0.2 = 20%%)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.path.isdir(args.images_dir):
        print(f"[XATO] Images papkasi topilmadi: {args.images_dir}")
        print("--images-dir orqali to'g'ri yo'lni ko'rsating, masalan:")
        print(r'  python 01_prepare_dataset_earvn.py --images-dir "path/to/EarVN1.0/Images"')
        return

    random.seed(args.seed)

    if os.path.isdir(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    os.makedirs(os.path.join(DATASET_DIR, "train"), exist_ok=True)
    os.makedirs(os.path.join(DATASET_DIR, "test"), exist_ok=True)

    subjects = sorted(
        d for d in os.listdir(args.images_dir)
        if os.path.isdir(os.path.join(args.images_dir, d))
    )
    if not subjects:
        print(f"[XATO] {args.images_dir} papkasida subyekt papkalari topilmadi.")
        return

    n_train_total = n_test_total = 0
    per_class_counts = []

    for subj in subjects:
        subj_dir = os.path.join(args.images_dir, subj)
        files = [f for f in os.listdir(subj_dir) if f.lower().endswith(IMG_EXTS)]
        if not files:
            continue
        random.shuffle(files)
        files = files[:args.max_per_class]

        n_test = max(1, round(len(files) * args.test_ratio))
        test_files = files[:n_test]
        train_files = files[n_test:]

        train_dest = os.path.join(DATASET_DIR, "train", subj)
        test_dest = os.path.join(DATASET_DIR, "test", subj)
        os.makedirs(train_dest, exist_ok=True)
        os.makedirs(test_dest, exist_ok=True)

        for f in train_files:
            shutil.copy2(os.path.join(subj_dir, f), os.path.join(train_dest, f))
        for f in test_files:
            shutil.copy2(os.path.join(subj_dir, f), os.path.join(test_dest, f))

        n_train_total += len(train_files)
        n_test_total += len(test_files)
        per_class_counts.append(len(train_files) + len(test_files))

    print("\n--- HISOBOT ---")
    print(f"Subyektlar (klasslar) soni: {len(subjects)}")
    print(f"Har bir subyektdan olingan (max-per-class={args.max_per_class}) o'rtacha tasvir: "
          f"{sum(per_class_counts)/len(per_class_counts):.1f}")
    print(f"TRAIN uchun jami tasvir: {n_train_total}")
    print(f"TEST  uchun jami tasvir: {n_test_total}")
    print(f"Dataset saqlandi: {DATASET_DIR}")
    print(f"\nTaxminiy o'qitish vaqti (CPU, MobileNetV3, 10 epoch): "
          f"~{n_train_total*10*0.085/60:.0f} daqiqa (kompyuteringizga qarab farq qilishi mumkin)")


if __name__ == "__main__":
    main()
