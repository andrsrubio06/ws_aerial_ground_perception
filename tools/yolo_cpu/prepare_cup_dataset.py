#!/usr/bin/env python3
"""Prepare Kaggle cup dataset for YOLO training (remap class id)."""
import argparse
import random
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="datasets/kaggle_cup/raw/cup")
    ap.add_argument("--out-dir", default="datasets/cup_yolo")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--class-id", type=int, default=31, help="source class id in labels")
    ap.add_argument("--remap-id", type=int, default=0, help="target class id")
    ap.add_argument("--class-name", default="cup")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_absolute():
        raw_dir = (base / raw_dir).resolve()
    labels_dir = raw_dir / "labels"
    if not raw_dir.exists() or not labels_dir.exists():
        raise SystemExit(f"raw_dir or labels missing: {raw_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (base / out_dir).resolve()
    img_train = out_dir / "images" / "train"
    img_val = out_dir / "images" / "val"
    lab_train = out_dir / "labels" / "train"
    lab_val = out_dir / "labels" / "val"
    for p in (img_train, img_val, lab_train, lab_val):
        p.mkdir(parents=True, exist_ok=True)

    images = sorted([p for p in raw_dir.glob("*.jpg") if p.is_file()])
    pairs = []
    for img in images:
        lbl = labels_dir / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
    if not pairs:
        raise SystemExit("no image/label pairs found")

    random.seed(args.seed)
    random.shuffle(pairs)
    n_val = int(len(pairs) * args.val_ratio)
    val_pairs = set(pairs[:n_val])

    def remap_label(src, dst):
        lines = []
        for line in src.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            parts[0] = str(args.remap_id) if int(parts[0]) == args.class_id else parts[0]
            lines.append(" ".join(parts))
        dst.write_text("\n".join(lines) + "\n")

    for img, lbl in pairs:
        if (img, lbl) in val_pairs:
            shutil.copy2(img, img_val / img.name)
            remap_label(lbl, lab_val / lbl.name)
        else:
            shutil.copy2(img, img_train / img.name)
            remap_label(lbl, lab_train / lbl.name)

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {out_dir}",
            "train: images/train",
            "val: images/val",
            f"nc: 1",
            f"names: ['{args.class_name}']",
        ]) + "\n"
    )

    print(f"Prepared: {out_dir}")
    print(f"Train: {len(pairs) - n_val} Val: {n_val}")
    print(f"data.yaml: {data_yaml}")


if __name__ == "__main__":
    main()
