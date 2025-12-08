#!/usr/bin/env python3
"""
Scan data/frames and create CSV files train.csv, val.csv, test.csv
CSV columns: path,label
label: 0 for real, 1 for fake
"""

import csv
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

ROOT = Path(__file__).resolve().parents[1]
FRAMES_DIR = ROOT / "data" / "frames"
OUT_DIR = ROOT / "data"

def gather_image_paths():
    items = []
    for label, val in [("real", 0), ("fake", 1)]:
        d = FRAMES_DIR / label
        if not d.exists():
            continue
        for p in d.glob("*.jpg"):
            items.append((str(p.resolve()), val))
    return items

def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerows(rows)

def main(seed=42, test_size=0.1, val_size=0.1):
    random.seed(seed)
    items = gather_image_paths()
    if not items:
        print("No frames found. Run extract_frames.py first.")
        return
    paths, labels = zip(*items)
    train_paths, test_paths, train_labels, test_labels = train_test_split(paths, labels, test_size=test_size, random_state=seed, stratify=labels)
    train_paths, val_paths, train_labels, val_labels = train_test_split(train_paths, train_labels, test_size=val_size/(1-test_size), random_state=seed, stratify=train_labels)

    write_csv(list(zip(train_paths, train_labels)), OUT_DIR / "train.csv")
    write_csv(list(zip(val_paths, val_labels)), OUT_DIR / "val.csv")
    write_csv(list(zip(test_paths, test_labels)), OUT_DIR / "test.csv")
    print("Created train.csv, val.csv, test.csv in data/")

if __name__ == "__main__":
    main()
