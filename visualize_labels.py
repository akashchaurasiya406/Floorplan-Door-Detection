"""Draw YOLO labels on a few images to sanity-check the SVG -> YOLO conversion.

Usage: python visualize_labels.py --data data/yolo --split train --n 5
"""
import argparse
import random
from pathlib import Path

import cv2

COLORS = {0: (0, 0, 255), 1: (255, 128, 0)}  # door=red, window=blue

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/yolo")
ap.add_argument("--split", default="train")
ap.add_argument("--n", type=int, default=5)
a = ap.parse_args()

imgs = sorted((Path(a.data) / "images" / a.split).glob("*.jpg"))
out = Path("runs/label_check")
out.mkdir(parents=True, exist_ok=True)
for p in random.sample(imgs, min(a.n, len(imgs))):
    img = cv2.imread(str(p))
    H, W = img.shape[:2]
    lbl = Path(a.data) / "labels" / a.split / f"{p.stem}.txt"
    for line in lbl.read_text().splitlines():
        c, x, y, w, h = line.split()
        c, x, y, w, h = int(c), float(x) * W, float(y) * H, float(w) * W, float(h) * H
        cv2.rectangle(img, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), COLORS[c], 2)
    cv2.imwrite(str(out / p.name), img)
print(f"wrote {out}")
