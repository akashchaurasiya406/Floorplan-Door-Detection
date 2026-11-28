"""Fine-tune YOLOv8 for door/window detection on floor plans.

Defaults fit a 4 GB laptop GPU (RTX 3050). On Colab/T4 use --batch 16.
Usage: python train.py --epochs 40
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=1024)  # doors are small; keep resolution high
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=1,
                    help="dataloader workers; each loads its own torch copy, keep low on 8 GB RAM machines")
    ap.add_argument("--resume", nargs="?", const="runs/door_window/weights/last.pt", default=None,
                    help="resume from a last.pt checkpoint")
    a = ap.parse_args()

    if a.resume:
        YOLO(a.resume).train(resume=True, workers=a.workers)
        return

    YOLO(a.model).train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
        # Absolute path: Ultralytics >=8.4 otherwise nests relative projects under its global runs_dir.
        project=str(Path("runs").resolve()), name="door_window", exist_ok=True,
        workers=a.workers, patience=15, cache=False, amp=True,
        # Floor plans are line drawings: no hue/saturation jitter; flips are valid.
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, fliplr=0.5, flipud=0.5, degrees=0.0, mosaic=1.0,
        close_mosaic=5,
    )


if __name__ == "__main__":
    main()
