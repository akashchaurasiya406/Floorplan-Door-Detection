"""Evaluate the trained model on the held-out test split and print mAP per class.

Usage: python evaluate.py --weights weights/door_window_yolov8s.pt
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/door_window_yolov8s.pt")
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    m = YOLO(a.weights).val(data=a.data, split="test", imgsz=a.imgsz, batch=2, plots=True,
                            workers=a.workers, project=str(Path("runs").resolve()),
                            name="test_eval", exist_ok=True)
    res = {
        "mAP50": round(float(m.box.map50), 4),
        "mAP50-95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "per_class_mAP50": {m.names[c]: round(float(v), 4) for c, v in zip(m.box.ap_class_index, m.box.ap50)},
        "per_class_mAP50-95": {m.names[c]: round(float(v), 4) for c, v in zip(m.box.ap_class_index, m.box.ap)},
    }
    print(json.dumps(res, indent=2))
    Path("runs").mkdir(exist_ok=True)
    Path("runs/test_metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
