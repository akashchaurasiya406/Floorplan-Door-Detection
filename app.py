"""Gradio demo: upload a floor plan image or PDF page, get doors/windows detected and counted.

Usage: python app.py   (set WEIGHTS env var to override the model path)
"""
import os

import gradio as gr
import numpy as np
import pymupdf as fitz
from ultralytics import YOLO

WEIGHTS = os.environ.get("WEIGHTS", "weights/door_window_yolov8s.pt")
model = YOLO(WEIGHTS)


def load_input(file_path: str) -> np.ndarray:
    if file_path.lower().endswith(".pdf"):
        page = fitz.open(file_path)[0]
        pix = page.get_pixmap(dpi=150)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        return img[:, :, :3]
    import cv2
    return cv2.cvtColor(cv2.imread(file_path), cv2.COLOR_BGR2RGB)


def detect(file, conf):
    img = load_input(file)
    r = model.predict(img, imgsz=1024, conf=conf, verbose=False)[0]
    counts = {name: 0 for name in model.names.values()}
    for c in r.boxes.cls.tolist():
        counts[model.names[int(c)]] += 1
    annotated = r.plot()[:, :, ::-1]  # BGR -> RGB
    table = [[k, v] for k, v in counts.items()]
    return annotated, table


demo = gr.Interface(
    fn=detect,
    inputs=[gr.File(label="Floor plan (PNG/JPG/PDF)", file_types=["image", ".pdf"], type="filepath"),
            gr.Slider(0.05, 0.9, value=0.35, step=0.05, label="Confidence threshold")],
    outputs=[gr.Image(label="Detections"), gr.Dataframe(headers=["Element", "Count"], label="Takeoff")],
    title="Floor-Plan Door & Window Detector",
    description="YOLOv8 fine-tuned on CubiCasa5K. Upload a floor plan to detect and count doors and windows.",
)

if __name__ == "__main__":
    demo.launch()
