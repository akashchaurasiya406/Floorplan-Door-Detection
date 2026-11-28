# Floor-Plan Door & Window Detection

Detects and counts **doors** and **windows** on architectural floor plans with a YOLOv8s model fine-tuned on
[CubiCasa5K](https://github.com/CubiCasa/CubiCasa5k) (about 5,000 annotated floor plans). It is a first step toward
automated quantity takeoff, where you count elements on a drawing and price them.

![Sample prediction](assets/sample_prediction.jpg)

## Results (held-out test split, 400 plans)

| Class  | mAP@50 | mAP@50-95 |
|--------|--------|-----------|
| door   | 0.960  | 0.830     |
| window | 0.920  | 0.634     |
| **all**| **0.940** | **0.732** |

Precision 0.929, recall 0.872. Trained for 40 epochs at 1024 px on an RTX 3050 laptop GPU (4 GB).

![Training curves](assets/training_curves.png)

## Pipeline

1. **`prepare_cubicasa.py`** converts the SVG annotations to YOLO labels:
   - takes each `Door`/`Window` group and builds its bounding box, **including the door swing arc** (parsed from
     the relative SVG path), because on a drawing a door is the opening plus its arc;
   - uses `F1_scaled.png`, whose pixel space matches the SVG coordinates (`F1_original.png` does not);
   - **crops multi-plan sheets to the annotated plan.** Many sheets show several plans but only one is labelled,
     and leaving the others in would teach the model that real doors are background;
   - keeps the official train/val/test splits: 4,197 / 400 / 400 images, about 78k boxes.
2. **`visualize_labels.py`** draws the labels on random images so you can check the conversion by eye.
3. **`train.py`** fine-tunes YOLOv8s at 1024 px, because doors are small objects. Augmentations suit line
   drawings: flips, no hue or saturation jitter, and mosaic turned off for the last 5 epochs. Resume with
   `--resume`.
4. **`evaluate.py`** reports mAP, precision and recall per class on the test split and writes
   `runs/test_metrics.json`.
5. **`app.py`** is a Gradio demo. Upload a PNG, JPG or PDF page and get the annotated plan plus a door/window
   count table.

## Run it

```bash
# Use the official python.org Python (3.10-3.13)
py -3.13 -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Demo with the included trained weights
python app.py

# Reproduce training
# Download CubiCasa5K (~5.5 GB) from https://zenodo.org/records/2613548 and unzip into data/cubicasa5k
python prepare_cubicasa.py --src data/cubicasa5k --dst data/yolo
python visualize_labels.py
python train.py --epochs 40
python evaluate.py
```

On machines with 8 GB of RAM, keep `--workers 0` or `--workers 1`. Each dataloader worker on Windows loads its own
copy of PyTorch.

## Next steps

- Add more symbol classes (stairs, sanitary fixtures, electrical symbols) for a fuller takeoff.
- Run tiled inference on full-size construction sheets (A0/A1 at 300 DPI).
- Multiply the counts by unit prices to produce a rough cost estimate.

Built with AI coding tools (Claude Code).
