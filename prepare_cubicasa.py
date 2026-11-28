"""Convert CubiCasa5K floor plans (SVG annotations) into YOLO detection format.

CubiCasa5K layout:  <root>/{train,val,test}.txt  and  <root>/<subset>/<id>/{F1_scaled.png, model.svg}
Each door/window in model.svg is a <g class="Door ..."> / <g class="Window ..."> containing polygons.
We take the bounding box of all points in that group.

Usage:
    python prepare_cubicasa.py --src data/cubicasa5k --dst data/yolo --imgsz 1280
"""
import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

CLASSES = {"Door": 0, "Window": 1}
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def strip_ns(tag: str) -> str:
    return tag.split("}")[-1]


PATH_TOK = re.compile(r"[MmLlQqZzHhVv]|-?\d+(?:\.\d+)?(?:e-?\d+)?")
ARITY = {"m": 2, "l": 2, "q": 4, "h": 1, "v": 1}


def path_points(d: str) -> list[tuple[float, float]]:
    """End and control points of an SVG path (M/L/Q/H/V/Z, absolute or relative).
    Door swing arcs are drawn as `M x,y q ... l ... Z`; quadratic control points bound the arc."""
    toks, pts = PATH_TOK.findall(d), []
    x = y = 0.0
    i, cmd = 0, None
    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                continue
        if cmd is None or cmd in "Zz":
            i += 1
            continue
        n = ARITY[cmd.lower()]
        if i + n > len(toks):
            break
        v = [float(t) for t in toks[i:i + n]]
        i += n
        rel = cmd.islower()
        lc = cmd.lower()
        if lc == "h":
            x = x + v[0] if rel else v[0]
        elif lc == "v":
            y = y + v[0] if rel else v[0]
        elif lc == "q":
            cx, cy = (x + v[0], y + v[1]) if rel else (v[0], v[1])
            pts.append((cx, cy))
            x, y = (x + v[2], y + v[3]) if rel else (v[2], v[3])
        else:  # m / l
            x, y = (x + v[0], y + v[1]) if rel else (v[0], v[1])
            if cmd == "m":
                cmd = "l"  # implicit lineto after moveto
            elif cmd == "M":
                cmd = "L"
        pts.append((x, y))
    return pts


def points_of(el) -> list[tuple[float, float]]:
    """Collect all coordinates from polygon/polyline/rect/line/path children."""
    pts = []
    for node in el.iter():
        tag = strip_ns(node.tag)
        if tag in ("polygon", "polyline") and node.get("points"):
            nums = [float(n) for n in NUM.findall(node.get("points"))]
            pts += list(zip(nums[0::2], nums[1::2]))
        elif tag == "rect":
            x, y = float(node.get("x", 0)), float(node.get("y", 0))
            w, h = float(node.get("width", 0)), float(node.get("height", 0))
            pts += [(x, y), (x + w, y + h)]
        elif tag == "path" and node.get("d"):
            pts += path_points(node.get("d"))
        elif tag == "line":
            pts += [(float(node.get("x1", 0)), float(node.get("y1", 0))),
                    (float(node.get("x2", 0)), float(node.get("y2", 0)))]
    return pts


def parse_svg(svg_path: Path):
    root = ET.parse(svg_path).getroot()
    # Only floor 1 is drawn in F1_scaled.png; multi-floor SVGs also contain Floor-2 etc.
    floor1 = next((g for g in root.iter() if "Floor-1" in (g.get("class") or "").split()), root)
    boxes = []
    for g in floor1.iter():
        if strip_ns(g.tag) != "g":
            continue
        cls = (g.get("class") or "").split()
        if not cls or cls[0] not in CLASSES:
            continue
        pts = points_of(g)
        if len(pts) < 2:
            continue
        xs, ys = zip(*pts)
        boxes.append((CLASSES[cls[0]], min(xs), min(ys), max(xs), max(ys)))

    # Extent of the annotated plan, from its walls. Many sheets hold several plans but only one is
    # labelled, so we crop to this region to avoid unlabelled doors becoming false "background".
    wall_pts = []
    for g in floor1.iter():
        if strip_ns(g.tag) == "g" and (g.get("class") or "").split()[:1] == ["Wall"]:
            for node in g:
                if strip_ns(node.tag) == "polygon" and node.get("points"):
                    nums = [float(n) for n in NUM.findall(node.get("points"))]
                    wall_pts += list(zip(nums[0::2], nums[1::2]))
    pts = wall_pts + [(b[1], b[2]) for b in boxes] + [(b[3], b[4]) for b in boxes]
    extent = None
    if pts:
        xs, ys = zip(*pts)
        extent = (min(xs), min(ys), max(xs), max(ys))
    return boxes, extent


def convert(src: Path, dst: Path, imgsz: int):
    stats = {}
    for split in ("train", "val", "test"):
        list_file = src / f"{split}.txt"
        if not list_file.exists():
            print(f"skip {split}: {list_file} missing")
            continue
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        for rel in list_file.read_text().split():
            folder = src / rel.strip("/")
            # SVG coordinates are in F1_scaled.png pixel space (verified visually; the SVG
            # width/height attributes and F1_original.png do NOT match them).
            img_path, svg_path = folder / "F1_scaled.png", folder / "model.svg"
            if not (img_path.exists() and svg_path.exists()):
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            try:
                boxes, extent = parse_svg(svg_path)
            except ET.ParseError:
                continue
            if extent is None:
                continue
            # Crop to the annotated plan with a 4% margin.
            H0, W0 = img.shape[:2]
            ex0, ey0, ex1, ey1 = extent
            m = 0.04 * max(ex1 - ex0, ey1 - ey0)
            cx0, cy0 = int(max(0, ex0 - m)), int(max(0, ey0 - m))
            cx1, cy1 = int(min(W0, ex1 + m)), int(min(H0, ey1 + m))
            if cx1 - cx0 < 32 or cy1 - cy0 < 32:
                continue
            img = img[cy0:cy1, cx0:cx1]
            boxes = [(c, x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0) for c, x0, y0, x1, y1 in boxes]
            H, W = img.shape[:2]
            sx = sy = 1.0

            # Downscale huge plans so the dataset fits on disk / trains fast; labels are normalised anyway.
            scale = min(1.0, imgsz * 2 / max(H, W))
            if scale < 1.0:
                img = cv2.resize(img, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)

            name = rel.strip("/").replace("/", "_")
            lines = []
            for c, x0, y0, x1, y1 in boxes:
                x0, x1 = max(0, x0 * sx), min(W, x1 * sx)
                y0, y1 = max(0, y0 * sy), min(H, y1 * sy)
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                lines.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                             f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            cv2.imwrite(str(dst / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (dst / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
            n_img += 1
            n_box += len(lines)
        stats[split] = (n_img, n_box)
        print(f"{split}: {n_img} images, {n_box} boxes")

    (dst / "data.yaml").write_text(
        f"path: {dst.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: door\n  1: window\n")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/cubicasa5k")
    ap.add_argument("--dst", default="data/yolo")
    ap.add_argument("--imgsz", type=int, default=1024)
    a = ap.parse_args()
    convert(Path(a.src), Path(a.dst), a.imgsz)
