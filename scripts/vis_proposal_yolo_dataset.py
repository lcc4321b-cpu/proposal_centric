#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Visualize the converted proposal-centric dataset (images + YOLO labels).

Expected dataset layout (your converted output):
  <dataset_root>/
    train/
      scene-xxxx/
        images/*.jpg
        labels/*.txt
    val/
      scene-yyyy/
        images/*.jpg
        labels/*.txt

Each label line: class_id cx cy w h (all normalized to [0,1]).

Usage examples:
  python scripts/vis_proposal_yolo_dataset.py --dataset_root /path/to/out_proposal_yolo --split train --num_samples 50
  python scripts/vis_proposal_yolo_dataset.py --dataset_root /path/to/out_proposal_yolo --split val --scene scene-0061 --show
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2


# Default 10-class names (same as convert script)
DEFAULT_CLASSES = [
    "car", "truck", "bus", "trailer", "construction_vehicle",
    "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier",
]


def parse_yolo_label_file(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Return list of (cls, cx, cy, w, h)."""
    if not label_path.exists():
        return []
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return []
    out = []
    for ln in txt.splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx = float(parts[1]); cy = float(parts[2]); w = float(parts[3]); h = float(parts[4])
            out.append((cls, cx, cy, w, h))
        except Exception:
            continue
    return out


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Convert normalized YOLO (cx,cy,w,h) to pixel xyxy and clip."""
    x1 = (cx - w / 2.0) * img_w
    y1 = (cy - h / 2.0) * img_h
    x2 = (cx + w / 2.0) * img_w
    y2 = (cy + h / 2.0) * img_h

    x1 = max(0, min(int(round(x1)), img_w - 1))
    y1 = max(0, min(int(round(y1)), img_h - 1))
    x2 = max(0, min(int(round(x2)), img_w - 1))
    y2 = max(0, min(int(round(y2)), img_h - 1))

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def draw_boxes(img, boxes, class_names: list[str], thickness: int = 2):
    """Draw boxes on image. boxes: list of (cls, cx, cy, w, h)."""
    h, w = img.shape[:2]
    for (cls, cx, cy, bw, bh) in boxes:
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, bw, bh, w, h)

        # draw rectangle (default color; OpenCV uses BGR)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), thickness)

        name = str(cls)
        if 0 <= cls < len(class_names):
            name = class_names[cls]

        # label background
        label = f"{cls}:{name}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        bx1, by1 = x1, max(0, y1 - th - 6)
        bx2, by2 = x1 + tw + 6, y1
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (0, 255, 0), -1)
        cv2.putText(img, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def collect_frames(split_root: Path, scene: str | None) -> list[tuple[str, Path, Path]]:
    """
    Return list of (scene_name, image_path, label_path).
    label_path is derived from image filename stem.
    """
    scenes = []
    if scene:
        scenes = [split_root / scene]
    else:
        scenes = [p for p in split_root.iterdir() if p.is_dir()]

    items = []
    for sc in scenes:
        img_dir = sc / "images"
        lab_dir = sc / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*")):
            if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                continue
            label_path = lab_dir / (img_path.stem + ".txt")
            items.append((sc.name, img_path, label_path))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, required=True, help="Converted dataset root (contains train/ and val/)")
    ap.add_argument("--split", type=str, default="train", choices=["train", "val"])
    ap.add_argument("--scene", type=str, default="", help="Optional: only visualize a specific scene, e.g. scene-0061")
    ap.add_argument("--num_samples", type=int, default=50, help="How many frames to visualize")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="", help="Where to save visualizations (default: <dataset_root>/vis/<split>)")
    ap.add_argument("--show", action="store_true", help="Pop up OpenCV windows for browsing")
    ap.add_argument("--thickness", type=int, default=2)
    ap.add_argument("--max_boxes", type=int, default=0, help="0 means no limit")
    ap.add_argument("--only_nonempty", action="store_true", help="Only sample frames with at least 1 box")
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    split_root = dataset_root / args.split
    if not split_root.exists():
        raise FileNotFoundError(f"Split folder not found: {split_root}")

    scene = args.scene.strip() or None
    all_frames = collect_frames(split_root, scene)
    if not all_frames:
        raise RuntimeError(f"No frames found under: {split_root}" + (f" (scene={scene})" if scene else ""))

    # Optionally filter to frames with boxes
    if args.only_nonempty:
        kept = []
        for sc, ip, lp in all_frames:
            boxes = parse_yolo_label_file(lp)
            if len(boxes) > 0:
                kept.append((sc, ip, lp))
        all_frames = kept
        if not all_frames:
            raise RuntimeError("No non-empty label frames found (try without --only_nonempty).")

    rng = random.Random(args.seed)
    rng.shuffle(all_frames)
    frames = all_frames[: min(args.num_samples, len(all_frames))]

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (dataset_root / "vis" / args.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    class_names = DEFAULT_CLASSES

    for i, (scene_name, img_path, label_path) in enumerate(frames):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[skip] cannot read image: {img_path}")
            continue

        boxes = parse_yolo_label_file(label_path)
        if args.max_boxes and args.max_boxes > 0:
            boxes = boxes[: args.max_boxes]

        vis = img.copy()
        vis = draw_boxes(vis, boxes, class_names, thickness=args.thickness)

        # overlay some info
        info = f"{args.split}/{scene_name}/{img_path.name} | boxes={len(boxes)}"
        cv2.putText(vis, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)

        out_name = f"{scene_name}__{img_path.stem}.jpg"
        out_path = out_dir / out_name
        cv2.imwrite(str(out_path), vis)

        if args.show:
            cv2.imshow("proposal_yolo_dataset", vis)
            key = cv2.waitKey(0) & 0xFF
            # q / ESC to quit
            if key in [27, ord("q")]:
                break

    if args.show:
        cv2.destroyAllWindows()

    print(f"Saved {len(frames)} visualizations to: {out_dir}")


if __name__ == "__main__":
    main()
