#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _list_sorted_imgs(folder: Path, exts: List[str]) -> List[Path]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]
    def keyfn(p: Path):
        try:
            return int(p.stem)
        except Exception:
            return p.stem
    files.sort(key=keyfn)
    return files


def _read_yolo_label(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            rows.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
        except Exception:
            continue
    if len(rows) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    return np.array(rows, dtype=np.float32)


def _read_ids(path: Path, n_expected: int) -> np.ndarray | None:
    if not path.exists():
        return None
    rows: List[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rows.append(int(s))
        except Exception:
            # treat non-int id as invalid
            return None
    if len(rows) != n_expected:
        return np.array(rows, dtype=np.int64)
    return np.array(rows, dtype=np.int64)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root")
    ap.add_argument("--images_subdir", default="images")
    ap.add_argument("--labels_subdir", default="labels")
    ap.add_argument("--ids_subdir", default="ids")
    ap.add_argument("--visibility_subdir", default="visibility")
    ap.add_argument("--meta_subdir", default="meta")
    ap.add_argument("--img_exts", default=".jpg,.jpeg,.png")
    ap.add_argument("--min_size", type=int, default=16)
    ap.add_argument("--quarantine_dir", default="")
    ap.add_argument("--report_json", default="clean_report.json")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    exts = [e.strip().lower() for e in args.img_exts.split(",") if e.strip()]
    quarantine = Path(args.quarantine_dir).resolve() if args.quarantine_dir else root / "quarantine"
    report_path = Path(args.report_json).resolve()

    def collect_sequences(base: Path) -> List[Path]:
        seqs: List[Path] = []
        if (base / args.images_subdir).is_dir():
            seqs.append(base)
        for p in sorted(base.iterdir()):
            if p.is_dir() and (p / args.images_subdir).is_dir():
                seqs.append(p)
        return seqs

    sequences: List[Path] = []
    # If root contains train/val/test splits, scan their children
    split_dirs = [root / s for s in ("train", "val", "test") if (root / s).is_dir()]
    if split_dirs:
        for sd in split_dirs:
            sequences.extend(collect_sequences(sd))
    else:
        sequences = collect_sequences(root)

    bad_frames = set()
    frame_info: Dict[Path, Dict] = {}
    id_class_map: Dict[Tuple[Path, int], int] = {}
    id_frames: Dict[Tuple[Path, int], List[Path]] = {}

    counts = {
        "total_frames": 0,
        "bad_image": 0,
        "empty_labels": 0,
        "ids_missing": 0,
        "ids_len_mismatch": 0,
        "ids_all_neg": 0,
        "ids_dup_in_frame": 0,
        "id_class_conflict": 0,
        "moved": 0,
    }

    for seq in sequences:
        img_dir = seq / args.images_subdir
        lab_dir = seq / args.labels_subdir
        ids_dir = seq / args.ids_subdir
        imgs = _list_sorted_imgs(img_dir, exts)
        for img_path in imgs:
            counts["total_frames"] += 1
            base = img_path.stem
            lab_path = lab_dir / f"{base}.txt"
            id_path = ids_dir / f"{base}.txt"
            vis_path = seq / args.visibility_subdir / f"{base}.txt"
            meta_path = seq / args.meta_subdir / f"{base}.json"

            # read image
            im = cv2.imread(str(img_path))
            if im is None or im.shape[0] < args.min_size or im.shape[1] < args.min_size:
                bad_frames.add(img_path)
                counts["bad_image"] += 1
                continue

            labels = _read_yolo_label(lab_path)
            if labels.shape[0] == 0:
                bad_frames.add(img_path)
                counts["empty_labels"] += 1
                continue

            ids = _read_ids(id_path, labels.shape[0])
            if ids is None:
                bad_frames.add(img_path)
                counts["ids_missing"] += 1
                continue

            if ids.shape[0] != labels.shape[0]:
                bad_frames.add(img_path)
                counts["ids_len_mismatch"] += 1
                continue

            if np.all(ids < 0):
                bad_frames.add(img_path)
                counts["ids_all_neg"] += 1
                continue

            # duplicate IDs within frame (excluding -1)
            valid_ids = ids[ids >= 0]
            if valid_ids.size > 0 and len(np.unique(valid_ids)) != len(valid_ids):
                bad_frames.add(img_path)
                counts["ids_dup_in_frame"] += 1
                continue

            frame_info[img_path] = {
                "seq": seq,
                "labels": labels,
                "ids": ids,
                "lab_path": lab_path,
                "id_path": id_path,
                "vis_path": vis_path,
                "meta_path": meta_path,
            }

            # id-class consistency within sequence
            cls = labels[:, 0].astype(np.int64)
            for i, tid in enumerate(ids):
                if tid < 0:
                    continue
                key = (seq, int(tid))
                if key not in id_class_map:
                    id_class_map[key] = int(cls[i])
                else:
                    if id_class_map[key] != int(cls[i]):
                        # mark as conflict
                        id_class_map[key] = -999999
                id_frames.setdefault(key, []).append(img_path)

    # mark conflicts
    for key, cls in id_class_map.items():
        if cls == -999999:
            counts["id_class_conflict"] += 1
            for p in id_frames.get(key, []):
                bad_frames.add(p)

    # move to quarantine
    moves = []
    for img_path in sorted(bad_frames):
        info = frame_info.get(img_path)
        seq = info["seq"] if info else img_path.parent.parent
        base = img_path.stem
        lab_path = info["lab_path"] if info else (seq / args.labels_subdir / f"{base}.txt")
        id_path = info["id_path"] if info else (seq / args.ids_subdir / f"{base}.txt")
        vis_path = info["vis_path"] if info else (seq / args.visibility_subdir / f"{base}.txt")
        meta_path = info["meta_path"] if info else (seq / args.meta_subdir / f"{base}.json")

        rel_seq = seq.relative_to(root) if seq.is_relative_to(root) else seq.name
        q_img_dir = quarantine / rel_seq / args.images_subdir
        q_lab_dir = quarantine / rel_seq / args.labels_subdir
        q_id_dir = quarantine / rel_seq / args.ids_subdir
        q_vis_dir = quarantine / rel_seq / args.visibility_subdir
        q_meta_dir = quarantine / rel_seq / args.meta_subdir
        _ensure_dir(q_img_dir)
        _ensure_dir(q_lab_dir)
        _ensure_dir(q_id_dir)
        _ensure_dir(q_vis_dir)
        _ensure_dir(q_meta_dir)

        targets = [
            (img_path, q_img_dir / img_path.name),
            (lab_path, q_lab_dir / lab_path.name),
            (id_path, q_id_dir / id_path.name),
            (vis_path, q_vis_dir / vis_path.name),
            (meta_path, q_meta_dir / meta_path.name),
        ]

        for src, dst in targets:
            if not src.exists():
                continue
            if args.dry_run:
                moves.append((str(src), str(dst)))
            else:
                _ensure_dir(dst.parent)
                shutil.move(str(src), str(dst))
                moves.append((str(src), str(dst)))
        counts["moved"] += 1

    report = {
        "root": str(root),
        "quarantine": str(quarantine),
        "counts": counts,
        "moved_files": moves[:2000],  # avoid huge output
        "moved_files_truncated": len(moves) > 2000,
        "dry_run": args.dry_run,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
