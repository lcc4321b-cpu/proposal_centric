#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Dict, List, Tuple

import numpy as np


def read_labels(p: Path) -> np.ndarray:
    if not p.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        rows.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.array(rows, dtype=np.float32)


def read_ids(p: Path, n_expected: int) -> np.ndarray:
    if not p.exists() or n_expected <= 0:
        return np.full((n_expected,), -1, dtype=np.int64)
    ids: List[int] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ids.append(int(s))
        except Exception:
            ids.append(-999999)
    if len(ids) != n_expected:
        return np.full((n_expected,), -1, dtype=np.int64)
    return np.asarray(ids, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--images_subdir", default="images")
    ap.add_argument("--labels_subdir", default="labels")
    ap.add_argument("--ids_subdir", default="ids")
    ap.add_argument("--img_exts", default=".jpg,.jpeg,.png")
    ap.add_argument("--sample_per_seq", type=int, default=50)
    ap.add_argument("--report_json", default="id_alignment_report.json")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    exts = [e.strip().lower() for e in args.img_exts.split(",") if e.strip()]

    def collect_sequences(base: Path) -> List[Path]:
        seqs = []
        if (base / args.images_subdir).is_dir():
            seqs.append(base)
        for p in sorted(base.iterdir()):
            if p.is_dir() and (p / args.images_subdir).is_dir():
                seqs.append(p)
        return seqs

    split_dirs = [root / s for s in ("train", "val", "test") if (root / s).is_dir()]
    sequences: List[Path] = []
    if split_dirs:
        for sd in split_dirs:
            sequences.extend(collect_sequences(sd))
    else:
        sequences = collect_sequences(root)

    report: Dict[str, Dict] = {}
    for seq in sequences:
        img_dir = seq / args.images_subdir
        lab_dir = seq / args.labels_subdir
        ids_dir = seq / args.ids_subdir
        imgs = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
        if not imgs:
            continue
        sample = random.sample(imgs, min(args.sample_per_seq, len(imgs)))
        conflicts = 0
        total = 0
        id_to_cls: Dict[int, int] = {}
        for img_path in sample:
            base = img_path.stem
            lab = read_labels(lab_dir / f"{base}.txt")
            ids = read_ids(ids_dir / f"{base}.txt", int(lab.shape[0]))
            if lab.shape[0] == 0:
                continue
            cls = lab[:, 0].astype(int)
            for i, tid in enumerate(ids):
                if tid < 0:
                    continue
                total += 1
                c = int(cls[i])
                if tid not in id_to_cls:
                    id_to_cls[tid] = c
                else:
                    if id_to_cls[tid] != c:
                        conflicts += 1
        report[str(seq)] = {
            "sampled": len(sample),
            "id_pairs": total,
            "class_conflicts": conflicts,
            "conflict_rate": (conflicts / total) if total > 0 else 0.0,
        }

    out = Path(args.report_json).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
