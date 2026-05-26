#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import yaml
from pcor.paths import repo_root, resolve_path


def iter_scene_files(split_root: Path, images_subdir: str, labels_subdir: str, ids_subdir: str | None):
    if not split_root.exists():
        return
    for scene in sorted(p for p in split_root.iterdir() if p.is_dir()):
        img_dir = scene / images_subdir
        lab_dir = scene / labels_subdir
        ids_dir = scene / ids_subdir if ids_subdir else None
        if not img_dir.exists() or not lab_dir.exists():
            continue
        for img in sorted(img_dir.glob("*")):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            stem = img.stem
            lab = lab_dir / f"{stem}.txt"
            ids = (ids_dir / f"{stem}.txt") if ids_dir else None
            yield scene.name, img, lab, ids


def count_label_rows(label_path: Path) -> int:
    if not label_path.exists():
        return 0
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return 0
    return sum(1 for ln in txt.splitlines() if ln.strip())


def count_id_rows(ids_path: Path) -> int:
    if ids_path is None or not ids_path.exists():
        return 0
    txt = ids_path.read_text(encoding="utf-8").strip()
    if not txt:
        return 0
    return sum(1 for ln in txt.splitlines() if ln.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_cfg", default="configs/pair_dataset.yaml")
    ap.add_argument("--split", choices=["train", "val", "all"], default="all")
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    root = repo_root()
    dcfg_path = resolve_path(args.dataset_cfg, root)
    if not dcfg_path.exists():
        raise FileNotFoundError(f"dataset config not found: {dcfg_path}")
    dcfg = yaml.safe_load(dcfg_path.read_text(encoding="utf-8"))

    base_root = resolve_path(dcfg["root"], root) if dcfg.get("root") else None

    def _resolve(p: str | None) -> Path | None:
        if not p:
            return None
        return resolve_path(p, base_root or root)

    train_root = _resolve(dcfg.get("train_root")) or base_root
    val_root = _resolve(dcfg.get("val_root"))
    if train_root is None:
        raise RuntimeError("dataset_cfg must contain root or train_root")

    splits = []
    if args.split in {"train", "all"}:
        splits.append(("train", train_root))
    if args.split in {"val", "all"} and val_root is not None:
        splits.append(("val", val_root))

    images_subdir = dcfg.get("images_subdir", "images")
    labels_subdir = dcfg.get("labels_subdir", "labels")
    ids_subdir = dcfg.get("ids_subdir", None)

    if not ids_subdir:
        raise RuntimeError("dataset_cfg has no ids_subdir; ID coverage cannot be checked.")

    report = {"dataset_cfg": str(dcfg_path), "splits": {}}
    for split_name, split_root in splits:
        total_frames = 0
        frames_with_labels = 0
        frames_with_ids = 0
        label_rows = 0
        id_rows = 0
        mismatch_frames = 0

        for _, _, lab, ids in iter_scene_files(split_root, images_subdir, labels_subdir, ids_subdir):
            total_frames += 1
            n_lab = count_label_rows(lab)
            n_ids = count_id_rows(ids)
            if n_lab > 0:
                frames_with_labels += 1
            if n_ids > 0:
                frames_with_ids += 1
            label_rows += n_lab
            id_rows += n_ids
            if n_lab != n_ids:
                mismatch_frames += 1

        report["splits"][split_name] = {
            "total_frames": total_frames,
            "frames_with_labels": frames_with_labels,
            "frames_with_ids": frames_with_ids,
            "label_rows_total": label_rows,
            "id_rows_total": id_rows,
            "frames_label_id_mismatch": mismatch_frames,
            "frame_id_coverage": (frames_with_ids / max(1, total_frames)),
            "row_id_coverage": (id_rows / max(1, label_rows)),
        }

    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        out_path = resolve_path(args.out_json, root)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
