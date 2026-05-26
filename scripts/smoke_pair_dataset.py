#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pcor.data.pair_dataset import PairSequenceDataset, collate_pair
from pcor.paths import repo_root, resolve_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fast smoke check for the prelim proposal-centric pair dataset.")
    ap.add_argument("--dataset_cfg", default="configs/pair_dataset_prelim_mini.yaml")
    ap.add_argument("--split", choices=["train", "val", "all"], default="all")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--sample_pairs", type=int, default=16, help="how many pairs to probe for lidar/meta/vis readiness")
    ap.add_argument("--min_non_empty_scenes", type=int, default=10)
    ap.add_argument("--out_json", default="runs_prelim/dataset_smoke.json")
    return ap.parse_args()


def resolve_dataset_roots(cfg: dict, root: Path, split: str) -> dict[str, Path]:
    base_root = resolve_path(cfg["root"], root) if cfg.get("root") else None

    def _resolve_dataset_root(p: str | None) -> Path | None:
        if not p:
            return None
        return resolve_path(p, base_root or root)

    train_root = _resolve_dataset_root(cfg.get("train_root")) or base_root
    val_root = _resolve_dataset_root(cfg.get("val_root")) or base_root

    resolved: dict[str, Path] = {}
    if split in {"train", "all"} and train_root is not None:
        resolved["train"] = train_root
    if split in {"val", "all"} and val_root is not None:
        resolved["val"] = val_root
    if not resolved:
        raise RuntimeError("dataset config must provide at least one usable split root.")
    return resolved


def count_scene_stats(split_root: Path, labels_subdir: str, visibility_subdir: str, meta_subdir: str) -> dict[str, int]:
    scenes_total = 0
    non_empty_scenes = 0
    scenes_with_visibility = 0
    scenes_with_meta = 0
    frames_with_labels = 0

    if not split_root.exists():
        return {
            "scenes_total": 0,
            "non_empty_scenes": 0,
            "scenes_with_visibility": 0,
            "scenes_with_meta": 0,
            "frames_with_labels": 0,
        }

    for scene_dir in sorted(split_root.iterdir()):
        if not scene_dir.is_dir():
            continue
        scenes_total += 1
        label_dir = scene_dir / labels_subdir
        vis_dir = scene_dir / visibility_subdir
        meta_dir = scene_dir / meta_subdir
        if vis_dir.is_dir():
            scenes_with_visibility += 1
        if meta_dir.is_dir():
            scenes_with_meta += 1

        has_non_empty = False
        if label_dir.is_dir():
            for label_file in sorted(label_dir.glob("*.txt")):
                text = label_file.read_text(encoding="utf-8").strip()
                if text:
                    frames_with_labels += 1
                    has_non_empty = True
        if has_non_empty:
            non_empty_scenes += 1

    return {
        "scenes_total": scenes_total,
        "non_empty_scenes": non_empty_scenes,
        "scenes_with_visibility": scenes_with_visibility,
        "scenes_with_meta": scenes_with_meta,
        "frames_with_labels": frames_with_labels,
    }


def build_dataset(cfg: dict, split_root: Path) -> PairSequenceDataset:
    root = repo_root()
    member_index_db = cfg.get("member_index_db")
    return PairSequenceDataset(
        root=str(split_root),
        images_subdir=cfg.get("images_subdir", "images"),
        labels_subdir=cfg.get("labels_subdir", "labels"),
        ids_subdir=cfg.get("ids_subdir"),
        visibility_subdir=cfg.get("visibility_subdir"),
        meta_subdir=cfg.get("meta_subdir"),
        sensor_root=cfg.get("sensor_root") or None,
        member_index_db=str(resolve_path(member_index_db, root)) if member_index_db else None,
        load_lidar=bool(cfg.get("load_lidar", False)),
        lidar_num_sweeps=int(cfg.get("lidar_num_sweeps", 1)),
        imgsz=int(cfg.get("imgsz", 640)),
        img_exts=cfg.get("img_exts", [".jpg", ".png", ".jpeg"]),
    )


def probe_dataset(ds: PairSequenceDataset, batch_size: int, num_workers: int, sample_pairs: int) -> dict[str, object]:
    if len(ds) == 0:
        return {
            "pairs": 0,
            "batch_shape": None,
            "has_meta": False,
            "has_visibility": False,
            "has_lidar": False,
        }

    dl = DataLoader(
        ds,
        batch_size=min(batch_size, max(1, len(ds))),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_pair,
        pin_memory=False,
    )
    batch = next(iter(dl))

    has_meta = False
    has_visibility = False
    has_lidar = False
    lidar_shape = None
    uv_shape = None
    for idx in range(min(sample_pairs, len(ds))):
        sample = ds[idx]
        has_meta = has_meta or (sample.meta0 is not None and sample.meta1 is not None)
        has_visibility = has_visibility or (sample.vis0 is not None and sample.vis1 is not None)
        if sample.lidar0 is not None and sample.lidar_uv0 is not None:
            has_lidar = True
            lidar_shape = tuple(sample.lidar0.shape)
            uv_shape = tuple(sample.lidar_uv0.shape)

    return {
        "pairs": len(ds),
        "batch_shape": {
            "img0": tuple(batch["img0"].shape),
            "img1": tuple(batch["img1"].shape),
            "gt0": tuple(batch["gt0"].shape),
            "vis0": tuple(batch["vis0"].shape),
        },
        "has_meta": has_meta,
        "has_visibility": has_visibility,
        "has_lidar": has_lidar,
        "lidar_shape_example": lidar_shape,
        "lidar_uv_shape_example": uv_shape,
    }


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg_path = resolve_path(args.dataset_cfg, root)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    roots = resolve_dataset_roots(cfg, root, args.split)

    split_stats: dict[str, dict[str, object]] = {}
    total_non_empty_scenes = 0
    total_pairs = 0
    batch_probe = None

    for split_name, split_root in roots.items():
        scene_stats = count_scene_stats(
            split_root=split_root,
            labels_subdir=cfg.get("labels_subdir", "labels"),
            visibility_subdir=cfg.get("visibility_subdir", "visibility"),
            meta_subdir=cfg.get("meta_subdir", "meta"),
        )
        ds = build_dataset(cfg, split_root)
        probe = probe_dataset(ds, batch_size=args.batch, num_workers=args.num_workers, sample_pairs=args.sample_pairs)
        split_stats[split_name] = {
            "root": str(split_root),
            "scene_stats": scene_stats,
            "probe": probe,
        }
        total_non_empty_scenes += int(scene_stats["non_empty_scenes"])
        total_pairs += int(probe["pairs"])
        if batch_probe is None and int(probe["pairs"]) > 0:
            batch_probe = probe

    payload = {
        "dataset_cfg": str(cfg_path),
        "requested_split": args.split,
        "min_non_empty_scenes": args.min_non_empty_scenes,
        "total_non_empty_scenes": total_non_empty_scenes,
        "total_pairs": total_pairs,
        "splits": split_stats,
        "batch_probe": batch_probe,
    }

    if total_non_empty_scenes < args.min_non_empty_scenes:
        raise RuntimeError(
            f"mini dataset non-empty scenes={total_non_empty_scenes} < required {args.min_non_empty_scenes}."
        )

    if batch_probe is None or not batch_probe["has_meta"] or not batch_probe["has_visibility"] or not batch_probe["has_lidar"]:
        raise RuntimeError("dataset smoke failed: expected batch to expose lidar/meta/vis readiness.")

    out_path = resolve_path(args.out_json, root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
