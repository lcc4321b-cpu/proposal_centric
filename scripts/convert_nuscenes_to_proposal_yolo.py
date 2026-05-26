#!/usr/bin/env python3
"""Convert nuScenes into this repository's proposal-centric pair dataset format.

Historical method found in this repo:
  - This file itself is the original converter used by the project.
  - Its output layout is consumed by `pcor/data/pair_dataset.py`.
  - The expected tree is:
      <out_root>/
        train/<scene_name>/{images,labels,ids}/000000.jpg|txt
        val/<scene_name>/{images,labels,ids}/000000.jpg|txt

Notes:
  - `labels/*.txt` is YOLO format: `cls cx cy w h` normalized by original image size.
  - `ids/*.txt` stores one track id per label line (strict line-to-line alignment).
  - Track ids are generated from nuScenes `instance_token` and are stable within one run.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import shutil
import sys
import tarfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pcor.archive_utils import (
    archive_contains_prefix,
    archive_has_member,
    discover_archives,
    format_archive_uri,
    locate_member,
    normalize_member_path,
    parse_archive_uri,
    read_archive_bytes,
    read_archive_json,
)


# nuScenes category prefix -> project class id.
# Keep this table close to `configs/yolo_dataset.yaml` names ordering.
CLASS_PREFIX_TO_ID: tuple[tuple[str, int], ...] = (
    ("vehicle.car", 0),
    ("vehicle.truck", 1),
    ("vehicle.bus", 2),
    ("vehicle.trailer", 3),
    ("vehicle.construction", 4),
    ("human.pedestrian", 5),
    ("vehicle.motorcycle", 6),
    ("vehicle.bicycle", 7),
    ("movable_object.trafficcone", 8),
    ("movable_object.barrier", 9),
)


@dataclass
class ConvertStats:
    scenes_total: int = 0
    scenes_attempted: int = 0
    scenes_exported: int = 0
    scenes_empty: int = 0
    frames_total: int = 0
    frames_missing_camera: int = 0
    frames_missing_image: int = 0
    boxes_total: int = 0
    tracks_total: int = 0


def _dedupe_paths(paths: Sequence[str | Path]) -> list[Path]:
    ordered: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        resolved = Path(path).resolve(strict=False)
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(resolved)
    return ordered


def load_scene_name_filter(path: str | Path | None) -> set[str] | None:
    if not path:
        return None
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    names = {line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")}
    return names or None


def filter_scenes_by_name(
    scenes: Sequence[Dict[str, Any]],
    split_by_scene: Dict[str, str],
    allowed_names: set[str] | None,
) -> tuple[list[Dict[str, Any]], Dict[str, str]]:
    if not allowed_names:
        return list(scenes), dict(split_by_scene)
    filtered = [scene for scene in scenes if scene.get("name") in allowed_names]
    filtered_split = {name: split for name, split in split_by_scene.items() if name in allowed_names}
    return filtered, filtered_split


def archive_looks_like_blob_store(path: str | Path) -> bool:
    name = Path(path).name.lower()
    if any(token in name for token in ("blob", "samples", "sweeps")):
        return True
    try:
        return archive_contains_prefix(path, "samples") or archive_contains_prefix(path, "sweeps")
    except Exception:
        return False


def build_archive_diagnostic_payload(
    resolver: "DatasetAssetResolver",
    metadata_archive: Path | None,
) -> dict[str, Any]:
    return {
        "nuscenes_root": str(resolver.root),
        "archives_only": bool(resolver.archives_only),
        "member_index_db": str(resolver.member_index_db) if resolver.member_index_db is not None else None,
        "search_roots": [str(path) for path in resolver.search_roots],
        "explicit_archives": [str(path) for path in resolver.explicit_archives],
        "auto_archives": [str(path) for path in resolver.auto_archives],
        "all_archives": [str(path) for path in resolver.archives],
        "blob_archives": [str(path) for path in resolver.blob_archives],
        "metadata_archive": str(metadata_archive) if metadata_archive is not None else None,
    }


class TrackIdAssigner:
    """Assign deterministic integer ids to nuScenes instance tokens."""

    def __init__(self) -> None:
        self._token_to_id: Dict[str, int] = {}
        self._next_id = 1

    def get(self, token: str) -> int:
        if token not in self._token_to_id:
            self._token_to_id[token] = self._next_id
            self._next_id += 1
        return self._token_to_id[token]

    @property
    def total(self) -> int:
        return len(self._token_to_id)


TABLE_NAMES: tuple[str, ...] = (
    "category",
    "attribute",
    "visibility",
    "instance",
    "sensor",
    "calibrated_sensor",
    "ego_pose",
    "log",
    "scene",
    "sample",
    "sample_data",
    "sample_annotation",
    "map",
)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def category_to_class(category_name: str) -> int | None:
    """Map nuScenes category_name to the project's 10 classes."""
    lowered = category_name.lower()
    for prefix, class_id in CLASS_PREFIX_TO_ID:
        if lowered.startswith(prefix):
            return class_id
    return None


def xyxy_to_yolo(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_w: int,
    image_h: int,
) -> Tuple[float, float, float, float]:
    """Convert an absolute 2D bbox to YOLO normalized (cx, cy, w, h)."""
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    return cx / image_w, cy / image_h, bw / image_w, bh / image_h


def link_or_copy_image(src: Path, dst: Path, copy_image: bool) -> None:
    """Write one image into output tree.

    Default behavior is symlink to save disk space. If symlink fails,
    fallback to copy for better cross-platform robustness.
    """
    if dst.exists():
        return
    if copy_image:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(str(src), str(dst))
    except Exception:
        shutil.copy2(src, dst)


def resolve_image_size(
    sample_data: Dict[str, Any],
    asset_resolver: "DatasetAssetResolver",
    image_cls: Any,
) -> tuple[int, int]:
    width = int(sample_data.get("width") or 0)
    height = int(sample_data.get("height") or 0)
    if width > 0 and height > 0:
        return width, height
    with asset_resolver.open_image(sample_data["filename"], image_cls) as im:
        image_w, image_h = im.size
    return int(image_w), int(image_h)


class DatasetAssetResolver:
    """Resolve nuScenes assets from extracted files and/or tar archives."""

    def __init__(
        self,
        root: str | Path,
        archives: Sequence[str | Path] | None = None,
        archives_only: bool = False,
        member_index_db: str | Path | None = None,
    ) -> None:
        self.root = Path(os.path.expandvars(os.path.expanduser(str(root)))).resolve(strict=False)
        self.archives_only = archives_only
        self.member_index_db = Path(member_index_db).resolve(strict=False) if member_index_db else None
        self.explicit_archives = _dedupe_paths([Path(a).resolve(strict=False) for a in (archives or [])])
        self.search_roots = _dedupe_paths([self.root, self.root.parent, _ROOT])
        self.auto_archives = discover_archives(self.root, extra_roots=self.search_roots[1:])
        self.archives = _dedupe_paths([*self.explicit_archives, *self.auto_archives])
        self.blob_archives = _dedupe_paths(
            [
                *self.explicit_archives,
                *[archive for archive in self.auto_archives if archive_looks_like_blob_store(archive)],
            ]
        )
        self._pending_image_exports: list[tuple[str, str, Path, bool]] = []

    def resolve(self, member: str) -> str | None:
        return locate_member(
            self.root,
            member,
            archives=self.blob_archives or self.archives,
            allow_local=not self.archives_only,
            member_index_db=self.member_index_db,
        )

    def open_image(self, member: str, image_cls: Any):
        source = self.resolve(member)
        if source is None:
            raise FileNotFoundError(f"Image asset not found: {member}")
        parsed = parse_archive_uri(source)
        if parsed is None:
            return image_cls.open(source)
        archive_path, archive_member = parsed
        return image_cls.open(io.BytesIO(read_archive_bytes(archive_path, archive_member)))

    def export_image(self, member: str, dst: Path, copy_image: bool) -> str:
        source = self.resolve(member)
        if source is None:
            raise FileNotFoundError(f"Image asset not found: {member}")
        parsed = parse_archive_uri(source)
        if parsed is None:
            link_or_copy_image(Path(source), dst, copy_image=copy_image)
            return source
        archive_path, archive_member = parsed
        dst.write_bytes(read_archive_bytes(archive_path, archive_member))
        return source

    def queue_image_export(
        self,
        member: str,
        dst: Path,
        copy_image: bool,
        resolved_source: str | None = None,
    ) -> str:
        source = resolved_source or self.resolve(member)
        if source is None:
            raise FileNotFoundError(f"Image asset not found: {member}")
        self._pending_image_exports.append((source, normalize_member_path(member), dst, copy_image))
        return source

    def flush_image_exports(self) -> None:
        if not self._pending_image_exports:
            return

        local_exports: list[tuple[Path, Path, bool]] = []
        archive_exports: dict[Path, dict[str, list[tuple[Path, bool]]]] = defaultdict(lambda: defaultdict(list))
        for source, member, dst, copy_image in self._pending_image_exports:
            parsed = parse_archive_uri(source)
            if parsed is None:
                local_exports.append((Path(source), dst, copy_image))
                continue
            archive_path, archive_member = parsed
            archive_exports[archive_path][archive_member].append((dst, copy_image))

        for source_path, dst, copy_image in local_exports:
            link_or_copy_image(source_path, dst, copy_image=copy_image)

        for archive_path, member_map in archive_exports.items():
            needed = len(member_map)
            matched = 0
            next_progress = 500
            print(f"[EXPORT] streaming archive={archive_path.name} needed={needed}")
            with tarfile.open(archive_path, "r:*") as tf:
                for tar_member in tf:
                    if not tar_member.isfile():
                        continue
                    normalized = normalize_member_path(tar_member.name)
                    outputs = member_map.get(normalized)
                    if not outputs:
                        continue
                    extracted = tf.extractfile(tar_member)
                    if extracted is None:
                        raise FileNotFoundError(f"Failed to extract archive member: {archive_path}::{normalized}")
                    data = extracted.read()
                    for dst, _copy_image in outputs:
                        if not dst.exists():
                            dst.write_bytes(data)
                    matched += 1
                    if matched >= next_progress:
                        print(f"[EXPORT] progress archive={archive_path.name} matched={matched}/{needed}")
                        next_progress += 500
                    if matched == needed:
                        break
            if matched != needed:
                unresolved = [member for member in member_map if not any(dst.exists() for dst, _ in member_map[member])]
                preview = unresolved[:10]
                raise FileNotFoundError(
                    f"Archive export incomplete for {archive_path}: matched {matched}/{needed}, "
                    f"missing examples={preview}"
                )
            print(f"[EXPORT] done archive={archive_path.name} matched={matched}/{needed}")

        self._pending_image_exports.clear()


def directory_has_tables(root: Path, version: str) -> bool:
    table_root = root / version
    return all((table_root / f"{name}.json").exists() for name in TABLE_NAMES)


def find_metadata_archive(
    version: str,
    archives: Sequence[str | Path],
) -> Path | None:
    required = [f"{version}/{name}.json" for name in TABLE_NAMES]
    for archive in archives:
        if all(archive_has_member(archive, member) for member in required):
            return Path(archive).resolve(strict=False)
    return None


def resolve_metadata_archive(
    args: argparse.Namespace,
    asset_resolver: DatasetAssetResolver,
) -> Path | None:
    metadata_archive = Path(args.metadata_archive).resolve(strict=False) if args.metadata_archive else None
    if metadata_archive is None and not directory_has_tables(asset_resolver.root, args.version):
        metadata_archive = find_metadata_archive(args.version, asset_resolver.archives)
    return metadata_archive


def build_archive_table_loader(version: str, metadata_archive: str | Path):
    metadata_archive = Path(metadata_archive).resolve(strict=False)

    def load_table(table_name: str) -> list[dict[str, Any]]:
        return read_archive_json(metadata_archive, f"{version}/{table_name}.json")

    return load_table


def build_nuscenes_reader(
    args: argparse.Namespace,
    deps: Dict[str, Any],
    asset_resolver: DatasetAssetResolver,
) -> tuple[Any, Path | None]:
    root = asset_resolver.root
    metadata_archive = resolve_metadata_archive(args, asset_resolver)

    if directory_has_tables(root, args.version):
        return deps["NuScenes"](version=args.version, dataroot=str(root), verbose=True), None

    if metadata_archive is None:
        discovered = [str(p) for p in asset_resolver.archives]
        raise RuntimeError(
            "nuScenes metadata tables are missing. Expected either an extracted table directory "
            f"'{root / args.version}' or an archive that contains '{args.version}/scene.json', "
            f"'{args.version}/sample.json', etc. Auto-discovered archives: {discovered or '[]'}"
        )

    return (
        ArchiveAwareNuScenes(
            version=args.version,
            dataroot=str(root),
            verbose=True,
            table_loader=build_archive_table_loader(args.version, metadata_archive),
            asset_resolver=asset_resolver,
        ),
        metadata_archive,
    )


class ArchiveAwareNuScenes:
    """Minimal nuScenes reader that loads tables from tar archives."""

    table_names = list(TABLE_NAMES)

    def __init__(
        self,
        version: str,
        dataroot: str,
        verbose: bool,
        table_loader,
        asset_resolver: DatasetAssetResolver,
    ) -> None:
        from nuscenes.nuscenes import NuScenes

        self.version = version
        self.dataroot = dataroot
        self.verbose = verbose
        self._table_loader = table_loader
        self._asset_resolver = asset_resolver
        self.explorer = None
        self.colormap = {}

        if verbose:
            print(f"======\nLoading NuScenes tables for version {self.version} from archive...")

        for table_name in TABLE_NAMES:
            setattr(self, table_name, self.__load_table__(table_name))

        if verbose:
            for table_name in self.table_names:
                print(f"{len(getattr(self, table_name))} {table_name},")

        NuScenes.__make_reverse_index__(self, verbose)

    @property
    def table_root(self) -> str:
        return f"{self.dataroot}/{self.version}"

    def __load_table__(self, table_name: str):
        return self._table_loader(table_name)

    def get(self, table_name: str, token: str) -> dict[str, Any]:
        table = getattr(self, table_name)
        return table[self.getind(table_name, token)]

    def getind(self, table_name: str, token: str) -> int:
        return self._token2ind[table_name][token]

    def get_sample_data_path(self, sample_data_token: str) -> str:
        sd_record = self.get("sample_data", sample_data_token)
        source = self._asset_resolver.resolve(sd_record["filename"])
        if source is None:
            raise FileNotFoundError(f"Sample data asset not found: {sd_record['filename']}")
        return source

    def get_box(self, sample_annotation_token: str):
        from nuscenes.nuscenes import NuScenes

        return NuScenes.get_box(self, sample_annotation_token)

    def get_boxes(self, sample_data_token: str):
        from nuscenes.nuscenes import NuScenes

        return NuScenes.get_boxes(self, sample_data_token)

    def get_sample_data(
        self,
        sample_data_token: str,
        box_vis_level: Any = None,
        selected_anntokens: List[str] | None = None,
        use_flat_vehicle_coordinates: bool = False,
    ):
        from nuscenes.nuscenes import NuScenes

        return NuScenes.get_sample_data(
            self,
            sample_data_token,
            box_vis_level=box_vis_level,
            selected_anntokens=selected_anntokens,
            use_flat_vehicle_coordinates=use_flat_vehicle_coordinates,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert nuScenes to the proposal-centric pair-dataset format used in this repo."
    )
    parser.add_argument(
        "--nuscenes_root",
        required=True,
        help="nuScenes root folder (contains v1.0-mini/, v1.0-trainval/, samples/, ...)",
    )
    parser.add_argument(
        "--version",
        default="v1.0-mini",
        help="nuScenes version string, e.g. v1.0-mini, v1.0-trainval",
    )
    parser.add_argument(
        "--out_root",
        required=True,
        help="output dataset root",
    )
    parser.add_argument(
        "--camera",
        default="CAM_FRONT",
        help="camera channel to export (default: CAM_FRONT)",
    )
    parser.add_argument(
        "--split_mode",
        default="random",
        choices=["random", "official"],
        help="scene split strategy: random by scene or official nuScenes split",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="validation ratio when split_mode=random",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed for random split",
    )
    parser.add_argument(
        "--lidar_channel",
        default="LIDAR_TOP",
        help="LiDAR channel used for proposal-centric local geometry export",
    )
    parser.add_argument(
        "--num_lidar_sweeps",
        type=int,
        default=1,
        help="number of LiDAR sweeps metadata entries to export per frame (including current frame)",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="copy images instead of creating symlinks",
    )
    parser.add_argument(
        "--max_scenes",
        type=int,
        default=-1,
        help="limit number of scenes for quick smoke tests",
    )
    parser.add_argument(
        "--scene_prefix",
        type=str,
        default="",
        help="optional prefix for output scene directories (example: ns_)",
    )
    parser.add_argument(
        "--scene_names_file",
        default="",
        help="optional text file with one scene name per line; only these scenes will be processed",
    )
    parser.add_argument(
        "--min_box_pixels",
        type=float,
        default=2.0,
        help="drop projected boxes smaller than this threshold in pixels",
    )
    parser.add_argument(
        "--metadata_archive",
        default="",
        help="optional tar/tgz archive that contains <version>/*.json tables; auto-discovered when omitted",
    )
    parser.add_argument(
        "--blob_archives",
        nargs="*",
        default=None,
        help="optional tar/tgz archives that contain samples/ or sweeps/ blobs; auto-discovered when omitted",
    )
    parser.add_argument(
        "--archives_only",
        action="store_true",
        help="resolve sensor/image assets only from --blob_archives or auto-discovered tgz/tar files",
    )
    parser.add_argument(
        "--member_index_db",
        default="",
        help="optional sqlite member index built from blob archives; used before falling back to archive scans",
    )
    parser.add_argument(
        "--coverage_report",
        default="",
        help="optional JSON path for per-scene sensor coverage diagnostics; defaults to <out_root>/coverage_diagnostic.json",
    )
    return parser.parse_args()


def load_nuscenes_dependencies() -> Dict[str, Any]:
    """Lazy import heavy dependencies so `--help` always works."""
    try:
        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.geometry_utils import BoxVisibility, view_points
        from nuscenes.utils.splits import create_splits_scenes
        import numpy as np
        from PIL import Image
    except Exception as exc:
        raise RuntimeError(
            "Missing dependencies. Install with:\n"
            "  pip install nuscenes-devkit pyquaternion pillow\n"
            f"Original import error: {exc}"
        ) from exc

    return {
        "NuScenes": NuScenes,
        "BoxVisibility": BoxVisibility,
        "view_points": view_points,
        "create_splits_scenes": create_splits_scenes,
        "np": np,
        "Image": Image,
    }


def assign_scene_split(
    scenes: Sequence[Dict[str, Any]],
    split_mode: str,
    version: str,
    val_ratio: float,
    seed: int,
    create_splits_scenes: Any,
) -> tuple[list[Dict[str, Any]], Dict[str, str]]:
    """Return filtered scene list and scene_name -> split mapping."""
    if not scenes:
        return [], {}

    split_by_scene: Dict[str, str] = {}
    scene_list = list(scenes)

    if split_mode == "official":
        splits = create_splits_scenes()
        if version.startswith("v1.0-mini"):
            train_names = set(splits.get("mini_train", []))
            val_names = set(splits.get("mini_val", []))
        else:
            train_names = set(splits.get("train", []))
            val_names = set(splits.get("val", []))

        filtered: list[Dict[str, Any]] = []
        for scene in scene_list:
            scene_name = scene["name"]
            if scene_name in train_names:
                split_by_scene[scene_name] = "train"
                filtered.append(scene)
            elif scene_name in val_names:
                split_by_scene[scene_name] = "val"
                filtered.append(scene)
        return filtered, split_by_scene

    rnd = random.Random(seed)
    indices = list(range(len(scene_list)))
    rnd.shuffle(indices)
    n_val = max(1, int(round(len(indices) * val_ratio)))
    val_indices = set(indices[:n_val])

    for idx, scene in enumerate(scene_list):
        split_by_scene[scene["name"]] = "val" if idx in val_indices else "train"

    return scene_list, split_by_scene


def project_annotation_to_yolo(
    nusc: Any,
    cam_token: str,
    ann_token: str,
    image_w: int,
    image_h: int,
    min_box_pixels: float,
    box_visibility_any: Any,
    np: Any,
    view_points: Any,
) -> tuple[int, tuple[float, float, float, float], str, int] | None:
    """Project one nuScenes annotation to one 2D YOLO label line.

    Returns:
      (class_id, (cx, cy, w, h), instance_token) or None if filtered.
    """
    ann = nusc.get("sample_annotation", ann_token)
    class_id = category_to_class(ann["category_name"])
    if class_id is None:
        return None

    try:
        _, boxes, cam_intrinsic = nusc.get_sample_data(
            cam_token,
            box_vis_level=box_visibility_any,
            selected_anntokens=[ann_token],
        )
    except Exception:
        return None

    if not boxes:
        return None

    box = boxes[0]
    corners = box.corners()  # shape (3, 8), camera frame.
    if (corners[2, :] <= 1e-6).all():
        return None

    projected = view_points(corners, np.asarray(cam_intrinsic), normalize=True)
    xs = projected[0, :]
    ys = projected[1, :]
    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max())
    y2 = float(ys.max())

    # Clip to valid image region.
    x1 = max(0.0, min(x1, image_w - 1.0))
    y1 = max(0.0, min(y1, image_h - 1.0))
    x2 = max(0.0, min(x2, image_w - 1.0))
    y2 = max(0.0, min(y2, image_h - 1.0))

    # Remove degenerate boxes after clipping.
    if (x2 - x1) < min_box_pixels or (y2 - y1) < min_box_pixels:
        return None

    yolo_box = xyxy_to_yolo(x1, y1, x2, y2, image_w, image_h)
    visibility_token = int(ann.get("visibility_token", 0) or 0)
    return class_id, yolo_box, ann["instance_token"], visibility_token


def export_sensor_record(nusc: Any, sample_data_token: str, asset_resolver: DatasetAssetResolver | None = None) -> dict[str, Any]:
    sample_data = nusc.get("sample_data", sample_data_token)
    calibrated = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    source_ref = sample_data["filename"]
    if asset_resolver is not None:
        resolved = asset_resolver.resolve(sample_data["filename"])
        if resolved is not None:
            source_ref = resolved
    record = {
        "sample_data_token": sample_data_token,
        "filename": source_ref,
        "source_filename": sample_data["filename"],
        "timestamp": int(sample_data["timestamp"]),
        "is_key_frame": bool(sample_data.get("is_key_frame", False)),
        "calibrated_sensor": {
            "translation": calibrated["translation"],
            "rotation": calibrated["rotation"],
        },
        "ego_pose": {
            "translation": ego_pose["translation"],
            "rotation": ego_pose["rotation"],
        },
    }
    intrinsic = calibrated.get("camera_intrinsic")
    if intrinsic:
        record["intrinsic"] = intrinsic
    return record


def collect_lidar_sweeps(
    nusc: Any,
    sample_data_token: str | None,
    num_sweeps: int,
    asset_resolver: DatasetAssetResolver | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if not sample_data_token:
        return None, []

    current = export_sensor_record(nusc, sample_data_token, asset_resolver=asset_resolver)
    sweeps: list[dict[str, Any]] = []
    prev_token = nusc.get("sample_data", sample_data_token).get("prev", "")
    while prev_token and len(sweeps) < max(0, num_sweeps - 1):
        sweeps.append(export_sensor_record(nusc, prev_token, asset_resolver=asset_resolver))
        prev_token = nusc.get("sample_data", prev_token).get("prev", "")
    return current, sweeps


def source_reference_is_resolved(source_ref: str, source_filename: str) -> bool:
    parsed = parse_archive_uri(source_ref)
    if parsed is not None:
        return True
    source_path = Path(source_ref)
    if source_path.is_absolute() and source_path.exists():
        return True
    return source_ref != source_filename


def make_scene_coverage_entry(scene_name: str, split: str) -> dict[str, Any]:
    return {
        "scene_name": scene_name,
        "split": split,
        "frames_seen": 0,
        "frames_exported": 0,
        "missing_camera_frames": 0,
        "missing_lidar_frames": 0,
        "missing_camera_members": [],
        "missing_lidar_members": [],
    }


def append_missing_member(entry: dict[str, Any], key: str, member: str, limit: int = 8) -> None:
    rows = entry.setdefault(key, [])
    if member in rows or len(rows) >= limit:
        return
    rows.append(member)


def convert_scene(
    nusc: Any,
    scene: Dict[str, Any],
    split: str,
    args: argparse.Namespace,
    deps: Dict[str, Any],
    out_root: Path,
    track_ids: TrackIdAssigner,
    stats: ConvertStats,
    asset_resolver: DatasetAssetResolver,
    coverage: dict[str, Any],
) -> int:
    """Convert one nuScenes scene into frame files under train/ or val/."""
    scene_name = scene["name"]
    scene_out = out_root / split / f"{args.scene_prefix}{scene_name}"
    img_out = scene_out / "images"
    lab_out = scene_out / "labels"
    ids_out = scene_out / "ids"
    vis_out = scene_out / "visibility"
    meta_out = scene_out / "meta"
    ensure_dir(img_out)
    ensure_dir(lab_out)
    ensure_dir(ids_out)
    ensure_dir(vis_out)
    ensure_dir(meta_out)

    image_cls = deps["Image"]
    np = deps["np"]
    view_points = deps["view_points"]
    box_visibility_any = deps["BoxVisibility"].ANY

    sample_token = scene["first_sample_token"]
    frame_idx = 0
    scene_boxes = 0
    scene_coverage = coverage.setdefault(scene_name, make_scene_coverage_entry(scene_name, split))

    # The `sample` table is linked list style (`next` pointers).
    while sample_token:
        scene_coverage["frames_seen"] += 1
        sample = nusc.get("sample", sample_token)
        cam_token = sample["data"].get(args.camera)
        if cam_token is None:
            stats.frames_missing_camera += 1
            scene_coverage["missing_camera_frames"] += 1
            sample_token = sample["next"]
            continue

        sample_data = nusc.get("sample_data", cam_token)
        image_source = asset_resolver.resolve(sample_data["filename"])
        if image_source is None:
            stats.frames_missing_image += 1
            scene_coverage["missing_camera_frames"] += 1
            append_missing_member(scene_coverage, "missing_camera_members", sample_data["filename"])
            sample_token = sample["next"]
            continue

        image_w, image_h = resolve_image_size(sample_data, asset_resolver=asset_resolver, image_cls=image_cls)

        label_lines: List[str] = []
        id_lines: List[str] = []
        vis_lines: List[str] = []

        # Keep annotation traversal order stable; ids file must align with labels file.
        for ann_token in sample["anns"]:
            projected = project_annotation_to_yolo(
                nusc=nusc,
                cam_token=cam_token,
                ann_token=ann_token,
                image_w=image_w,
                image_h=image_h,
                min_box_pixels=args.min_box_pixels,
                box_visibility_any=box_visibility_any,
                np=np,
                view_points=view_points,
            )
            if projected is None:
                continue

            class_id, (cx, cy, bw, bh), instance_token, visibility_token = projected
            label_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            id_lines.append(f"{track_ids.get(instance_token)}\n")
            vis_lines.append(f"{visibility_token}\n")

        if len(label_lines) != len(id_lines) or len(label_lines) != len(vis_lines):
            raise RuntimeError(
                f"Label/ID/visibility line mismatch in scene={scene_name}, frame={frame_idx}: "
                f"{len(label_lines)} vs {len(id_lines)} vs {len(vis_lines)}"
            )

        stem = f"{frame_idx:06d}"
        out_img = img_out / f"{stem}.jpg"
        out_lab = lab_out / f"{stem}.txt"
        out_ids = ids_out / f"{stem}.txt"
        out_vis = vis_out / f"{stem}.txt"
        out_meta = meta_out / f"{stem}.json"

        asset_resolver.queue_image_export(
            sample_data["filename"],
            out_img,
            copy_image=args.copy,
            resolved_source=image_source,
        )
        out_lab.write_text("".join(label_lines), encoding="utf-8")
        out_ids.write_text("".join(id_lines), encoding="utf-8")
        out_vis.write_text("".join(vis_lines), encoding="utf-8")

        cam_record = export_sensor_record(nusc, cam_token, asset_resolver=asset_resolver)
        cam_record["channel"] = args.camera
        cam_record["image_size"] = [int(image_w), int(image_h)]
        lidar_token = sample["data"].get(args.lidar_channel)
        lidar_current, lidar_sweeps = collect_lidar_sweeps(
            nusc,
            lidar_token,
            max(1, args.num_lidar_sweeps),
            asset_resolver=asset_resolver,
        )
        meta_payload = {
            "scene_name": scene_name,
            "frame_index": frame_idx,
            "sample_token": sample_token,
            "camera": cam_record,
            "lidar": {
                "channel": args.lidar_channel,
                "current": lidar_current,
                "sweeps": lidar_sweeps,
            },
        }
        lidar_sources = [lidar_current] if lidar_current else []
        lidar_sources.extend(lidar_sweeps)
        for lidar_record in lidar_sources:
            if not source_reference_is_resolved(lidar_record.get("filename", ""), lidar_record.get("source_filename", "")):
                scene_coverage["missing_lidar_frames"] += 1
                append_missing_member(scene_coverage, "missing_lidar_members", lidar_record.get("source_filename", ""))
                break
        out_meta.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        stats.frames_total += 1
        stats.boxes_total += len(label_lines)
        scene_boxes += len(label_lines)
        scene_coverage["frames_exported"] += 1

        frame_idx += 1
        sample_token = sample["next"]

    if frame_idx == 0:
        shutil.rmtree(scene_out, ignore_errors=True)
        stats.scenes_empty += 1
        print(
            f"[SKIP] scene={scene_name} split={split} "
            f"frames=0 boxes=0"
        )
        return 0

    stats.scenes_exported += 1
    print(f"[OK] scene={scene_name} split={split} frames={frame_idx} boxes={scene_boxes}")
    return frame_idx


def main() -> None:
    args = parse_args()
    deps = load_nuscenes_dependencies()

    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError("--val_ratio must be in (0, 1)")

    out_root = Path(args.out_root)
    ensure_dir(out_root)

    asset_resolver = DatasetAssetResolver(
        root=args.nuscenes_root,
        archives=args.blob_archives,
        archives_only=args.archives_only,
        member_index_db=args.member_index_db,
    )
    metadata_archive = resolve_metadata_archive(args, asset_resolver)
    archive_diag = build_archive_diagnostic_payload(asset_resolver, metadata_archive)
    print("[ARCHIVES]")
    print(json.dumps(archive_diag, indent=2))
    has_member_index = asset_resolver.member_index_db is not None and asset_resolver.member_index_db.exists()
    if args.archives_only and not asset_resolver.blob_archives and not has_member_index:
        raise RuntimeError(
            "No blob archives or member index were provided or discovered for --archives_only. "
            f"Searched roots: {archive_diag['search_roots']}. "
            "Pass --blob_archives /path/to/*_blobs.tgz explicitly, build a --member_index_db, "
            "or place the blob tgz files in one of the searched roots."
        )
    if metadata_archive is not None and not asset_resolver.blob_archives and not has_member_index and not directory_has_tables(asset_resolver.root, args.version):
        print(
            "[WARN] metadata is available but no blob archives/member index were discovered; "
            f"sensor resolution will fall back to local files under {asset_resolver.root}."
        )
    nusc, metadata_archive = build_nuscenes_reader(args, deps, asset_resolver)

    scenes = list(nusc.scene)
    scenes, split_by_scene = assign_scene_split(
        scenes=scenes,
        split_mode=args.split_mode,
        version=args.version,
        val_ratio=args.val_ratio,
        seed=args.seed,
        create_splits_scenes=deps["create_splits_scenes"],
    )
    allowed_scene_names = load_scene_name_filter(args.scene_names_file)
    scenes, split_by_scene = filter_scenes_by_name(scenes, split_by_scene, allowed_scene_names)

    if not scenes:
        raise RuntimeError(
            "No scenes selected for conversion. Check --version, --split_mode, and --scene_names_file."
        )

    stats = ConvertStats(scenes_total=len(scenes))
    track_ids = TrackIdAssigner()
    scene_coverage: dict[str, Any] = {}

    for scene in scenes:
        if args.max_scenes > 0 and stats.scenes_exported >= args.max_scenes:
            break
        scene_name = scene["name"]
        split = split_by_scene.get(scene_name, "train")
        stats.scenes_attempted += 1
        convert_scene(
            nusc=nusc,
            scene=scene,
            split=split,
            args=args,
            deps=deps,
            out_root=out_root,
            track_ids=track_ids,
            stats=stats,
            asset_resolver=asset_resolver,
            coverage=scene_coverage,
        )

    stats.tracks_total = track_ids.total
    asset_resolver.flush_image_exports()
    coverage_report = {
        **build_archive_diagnostic_payload(asset_resolver, metadata_archive),
        "version": args.version,
        "selected_scene_names": [scene["name"] for scene in scenes[: stats.scenes_attempted]],
        "scene_coverage": [scene_coverage[name] for name in sorted(scene_coverage)],
        "summary": {
            "scenes_selected": stats.scenes_attempted,
            "scenes_exported": stats.scenes_exported,
            "scenes_empty": stats.scenes_empty,
            "frames_written": stats.frames_total,
            "missing_camera_frames": stats.frames_missing_camera + stats.frames_missing_image,
            "missing_lidar_frames": sum(int(row.get("missing_lidar_frames", 0)) for row in scene_coverage.values()),
        },
    }
    coverage_path = Path(args.coverage_report) if args.coverage_report else out_root / "coverage_diagnostic.json"
    coverage_path.parent.mkdir(parents=True, exist_ok=True)
    coverage_path.write_text(json.dumps(coverage_report, indent=2), encoding="utf-8")
    print(
        "\n[SUMMARY]\n"
        f"  out_root: {out_root}\n"
        f"  coverage_report: {coverage_path}\n"
        f"  scenes_selected: {stats.scenes_attempted} / {stats.scenes_total}\n"
        f"  scenes_exported: {stats.scenes_exported}\n"
        f"  scenes_empty: {stats.scenes_empty}\n"
        f"  frames_written: {stats.frames_total}\n"
        f"  boxes_written: {stats.boxes_total}\n"
        f"  unique_tracks: {stats.tracks_total}\n"
        f"  skipped_frames_missing_camera: {stats.frames_missing_camera}\n"
        f"  skipped_frames_missing_image: {stats.frames_missing_image}"
    )


if __name__ == "__main__":
    main()
