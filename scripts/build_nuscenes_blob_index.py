#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pcor.archive_utils import init_member_index_db, normalize_member_path, read_archive_json
from pcor.paths import repo_root, resolve_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build a persistent sqlite member index for nuScenes blob tgz files and emit scene coverage.")
    ap.add_argument("--metadata_archive", required=True, help="path to v1.0-trainval_meta.tgz")
    ap.add_argument("--blob_archives", nargs="+", required=True, help="one or more blob tgz archives")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--camera", default="CAM_FRONT")
    ap.add_argument("--lidar_channel", default="LIDAR_TOP")
    ap.add_argument("--out_dir", default="runs_prelim/manifests/trainval09_10")
    ap.add_argument("--index_db", default="", help="defaults to <out_dir>/member_index.sqlite")
    ap.add_argument("--coverage_json", default="", help="defaults to <out_dir>/coverage.json")
    ap.add_argument("--covered_train_txt", default="", help="defaults to <out_dir>/covered_full_train.txt")
    ap.add_argument("--covered_val_txt", default="", help="defaults to <out_dir>/covered_full_val.txt")
    ap.add_argument("--partial_train_txt", default="", help="defaults to <out_dir>/covered_partial_train.txt")
    ap.add_argument("--partial_val_txt", default="", help="defaults to <out_dir>/covered_partial_val.txt")
    ap.add_argument("--limit_scenes", type=int, default=-1, help="optional cap for faster dry runs")
    ap.add_argument("--batch_size", type=int, default=5000, help="sqlite insert batch size while scanning archives")
    ap.add_argument("--skip_index", action="store_true", help="reuse an existing member_index.sqlite and only rebuild coverage outputs")
    return ap.parse_args()


def write_lines(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def load_split_mapping(version: str) -> dict[str, str]:
    try:
        from nuscenes.utils.splits import create_splits_scenes
    except Exception as exc:
        raise RuntimeError(
            "nuscenes-devkit is required to generate official covered split lists. "
            f"Original import error: {exc}"
        ) from exc
    splits = create_splits_scenes()
    if version.startswith("v1.0-mini"):
        train_names = set(splits.get("mini_train", []))
        val_names = set(splits.get("mini_val", []))
    else:
        train_names = set(splits.get("train", []))
        val_names = set(splits.get("val", []))
    mapping = {name: "train" for name in sorted(train_names)}
    mapping.update({name: "val" for name in sorted(val_names)})
    return mapping


def rebuild_member_index(index_db: Path, blob_archives: list[Path], batch_size: int) -> dict[str, Any]:
    building_db = index_db.with_name(index_db.name + ".building")
    for suffix in ("", "-shm", "-wal"):
        candidate = Path(str(building_db) + suffix)
        if candidate.exists():
            candidate.unlink()

    conn = init_member_index_db(building_db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("DELETE FROM members")
    conn.commit()

    archive_rows: list[dict[str, Any]] = []
    total_members = 0
    started = time.time()
    try:
        for archive in blob_archives:
            inserted = 0
            seen_files = 0
            batch: list[tuple[str, str, int, int, int]] = []
            archive_started = time.time()
            next_progress = 200_000
            print(f"[INDEX] scanning {archive}")
            with tarfile.open(archive, "r:*") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    seen_files += 1
                    batch.append(
                        (
                            normalize_member_path(member.name),
                            str(archive),
                            int(member.size or 0),
                            int(getattr(member, "offset", 0) or 0),
                            int(getattr(member, "offset_data", 0) or 0),
                        )
                    )
                    if len(batch) >= max(1, batch_size):
                        before = conn.total_changes
                        conn.execute("BEGIN")
                        conn.executemany(
                            "INSERT OR IGNORE INTO members("
                            "member_path, archive_path, member_size, member_offset, data_offset"
                            ") VALUES (?, ?, ?, ?, ?)",
                            batch,
                        )
                        conn.commit()
                        inserted += conn.total_changes - before
                        batch.clear()
                    if seen_files >= next_progress:
                        print(
                            f"[INDEX] progress archive={archive.name} seen={seen_files} inserted={inserted} "
                            f"elapsed={time.time() - archive_started:.1f}s"
                        )
                        next_progress += 200_000
                if batch:
                    before = conn.total_changes
                    conn.execute("BEGIN")
                    conn.executemany(
                        "INSERT OR IGNORE INTO members("
                        "member_path, archive_path, member_size, member_offset, data_offset"
                        ") VALUES (?, ?, ?, ?, ?)",
                        batch,
                    )
                    conn.commit()
                    inserted += conn.total_changes - before
            total_members += inserted
            archive_rows.append(
                {
                    "archive_path": str(archive),
                    "members_seen": seen_files,
                    "members_inserted": inserted,
                    "duplicates_ignored": max(0, seen_files - inserted),
                    "elapsed_sec": round(time.time() - archive_started, 3),
                }
            )
            print(
                f"[INDEX] done archive={archive.name} seen={seen_files} inserted={inserted} "
                f"dups={max(0, seen_files - inserted)} elapsed={time.time() - archive_started:.1f}s"
            )
    finally:
        conn.close()

    for suffix in ("", "-shm", "-wal"):
        src = Path(str(building_db) + suffix)
        dst = Path(str(index_db) + suffix)
        if src.exists():
            src.replace(dst)
        elif dst.exists() and suffix in {"-shm", "-wal"}:
            dst.unlink()

    return {
        "index_db": str(index_db),
        "archives": archive_rows,
        "unique_members": total_members,
        "elapsed_sec": round(time.time() - started, 3),
    }


def build_scene_coverage(
    metadata_archive: Path,
    index_db: Path,
    version: str,
    camera: str,
    lidar_channel: str,
    limit_scenes: int,
) -> dict[str, Any]:
    split_by_scene = load_split_mapping(version)
    scene_rows = read_archive_json(metadata_archive, f"{version}/scene.json")
    sample_rows = read_archive_json(metadata_archive, f"{version}/sample.json")
    sample_data_rows = read_archive_json(metadata_archive, f"{version}/sample_data.json")
    calibrated_sensor_rows = read_archive_json(metadata_archive, f"{version}/calibrated_sensor.json")
    sensor_rows = read_archive_json(metadata_archive, f"{version}/sensor.json")

    scene_rows = [row for row in scene_rows if row.get("name") in split_by_scene]
    if limit_scenes > 0:
        scene_rows = scene_rows[:limit_scenes]

    sample_by_token = {row["token"]: row for row in sample_rows}
    calibrated_sensor_by_token = {row["token"]: row for row in calibrated_sensor_rows}
    sensor_by_token = {row["token"]: row for row in sensor_rows}
    sample_channels: dict[str, dict[str, str]] = defaultdict(dict)
    for row in sample_data_rows:
        if not bool(row.get("is_key_frame", False)):
            continue
        calibrated = calibrated_sensor_by_token.get(row.get("calibrated_sensor_token"))
        if not calibrated:
            continue
        sensor = sensor_by_token.get(calibrated.get("sensor_token"))
        if not sensor:
            continue
        channel = sensor.get("channel")
        sample_token = row.get("sample_token")
        if channel and sample_token:
            sample_channels[sample_token][channel] = row["token"]

    relevant_tokens: set[str] = set()
    for scene in scene_rows:
        sample_token = scene["first_sample_token"]
        while sample_token:
            sample = sample_by_token[sample_token]
            channel_map = sample_channels.get(sample_token, {})
            cam_token = channel_map.get(camera)
            lidar_token = channel_map.get(lidar_channel)
            if cam_token:
                relevant_tokens.add(cam_token)
            if lidar_token:
                relevant_tokens.add(lidar_token)
            sample_token = sample.get("next", "")

    sample_data_by_token = {row["token"]: row for row in sample_data_rows if row["token"] in relevant_tokens}
    conn = sqlite3.connect(str(index_db))
    try:
        def has_member(member_path: str | None) -> bool:
            if not member_path:
                return False
            row = conn.execute(
                "SELECT 1 FROM members WHERE member_path = ? LIMIT 1",
                (normalize_member_path(member_path),),
            ).fetchone()
            return row is not None

        scene_coverage: list[dict[str, Any]] = []
        split_summary: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "scenes_total": 0,
                "fully_covered_scenes": [],
                "partially_covered_scenes": [],
                "missing_scenes": [],
                "frames_total": 0,
                "frames_full": 0,
            }
        )

        for scene in scene_rows:
            scene_name = scene["name"]
            split = split_by_scene.get(scene_name, "unknown")
            frames_total = 0
            frames_camera = 0
            frames_lidar = 0
            frames_full = 0
            missing_camera_members: list[str] = []
            missing_lidar_members: list[str] = []

            sample_token = scene["first_sample_token"]
            while sample_token:
                frames_total += 1
                sample = sample_by_token[sample_token]
                channel_map = sample_channels.get(sample_token, {})
                cam_token = channel_map.get(camera)
                lidar_token = channel_map.get(lidar_channel)
                cam_member = sample_data_by_token.get(cam_token, {}).get("filename") if cam_token else None
                lidar_member = sample_data_by_token.get(lidar_token, {}).get("filename") if lidar_token else None
                cam_hit = has_member(cam_member)
                lidar_hit = has_member(lidar_member)
                frames_camera += int(cam_hit)
                frames_lidar += int(lidar_hit)
                frames_full += int(cam_hit and lidar_hit)
                if not cam_hit and cam_member and len(missing_camera_members) < 8:
                    missing_camera_members.append(cam_member)
                if not lidar_hit and lidar_member and len(missing_lidar_members) < 8:
                    missing_lidar_members.append(lidar_member)
                sample_token = sample.get("next", "")

            if frames_total > 0 and frames_full == frames_total:
                status = "full"
            elif frames_full > 0:
                status = "partial"
            else:
                status = "missing"

            scene_row = {
                "scene_name": scene_name,
                "split": split,
                "frames_total": frames_total,
                "frames_camera": frames_camera,
                "frames_lidar": frames_lidar,
                "frames_full": frames_full,
                "status": status,
                "missing_camera_members": missing_camera_members,
                "missing_lidar_members": missing_lidar_members,
            }
            scene_coverage.append(scene_row)

            summary = split_summary[split]
            summary["scenes_total"] += 1
            summary["frames_total"] += frames_total
            summary["frames_full"] += frames_full
            if status == "full":
                summary["fully_covered_scenes"].append(scene_name)
            elif status == "partial":
                summary["partially_covered_scenes"].append(scene_name)
            else:
                summary["missing_scenes"].append(scene_name)
    finally:
        conn.close()

    return {
        "version": version,
        "camera": camera,
        "lidar_channel": lidar_channel,
        "scene_coverage": scene_coverage,
        "splits": split_summary,
    }


def main() -> None:
    args = parse_args()
    root = repo_root()
    out_dir = resolve_path(args.out_dir, root)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_archive = resolve_path(args.metadata_archive, root)
    blob_archives = [resolve_path(path, root) for path in args.blob_archives]
    index_db = resolve_path(args.index_db, out_dir) if args.index_db else out_dir / "member_index.sqlite"
    coverage_json = resolve_path(args.coverage_json, out_dir) if args.coverage_json else out_dir / "coverage.json"
    covered_train_txt = resolve_path(args.covered_train_txt, out_dir) if args.covered_train_txt else out_dir / "covered_full_train.txt"
    covered_val_txt = resolve_path(args.covered_val_txt, out_dir) if args.covered_val_txt else out_dir / "covered_full_val.txt"
    partial_train_txt = resolve_path(args.partial_train_txt, out_dir) if args.partial_train_txt else out_dir / "covered_partial_train.txt"
    partial_val_txt = resolve_path(args.partial_val_txt, out_dir) if args.partial_val_txt else out_dir / "covered_partial_val.txt"

    if args.skip_index:
        if not index_db.exists():
            raise RuntimeError(f"--skip_index was set but index db does not exist: {index_db}")
        conn = sqlite3.connect(str(index_db))
        try:
            unique_members = int(conn.execute("SELECT COUNT(*) FROM members").fetchone()[0])
        finally:
            conn.close()
        index_summary = {
            "index_db": str(index_db),
            "archives": [{"archive_path": str(path)} for path in blob_archives],
            "unique_members": unique_members,
            "elapsed_sec": 0.0,
            "reused_existing_index": True,
        }
    else:
        index_summary = rebuild_member_index(index_db=index_db, blob_archives=blob_archives, batch_size=args.batch_size)
    coverage = build_scene_coverage(
        metadata_archive=metadata_archive,
        index_db=index_db,
        version=args.version,
        camera=args.camera,
        lidar_channel=args.lidar_channel,
        limit_scenes=args.limit_scenes,
    )

    payload = {
        "metadata_archive": str(metadata_archive),
        "blob_archives": [str(path) for path in blob_archives],
        "index": index_summary,
        "coverage": coverage,
    }
    coverage_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    splits = coverage["splits"]
    write_lines(covered_train_txt, list(splits.get("train", {}).get("fully_covered_scenes", [])))
    write_lines(covered_val_txt, list(splits.get("val", {}).get("fully_covered_scenes", [])))
    write_lines(partial_train_txt, list(splits.get("train", {}).get("partially_covered_scenes", [])))
    write_lines(partial_val_txt, list(splits.get("val", {}).get("partially_covered_scenes", [])))

    print(
        json.dumps(
            {
                "index_db": str(index_db),
                "coverage_json": str(coverage_json),
                "covered_full_train": str(covered_train_txt),
                "covered_full_val": str(covered_val_txt),
                "covered_partial_train": str(partial_train_txt),
                "covered_partial_val": str(partial_val_txt),
                "train_full_count": len(splits.get("train", {}).get("fully_covered_scenes", [])),
                "val_full_count": len(splits.get("val", {}).get("fully_covered_scenes", [])),
                "train_partial_count": len(splits.get("train", {}).get("partially_covered_scenes", [])),
                "val_partial_count": len(splits.get("val", {}).get("partially_covered_scenes", [])),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
